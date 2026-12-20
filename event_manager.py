"""Security event persistence, real snapshot generation, ring-buffer clips, and alert dispatch."""

from __future__ import annotations

import threading
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from auth_security import SNAPSHOTS_DIR, logger
from database import db
from night_vision import night_vision_processor
from notification_manager import notification_manager
from object_tracker import PendingEventTrigger
from security_zone import security_zone_manager
from settings_manager import settings_manager


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EventManager:
    """Saves real annotated snapshots, clean subject crops, and short animated event clips."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._ring_buffer: deque[tuple[np.ndarray, float]] = deque(maxlen=40)  # ~4s real-time 10fps buffer
        self._last_ring_push: float = 0.0
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="NightWatch-Events")
        self._subscribers: list[Any] = []

    def push_ring_frame(self, frame: np.ndarray, monotonic_now: float) -> None:
        """Store steady real-time (~10fps) frames with timestamps for true 1x playback clips."""
        if (monotonic_now - self._last_ring_push) < 0.095:
            return
        self._last_ring_push = monotonic_now
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640.0 / w
            small = cv2.resize(frame, (640, max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame.copy()
        with self._lock:
            self._ring_buffer.append((small, monotonic_now))

    def _draw_annotated_evidence(
        self,
        frame: np.ndarray,
        trigger: PendingEventTrigger,
        timestamp_str: str,
    ) -> np.ndarray:
        """Render clean yellow tactical HUD annotations onto a real evidence frame copy."""
        img = frame.copy()
        h, w = img.shape[:2]

        # Draw active polygon zones & tripwires
        for z in security_zone_manager.list_zones():
            if not z.get("enabled", True):
                continue
            pts = z.get("points", [])
            if z.get("zone_type") == "polygon" and len(pts) >= 3:
                poly_px = np.array([[int(p[0] * w), int(p[1] * h)] for p in pts], dtype=np.int32)
                cv2.polylines(img, [poly_px], True, (0, 200, 255), 2, cv2.LINE_AA)
            elif z.get("zone_type") == "tripwire" and len(pts) == 2:
                p1 = (int(pts[0][0] * w), int(pts[0][1] * h))
                p2 = (int(pts[1][0] * w), int(pts[1][1] * h))
                cv2.line(img, p1, p2, (0, 215, 255), 2, cv2.LINE_AA)

        x1, y1, x2, y2 = trigger.bbox_px
        box_color = (21, 204, 250)  # BGR bright yellow (#facc15)
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

        # Red center body marker matching reference HUD
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        cv2.circle(img, (cx, cy), 8, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 12, (60, 60, 255), 2, cv2.LINE_AA)

        # Yellow label bar above bbox
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.45, min(0.75, w / 1600.0))
        (tw, th), baseline = cv2.getTextSize(trigger.label_text, font, scale, 2)
        bar_y1 = max(0, y1 - th - 12)
        bar_y2 = max(th + 12, y1)
        bar_x2 = min(w, x1 + tw + 14)
        cv2.rectangle(img, (x1, bar_y1), (bar_x2, bar_y2), box_color, -1)
        cv2.putText(img, trigger.label_text, (x1 + 7, bar_y2 - 6), font, scale, (10, 14, 10), 2, cv2.LINE_AA)

        # Top-left evidence stamp
        stamp = f"{trigger.zone_name.upper()} | {timestamp_str}"
        cv2.rectangle(img, (8, 8), (min(w - 8, 16 + len(stamp) * 9), 34), (8, 18, 10), -1)
        cv2.putText(img, stamp, (14, 27), font, 0.50, (120, 255, 160), 1, cv2.LINE_AA)
        return img

    def record_trigger_async(
        self,
        display_frame: np.ndarray,
        raw_frame: np.ndarray,
        trigger: PendingEventTrigger,
        camera_name: str,
        camera_ip: str,
        save_clip: bool,
        on_created: Optional[Any] = None,
    ) -> None:
        """Offload image encoding, SQLite write, and external alerts to background worker."""
        frame_disp_copy = display_frame.copy()
        frame_raw_copy = raw_frame.copy()
        with self._lock:
            clip_frames = (
                list(self._ring_buffer)
                if (save_clip and trigger.event_type in ("zone_breach", "unauthorized_entry", "human_detected"))
                else []
            )

        self._executor.submit(
            self._persist_event,
            frame_disp_copy,
            frame_raw_copy,
            clip_frames,
            trigger,
            camera_name,
            camera_ip,
            on_created,
        )

    def _persist_event(
        self,
        display_frame: np.ndarray,
        raw_frame: np.ndarray,
        clip_frames: list[tuple[np.ndarray, float]],
        trigger: PendingEventTrigger,
        camera_name: str,
        camera_ip: str,
        on_created: Optional[Any],
    ) -> None:
        event_id = f"evt_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        created_at = _utc_iso()
        human_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        annotated_name = f"{event_id}_annotated.jpg"
        crop_name = f"{event_id}_crop.jpg"
        clip_name = ""

        try:
            annotated_img = self._draw_annotated_evidence(display_frame, trigger, human_ts)
            cv2.imwrite(str(SNAPSHOTS_DIR / annotated_name), annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 90])

            # Clean unannotated crop from original raw frame with modest padding
            rh, rw = raw_frame.shape[:2]
            x1, y1, x2, y2 = trigger.bbox_px
            pad_x = max(12, int((x2 - x1) * 0.25))
            pad_y = max(12, int((y2 - y1) * 0.18))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(rw, x2 + pad_x)
            cy2 = min(rh, y2 + pad_y)
            crop = raw_frame[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                cv2.imwrite(str(SNAPSHOTS_DIR / crop_name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                crop_name = ""

            # Animated WebP clip with real wall-clock per-frame durations so 1x playback is true speed
            if len(clip_frames) >= 4:
                clip_name = f"{event_id}_clip.webp"
                subset = clip_frames[-36:]
                nv_cfg = settings_manager.get_public().get("night_vision", {})
                nv_enabled = bool(nv_cfg.get("enabled", True))
                pil_frames = []
                durations_ms = []
                for idx, (f_bgr, ts) in enumerate(subset):
                    proc = night_vision_processor.process(f_bgr, nv_cfg) if nv_enabled else f_bgr
                    pil_frames.append(Image.fromarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)))
                    if idx + 1 < len(subset):
                        dt = int(round((subset[idx + 1][1] - ts) * 1000.0))
                        durations_ms.append(max(40, min(500, dt)))
                    else:
                        durations_ms.append(durations_ms[-1] if durations_ms else 100)
                pil_frames[0].save(
                    str(SNAPSHOTS_DIR / clip_name),
                    save_all=True,
                    append_images=pil_frames[1:],
                    duration=durations_ms,
                    loop=0,
                    quality=78,
                )
        except Exception as exc:
            logger.error("Failed to write event evidence files for %s: %s", event_id, exc)

        db.execute(
            """
            INSERT INTO events (
                id, event_type, camera_name, camera_ip, zone_name, track_id,
                object_class, confidence, status, alert_message,
                snapshot_annotated, snapshot_crop, clip_file, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                trigger.event_type,
                camera_name,
                camera_ip,
                trigger.zone_name,
                trigger.track_id,
                trigger.class_name,
                round(trigger.confidence, 4),
                trigger.status,
                trigger.alert_message,
                annotated_name,
                crop_name,
                clip_name,
                created_at,
            ),
        )

        event_record = {
            "id": event_id,
            "event_type": trigger.event_type,
            "camera_name": camera_name,
            "camera_ip": camera_ip,
            "zone_name": trigger.zone_name,
            "track_id": trigger.track_id,
            "object_class": trigger.class_name,
            "confidence": round(trigger.confidence, 4),
            "status": trigger.status,
            "alert_message": trigger.alert_message,
            "snapshot_annotated": annotated_name,
            "snapshot_crop": crop_name,
            "clip_file": clip_name,
            "created_at": created_at,
        }

        logger.info("Security event %s recorded: %s", event_id, trigger.alert_message)

        if on_created is not None:
            try:
                on_created(event_record)
            except Exception as exc:
                logger.error("Event callback error: %s", exc)

        notification_manager.dispatch_event(event_record)

    def list_events(self, filter_type: str = "all", limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        limit = max(1, min(200, int(limit)))
        offset = max(0, int(offset))
        ft = (filter_type or "all").lower().strip()

        if ft == "human_detected":
            return db.fetch_all(
                "SELECT * FROM events WHERE object_class = 'person' ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        if ft == "animal_detected":
            return db.fetch_all(
                "SELECT * FROM events WHERE event_type = 'animal_detected' ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        if ft == "unauthorized_entry":
            return db.fetch_all(
                "SELECT * FROM events WHERE event_type IN ('unauthorized_entry', 'zone_breach') ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        if ft == "zone_breach":
            return db.fetch_all(
                "SELECT * FROM events WHERE event_type = 'zone_breach' ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        return db.fetch_all(
            "SELECT * FROM events ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )

    def get_event(self, event_id: str) -> Optional[dict[str, Any]]:
        return db.fetch_one("SELECT * FROM events WHERE id = ?", (event_id,))

    def delete_event(self, event_id: str) -> bool:
        row = self.get_event(event_id)
        if not row:
            return False
        for col in ("snapshot_annotated", "snapshot_crop", "clip_file"):
            fname = row.get(col)
            if fname:
                try:
                    p = (SNAPSHOTS_DIR / fname).resolve()
                    if p.is_relative_to(SNAPSHOTS_DIR.resolve()) and p.exists():
                        p.unlink()
                except Exception:
                    pass
        db.execute("DELETE FROM events WHERE id = ?", (event_id,))
        return True

    def get_stats(self) -> dict[str, int]:
        total = db.fetch_one("SELECT COUNT(*) AS c FROM events")
        unauth = db.fetch_one(
            "SELECT COUNT(*) AS c FROM events WHERE event_type IN ('unauthorized_entry', 'zone_breach')"
        )
        breaches = db.fetch_one("SELECT COUNT(*) AS c FROM events WHERE event_type = 'zone_breach'")
        humans = db.fetch_one("SELECT COUNT(*) AS c FROM events WHERE object_class = 'person'")
        animals = db.fetch_one("SELECT COUNT(*) AS c FROM events WHERE event_type = 'animal_detected'")
        return {
            "total_events": int((total or {}).get("c", 0)),
            "unauthorized_entries": int((unauth or {}).get("c", 0)),
            "zone_breaches": int((breaches or {}).get("c", 0)),
            "human_events": int((humans or {}).get("c", 0)),
            "animal_events": int((animals or {}).get("c", 0)),
        }


event_manager = EventManager()
