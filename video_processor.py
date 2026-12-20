"""Decoupled inference worker, MJPEG stream generator, and WebSocket telemetry broadcaster."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import deque
from typing import Any, Iterator, Optional

import cv2
import numpy as np
from fastapi import WebSocket

from ai_detector import ai_detector
from auth_security import logger
from camera_manager import camera_manager
from event_manager import event_manager
from night_vision import night_vision_processor
from nvr_recorder import nvr_recorder
from object_tracker import object_tracker
from settings_manager import settings_manager


class VideoProcessor:
    """Runs AI inference independently from camera capture & MJPEG streaming."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._last_processed_frame_id: int = -1
        self._inference_fps_times: deque[float] = deque(maxlen=40)
        self._latest_detections: list[dict[str, Any]] = []
        self._latest_payload: dict[str, Any] = {}

        # Asyncio WebSocket client management
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_clients: set[WebSocket] = set()
        self._ws_lock = threading.Lock()
        self._frame_listener_registered: bool = False

    def _on_capture_frame(self, frame: np.ndarray, ts_mono: float) -> None:
        event_manager.push_ring_frame(frame, ts_mono)
        nvr_recorder.push_frame(frame, ts_mono, camera_manager.get_status().camera_name)

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if not self._frame_listener_registered:
            camera_manager.add_frame_listener(self._on_capture_frame)
            self._frame_listener_registered = True
        nvr_recorder.start()
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._inference_loop, name="NightWatch-Inference", daemon=True)
        self._thread.start()
        logger.info("VideoProcessor inference loop started")

    def stop(self) -> None:
        self._stop_event.set()
        with camera_manager.frame_condition:
            camera_manager.frame_condition.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        nvr_recorder.stop()
        logger.info("VideoProcessor inference loop stopped")

    def register_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws_clients.add(ws)

    def unregister_ws(self, ws: WebSocket) -> None:
        with self._ws_lock:
            self._ws_clients.discard(ws)

    def _broadcast_json(self, message: dict[str, Any]) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        with self._ws_lock:
            clients = list(self._ws_clients)
        if not clients:
            return
        text = json.dumps(message)

        async def _send_all() -> None:
            dead: list[WebSocket] = []
            for ws in clients:
                try:
                    await ws.send_text(text)
                except Exception:
                    dead.append(ws)
            if dead:
                with self._ws_lock:
                    for d in dead:
                        self._ws_clients.discard(d)

        try:
            asyncio.run_coroutine_threadsafe(_send_all(), self._loop)
        except Exception:
            pass

    def get_inference_fps(self) -> float:
        with self._lock:
            if len(self._inference_fps_times) < 2 or camera_manager.get_status().status != "CONNECTED":
                return 0.0
            span = self._inference_fps_times[-1] - self._inference_fps_times[0]
            if span <= 0:
                return 0.0
            return round((len(self._inference_fps_times) - 1) / span, 1)

    def get_telemetry_snapshot(self) -> dict[str, Any]:
        cam = camera_manager.get_status_dict()
        ai = ai_detector.get_status()
        tracker_summary = object_tracker.get_active_summary()
        event_stats = event_manager.get_stats()
        with self._lock:
            detections = list(self._latest_detections)
        return {
            "type": "telemetry",
            "system_online": True,
            "camera": cam,
            "ai": ai,
            "inference_fps": self.get_inference_fps(),
            "detections": detections if cam["status"] == "CONNECTED" else [],
            "tracker": tracker_summary,
            "stats": event_stats,
            "armed_mode": bool(settings_manager.get_public()["system"]["armed_mode"]),
            "night_vision": settings_manager.get_public()["night_vision"],
        }

    def _on_event_created(self, event_record: dict[str, Any]) -> None:
        self._broadcast_json({"type": "security_event", "event": event_record})

    def _inference_loop(self) -> None:
        last_status_push = 0.0
        while not self._stop_event.is_set():
            frame, frame_id, _ = camera_manager.get_latest_frame(copy=False)

            if frame is None or frame_id == self._last_processed_frame_id:
                now = time.monotonic()
                if (now - last_status_push) >= 0.75:
                    last_status_push = now
                    if camera_manager.get_status().status != "CONNECTED":
                        with self._lock:
                            self._latest_detections = []
                            self._inference_fps_times.clear()
                    self._broadcast_json(self.get_telemetry_snapshot())
                with camera_manager.frame_condition:
                    camera_manager.frame_condition.wait(timeout=0.25)
                continue

            self._last_processed_frame_id = frame_id
            settings = settings_manager.get_internal()
            ai_cfg = settings["ai"]
            nv_cfg = settings["night_vision"]

            # Downscale once for fast AI (ring buffer is sampled at real-time 10fps on capture thread)
            fh, fw = frame.shape[:2]
            if fw > 640:
                scale = 640.0 / float(fw)
                work_frame = cv2.resize(frame, (640, max(1, int(fh * scale))), interpolation=cv2.INTER_LINEAR)
            else:
                work_frame = frame

            ai_input = (
                (night_vision_processor.process(work_frame, nv_cfg) if nv_cfg.get("enabled", True) else work_frame)
                if ai_cfg.get("run_on_enhanced", False)
                else work_frame
            )
            raw_detections = ai_detector.detect_and_track(
                ai_input,
                conf=float(ai_cfg.get("confidence_threshold", 0.40)),
                iou=float(ai_cfg.get("iou_threshold", 0.45)),
                imgsz=int(ai_cfg.get("imgsz", 320)),
                model_name=str(ai_cfg.get("model_name", "yolo11n.pt")),
            )

            if camera_manager.get_status().status != "CONNECTED":
                continue

            # Map detections back to full camera pixel dimensions when saving evidence crops
            wh, ww = ai_input.shape[:2]
            serialized, triggers = object_tracker.update(raw_detections, (wh, ww), settings)

            cam_status = camera_manager.get_status()
            save_clip = bool(settings["system"].get("save_event_clips", True))
            if triggers:
                # Only compute full-res night-vision display snapshot when an actual security event triggers
                display_snapshot = night_vision_processor.process(frame, nv_cfg) if nv_cfg.get("enabled", True) else frame
                for trig in triggers:
                    # Rescale bbox_px from work_frame to original frame resolution for crisp full-res evidence snapshots
                    if ww != fw or wh != fh:
                        sx_r = fw / float(ww)
                        sy_r = fh / float(wh)
                        bx1, by1, bx2, by2 = trig.bbox_px
                        trig.bbox_px = (
                            int(round(bx1 * sx_r)),
                            int(round(by1 * sy_r)),
                            int(round(bx2 * sx_r)),
                            int(round(by2 * sy_r)),
                        )
                    event_manager.record_trigger_async(
                        display_frame=display_snapshot,
                        raw_frame=frame,
                        trigger=trig,
                        camera_name=cam_status.camera_name,
                        camera_ip=cam_status.camera_ip,
                        save_clip=save_clip,
                        on_created=self._on_event_created,
                    )

            now = time.monotonic()
            with self._lock:
                self._latest_detections = serialized
                self._inference_fps_times.append(now)

            last_status_push = now
            self._broadcast_json(self.get_telemetry_snapshot())

    def mjpeg_stream_generator(self) -> Iterator[bytes]:
        """Yield real-time MJPEG frames immediately upon capture without burning overlays."""
        last_sent_id = -1
        while not self._stop_event.is_set():
            frame, frame_id, _ = camera_manager.get_latest_frame(copy=False)
            if frame is None:
                with camera_manager.frame_condition:
                    camera_manager.frame_condition.wait(timeout=0.4)
                if camera_manager.get_status().status != "CONNECTED":
                    time.sleep(0.15)
                continue

            if frame_id == last_sent_id:
                with camera_manager.frame_condition:
                    camera_manager.frame_condition.wait(timeout=0.15)
                continue

            last_sent_id = frame_id
            pub_settings = settings_manager.get_public()
            nv_cfg = pub_settings["night_vision"]
            jpeg_quality = int(pub_settings["ai"].get("jpeg_quality", 78))
            max_w = int(pub_settings["ai"].get("display_max_width", 1280))

            # Cap display width to 1280px (720p) before Night Vision & JPEG encode for buttery-smooth 30+ FPS
            h, w = frame.shape[:2]
            stream_frame = frame
            if w > max_w:
                scale = max_w / float(w)
                stream_frame = cv2.resize(frame, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

            display = night_vision_processor.process(stream_frame, nv_cfg) if nv_cfg.get("enabled", True) else stream_frame
            ok, encoded = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if not ok:
                continue

            jpg_bytes = encoded.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
                + jpg_bytes
                + b"\r\n"
            )


video_processor = VideoProcessor()
