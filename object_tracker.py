"""Per-track stateful object tracking, zone entry/exit detection, and alert cooldown management."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from ai_detector import RawDetection
from security_zone import estimate_calibrated_distance, security_zone_manager


@dataclass
class TrackState:
    track_id: int
    class_name: str
    is_person: bool
    first_seen_mono: float
    last_seen_mono: float
    frames_seen: int = 0
    prev_ground_norm: Optional[tuple[float, float]] = None
    zones_inside: dict[str, str] = field(default_factory=dict)  # zone_id -> zone_name
    alerted_zones: dict[str, float] = field(default_factory=dict)  # zone_id -> last_alert_mono
    has_general_alerted: bool = False
    last_general_alert_mono: float = 0.0
    last_tripwire_alert: dict[str, float] = field(default_factory=dict)
    total_zone_entries: int = 0


@dataclass
class PendingEventTrigger:
    event_type: str  # "zone_breach" | "line_cross" | "unauthorized_entry" | "human_detected" | "animal_detected"
    track_id: int
    class_name: str
    is_person: bool
    confidence: float
    zone_name: str
    status: str
    alert_message: str
    bbox_px: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]
    label_text: str


class ObjectTracker:
    """Maintains persistent track state across inference frames without spamming alerts."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tracks: dict[int, TrackState] = {}
        self._unauthorized_entries_session: int = 0
        self._total_people_seen_ids: set[int] = set()

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()

    def update(
        self,
        raw_detections: list[RawDetection],
        frame_shape: tuple[int, int],
        settings: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], list[PendingEventTrigger]]:
        """Update track states and return (serialized_detections, event_triggers)."""
        now_mono = time.monotonic()
        now_iso = datetime.now(timezone.utc).isoformat()

        sys_cfg = settings.get("system", {})
        cal_cfg = settings.get("calibration", {})
        armed_mode = bool(sys_cfg.get("armed_mode", True))
        cooldown = float(sys_cfg.get("alert_cooldown_seconds", 15.0))
        expiry = float(sys_cfg.get("track_expiry_seconds", 4.0))
        save_all_human = bool(sys_cfg.get("save_all_human_events", True))
        save_animals = bool(sys_cfg.get("save_animal_events", True))

        serialized: list[dict[str, Any]] = []
        triggers: list[PendingEventTrigger] = []
        seen_ids: set[int] = set()

        with self._lock:
            for det in raw_detections:
                tid = det.track_id
                seen_ids.add(tid)

                state = self._tracks.get(tid)
                if state is None:
                    state = TrackState(
                        track_id=tid,
                        class_name=det.class_name,
                        is_person=det.is_person,
                        first_seen_mono=now_mono,
                        last_seen_mono=now_mono,
                    )
                    self._tracks[tid] = state

                state.last_seen_mono = now_mono
                state.frames_seen += 1
                state.class_name = det.class_name
                state.is_person = det.is_person

                if det.is_person:
                    self._total_people_seen_ids.add(tid)

                inside_polys, crossed_wires = security_zone_manager.evaluate_point(
                    det.ground_norm,
                    state.prev_ground_norm,
                )
                state.prev_ground_norm = det.ground_norm

                curr_zone_map = {z["id"]: z["name"] for z in inside_polys}
                prev_zone_map = state.zones_inside

                entered_zone_ids = set(curr_zone_map.keys()) - set(prev_zone_map.keys())
                exited_zone_ids = set(prev_zone_map.keys()) - set(curr_zone_map.keys())
                for ezid in exited_zone_ids:
                    # Allow re-alert if the track genuinely exited and later re-enters after cooldown
                    last_az = state.alerted_zones.get(ezid, 0.0)
                    if (now_mono - last_az) >= cooldown:
                        state.alerted_zones.pop(ezid, None)
                # Update membership
                state.zones_inside = curr_zone_map

                # Determine authorization label
                in_restricted_zone = len(curr_zone_map) > 0
                is_unauthorized = det.is_person and (in_restricted_zone or armed_mode)

                if det.is_person:
                    role_label = "Unauthorized Person" if is_unauthorized else "Person"
                else:
                    role_label = det.class_name.capitalize()

                conf_pct = round(det.confidence * 100.0, 1)
                label_text = f"ID: {tid} | {role_label} | {conf_pct:.1f}%"

                dist_m = estimate_calibrated_distance(det.bbox_px, det.ground_norm, frame_shape, cal_cfg)
                primary_zone_name = next(iter(curr_zone_map.values()), "Perimeter")

                # Trigger 1: Zone Breach (entering a polygon restricted zone)
                if det.is_person and entered_zone_ids:
                    for zid in entered_zone_ids:
                        zname = curr_zone_map[zid]
                        last_z_alert = state.alerted_zones.get(zid, 0.0)
                        if (now_mono - last_z_alert) >= cooldown:
                            state.alerted_zones[zid] = now_mono
                            state.has_general_alerted = True
                            state.last_general_alert_mono = now_mono
                            state.total_zone_entries += 1
                            self._unauthorized_entries_session += 1
                            triggers.append(
                                PendingEventTrigger(
                                    event_type="zone_breach",
                                    track_id=tid,
                                    class_name=det.class_name,
                                    is_person=True,
                                    confidence=det.confidence,
                                    zone_name=zname,
                                    status="SECURITY ALERT",
                                    alert_message=(
                                        f"UNAUTHORIZED PRESENCE DETECTED – ZONE: {zname.upper()} – "
                                        f"TRACKING ID: {tid} – STATUS: SECURITY ALERT"
                                    ),
                                    bbox_px=det.bbox_px,
                                    bbox_norm=det.bbox_norm,
                                    label_text=label_text,
                                )
                            )

                # Trigger 2: Virtual Tripwire crossing
                if det.is_person and crossed_wires:
                    for wire in crossed_wires:
                        wid = wire["id"]
                        wname = wire["name"]
                        wdir = wire["direction"].upper()
                        last_w = state.last_tripwire_alert.get(wid, 0.0)
                        if (now_mono - last_w) >= cooldown:
                            state.last_tripwire_alert[wid] = now_mono
                            state.has_general_alerted = True
                            state.last_general_alert_mono = now_mono
                            self._unauthorized_entries_session += 1
                            triggers.append(
                                PendingEventTrigger(
                                    event_type="zone_breach",
                                    track_id=tid,
                                    class_name=det.class_name,
                                    is_person=True,
                                    confidence=det.confidence,
                                    zone_name=f"{wname} ({wdir})",
                                    status="TRIPWIRE BREACH",
                                    alert_message=(
                                        f"UNAUTHORIZED PRESENCE DETECTED – ZONE: {wname.upper()} ({wdir}) – "
                                        f"TRACKING ID: {tid} – STATUS: SECURITY ALERT"
                                    ),
                                    bbox_px=det.bbox_px,
                                    bbox_norm=det.bbox_norm,
                                    label_text=label_text,
                                )
                            )

                # Trigger 3: Unauthorized person in Armed Mode (once per continuous track, no spam)
                if (
                    det.is_person
                    and is_unauthorized
                    and not state.has_general_alerted
                    and not any(t.track_id == tid for t in triggers)
                    and state.frames_seen >= 2
                ):
                    state.has_general_alerted = True
                    state.last_general_alert_mono = now_mono
                    self._unauthorized_entries_session += 1
                    triggers.append(
                        PendingEventTrigger(
                            event_type="unauthorized_entry",
                            track_id=tid,
                            class_name=det.class_name,
                            is_person=True,
                            confidence=det.confidence,
                            zone_name=primary_zone_name,
                            status="SECURITY ALERT",
                            alert_message=(
                                f"UNAUTHORIZED PRESENCE DETECTED – ZONE: {primary_zone_name.upper()} – "
                                f"TRACKING ID: {tid} – STATUS: SECURITY ALERT"
                            ),
                            bbox_px=det.bbox_px,
                            bbox_norm=det.bbox_norm,
                            label_text=label_text,
                        )
                    )
                # Trigger 4: Disarmed human detection log (once per continuous track)
                elif (
                    det.is_person
                    and not is_unauthorized
                    and save_all_human
                    and not state.has_general_alerted
                    and state.frames_seen >= 2
                ):
                    state.has_general_alerted = True
                    state.last_general_alert_mono = now_mono
                    triggers.append(
                        PendingEventTrigger(
                            event_type="human_detected",
                            track_id=tid,
                            class_name=det.class_name,
                            is_person=True,
                            confidence=det.confidence,
                            zone_name=primary_zone_name,
                            status="DETECTED",
                            alert_message=(
                                f"PERSON DETECTED – ZONE: {primary_zone_name.upper()} – "
                                f"TRACKING ID: {tid} – STATUS: MONITORED"
                            ),
                            bbox_px=det.bbox_px,
                            bbox_norm=det.bbox_norm,
                            label_text=label_text,
                        )
                    )
                # Trigger 5: Animal detection log (once per continuous track; never labeled as person)
                elif (
                    not det.is_person
                    and save_animals
                    and not state.has_general_alerted
                    and state.frames_seen >= 2
                ):
                    state.has_general_alerted = True
                    state.last_general_alert_mono = now_mono
                    triggers.append(
                        PendingEventTrigger(
                            event_type="animal_detected",
                            track_id=tid,
                            class_name=det.class_name,
                            is_person=False,
                            confidence=det.confidence,
                            zone_name=primary_zone_name,
                            status="ANIMAL",
                            alert_message=(
                                f"ANIMAL DETECTED ({det.class_name.upper()}) – ZONE: {primary_zone_name.upper()} – "
                                f"TRACKING ID: {tid}"
                            ),
                            bbox_px=det.bbox_px,
                            bbox_norm=det.bbox_norm,
                            label_text=label_text,
                        )
                    )

                serialized.append(
                    {
                        "track_id": tid,
                        "class_name": det.class_name,
                        "role_label": role_label,
                        "label": label_text,
                        "is_person": det.is_person,
                        "is_unauthorized": is_unauthorized,
                        "confidence": round(det.confidence, 4),
                        "confidence_pct": conf_pct,
                        "bbox": list(det.bbox_norm),
                        "face_bbox": list(det.face_bbox_norm) if det.face_bbox_norm else None,
                        "center": list(det.center_norm),
                        "ground_point": list(det.ground_norm),
                        "zones": list(curr_zone_map.values()),
                        "zone_status": "RESTRICTED ZONE" if in_restricted_zone else ("ARMED PERIMETER" if is_unauthorized else "CLEAR"),
                        "distance_m": dist_m,
                        "distance_approx": dist_m is not None,
                        "timestamp": now_iso,
                    }
                )

            # Expire stale tracks
            expired = [tid for tid, st in self._tracks.items() if tid not in seen_ids and (now_mono - st.last_seen_mono) > expiry]
            for tid in expired:
                self._tracks.pop(tid, None)

        return serialized, triggers

    def get_active_summary(self) -> dict[str, Any]:
        with self._lock:
            now_mono = time.monotonic()
            active = [st for st in self._tracks.values() if (now_mono - st.last_seen_mono) <= 1.5]
            active_people = [st.track_id for st in active if st.is_person]
            active_animals = [st.track_id for st in active if not st.is_person]
            return {
                "active_people_count": len(active_people),
                "active_animal_count": len(active_animals),
                "active_track_ids": sorted([st.track_id for st in active]),
                "total_unique_people_session": len(self._total_people_seen_ids),
                "unauthorized_entries_session": self._unauthorized_entries_session,
            }


object_tracker = ObjectTracker()
