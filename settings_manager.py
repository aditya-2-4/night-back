"""Persistent application settings manager with encrypted notification secrets."""

from __future__ import annotations

import copy
import os
import threading
from datetime import datetime, timezone
from typing import Any

from auth_security import decrypt_secret, encrypt_secret
from database import db


import torch

def _default_imgsz() -> int:
    env_val = os.getenv("NIGHTWATCH_IMGSZ", "").strip()
    if env_val:
        return int(env_val)
    return 640 if torch.cuda.is_available() else 320


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


DEFAULT_SETTINGS: dict[str, Any] = {
    "system": {
        "armed_mode": True,
        "alert_cooldown_seconds": 20.0,
        "track_expiry_seconds": 4.0,
        "save_all_human_events": True,
        "save_animal_events": True,
        "save_event_clips": True,
    },
    "nvr": {
        "enabled": not bool(os.getenv("RENDER")),
        "retention_minutes": 120,
        "segment_minutes": 5,
        "event_clip_seconds": 20,
    },
    "ai": {
        "model_name": os.getenv("NIGHTWATCH_MODEL", "yolo11n.pt"),
        "confidence_threshold": float(os.getenv("NIGHTWATCH_CONFIDENCE", "0.40")),
        "iou_threshold": float(os.getenv("NIGHTWATCH_IOU", "0.45")),
        "imgsz": _default_imgsz(),
        "run_on_enhanced": False,
        "jpeg_quality": 78,
        "display_max_width": 1280,
    },
    "night_vision": {
        "enabled": True,
        "gamma": 1.35,
        "clahe_clip": 2.4,
        "denoise_strength": 1,
        "brightness": 8,
        "contrast": 1.12,
        "scanlines": True,
        "vignette": True,
    },
    "calibration": {
        "calibrated": False,
        "mode": "reference_height",  # "reference_height" | "camera_geometry" | "homography"
        "ref_distance_m": 10.0,
        "ref_pixel_height": 180.0,
        "camera_height_m": 3.0,
        "camera_tilt_deg": 18.0,
        "vertical_fov_deg": 55.0,
        "assumed_person_height_m": 1.72,
        "homography_image_points": [],
        "homography_world_points": [],
    },
    "notifications": {
        "siren_http": {
            "enabled": False,
            "url": "",
            "method": "POST",
            "auth_header_encrypted": "",
            "payload_json": '{"state": "ON"}',
        },
        "siren_gpio": {
            "enabled": False,
            "pin": 18,
            "duration_seconds": 5,
        },
        "twilio_sms": {
            "enabled": False,
            "account_sid": "",
            "auth_token_encrypted": "",
            "from_number": "",
            "to_number": "",
        },
        "telegram": {
            "enabled": False,
            "bot_token_encrypted": "",
            "chat_id": "",
        },
        "webhook": {
            "enabled": False,
            "url": "",
            "secret_encrypted": "",
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


class SettingsManager:
    """Thread-safe manager for runtime & persisted configuration."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        stored = db.get_setting("nightwatch_settings", {})
        self._settings = _deep_merge(DEFAULT_SETTINGS, stored if isinstance(stored, dict) else {})

    def get_internal(self) -> dict[str, Any]:
        """Return full internal settings (with decrypted secrets for backend modules only)."""
        with self._lock:
            data = copy.deepcopy(self._settings)
        notif = data["notifications"]
        notif["siren_http"]["auth_header"] = decrypt_secret(notif["siren_http"].get("auth_header_encrypted", ""))
        notif["twilio_sms"]["auth_token"] = decrypt_secret(notif["twilio_sms"].get("auth_token_encrypted", ""))
        notif["telegram"]["bot_token"] = decrypt_secret(notif["telegram"].get("bot_token_encrypted", ""))
        notif["webhook"]["secret"] = decrypt_secret(notif["webhook"].get("secret_encrypted", ""))
        return data

    def get_public(self) -> dict[str, Any]:
        """Return settings safe for browser exposure (all secrets masked, never returned)."""
        with self._lock:
            data = copy.deepcopy(self._settings)
        notif = data["notifications"]
        notif["siren_http"]["has_auth_header"] = bool(notif["siren_http"].pop("auth_header_encrypted", ""))
        notif["twilio_sms"]["has_auth_token"] = bool(notif["twilio_sms"].pop("auth_token_encrypted", ""))
        notif["telegram"]["has_bot_token"] = bool(notif["telegram"].pop("bot_token_encrypted", ""))
        notif["webhook"]["has_secret"] = bool(notif["webhook"].pop("secret_encrypted", ""))
        return data

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist a partial settings update."""
        with self._lock:
            updated = copy.deepcopy(self._settings)

            if "system" in patch and isinstance(patch["system"], dict):
                s = patch["system"]
                if "armed_mode" in s:
                    updated["system"]["armed_mode"] = bool(s["armed_mode"])
                if "alert_cooldown_seconds" in s:
                    updated["system"]["alert_cooldown_seconds"] = max(2.0, min(300.0, float(s["alert_cooldown_seconds"])))
                if "track_expiry_seconds" in s:
                    updated["system"]["track_expiry_seconds"] = max(1.0, min(30.0, float(s["track_expiry_seconds"])))
                if "save_all_human_events" in s:
                    updated["system"]["save_all_human_events"] = bool(s["save_all_human_events"])
                if "save_animal_events" in s:
                    updated["system"]["save_animal_events"] = bool(s["save_animal_events"])
                if "save_event_clips" in s:
                    updated["system"]["save_event_clips"] = bool(s["save_event_clips"])

            if "nvr" in patch and isinstance(patch["nvr"], dict):
                nvr = patch["nvr"]
                if "enabled" in nvr:
                    updated["nvr"]["enabled"] = bool(nvr["enabled"])
                if "retention_minutes" in nvr:
                    updated["nvr"]["retention_minutes"] = max(15, min(720, int(nvr["retention_minutes"])))
                if "segment_minutes" in nvr:
                    updated["nvr"]["segment_minutes"] = max(1, min(30, int(nvr["segment_minutes"])))
                if "event_clip_seconds" in nvr:
                    updated["nvr"]["event_clip_seconds"] = max(5, min(60, int(nvr["event_clip_seconds"])))

            if "ai" in patch and isinstance(patch["ai"], dict):
                a = patch["ai"]
                if "model_name" in a and str(a["model_name"]).strip():
                    updated["ai"]["model_name"] = str(a["model_name"]).strip()
                if "confidence_threshold" in a:
                    updated["ai"]["confidence_threshold"] = max(0.10, min(0.95, float(a["confidence_threshold"])))
                if "iou_threshold" in a:
                    updated["ai"]["iou_threshold"] = max(0.10, min(0.95, float(a["iou_threshold"])))
                if "imgsz" in a:
                    val = int(a["imgsz"])
                    updated["ai"]["imgsz"] = val if val in (320, 416, 512, 640, 800, 960) else 640
                if "run_on_enhanced" in a:
                    updated["ai"]["run_on_enhanced"] = bool(a["run_on_enhanced"])
                if "jpeg_quality" in a:
                    updated["ai"]["jpeg_quality"] = max(40, min(95, int(a["jpeg_quality"])))
                if "display_max_width" in a:
                    updated["ai"]["display_max_width"] = max(640, min(3840, int(a["display_max_width"])))

            if "night_vision" in patch and isinstance(patch["night_vision"], dict):
                nv = patch["night_vision"]
                if "enabled" in nv:
                    updated["night_vision"]["enabled"] = bool(nv["enabled"])
                if "gamma" in nv:
                    updated["night_vision"]["gamma"] = max(0.4, min(3.0, float(nv["gamma"])))
                if "clahe_clip" in nv:
                    updated["night_vision"]["clahe_clip"] = max(0.5, min(8.0, float(nv["clahe_clip"])))
                if "denoise_strength" in nv:
                    updated["night_vision"]["denoise_strength"] = max(0, min(3, int(nv["denoise_strength"])))
                if "brightness" in nv:
                    updated["night_vision"]["brightness"] = max(-60, min(80, int(nv["brightness"])))
                if "contrast" in nv:
                    updated["night_vision"]["contrast"] = max(0.5, min(2.5, float(nv["contrast"])))
                if "scanlines" in nv:
                    updated["night_vision"]["scanlines"] = bool(nv["scanlines"])
                if "vignette" in nv:
                    updated["night_vision"]["vignette"] = bool(nv["vignette"])

            if "calibration" in patch and isinstance(patch["calibration"], dict):
                cal = patch["calibration"]
                for key in ("calibrated",):
                    if key in cal:
                        updated["calibration"][key] = bool(cal[key])
                if "mode" in cal and cal["mode"] in ("reference_height", "camera_geometry", "homography"):
                    updated["calibration"]["mode"] = cal["mode"]
                for num_key in (
                    "ref_distance_m",
                    "ref_pixel_height",
                    "camera_height_m",
                    "camera_tilt_deg",
                    "vertical_fov_deg",
                    "assumed_person_height_m",
                ):
                    if num_key in cal:
                        updated["calibration"][num_key] = float(cal[num_key])
                if "homography_image_points" in cal and isinstance(cal["homography_image_points"], list):
                    updated["calibration"]["homography_image_points"] = cal["homography_image_points"]
                if "homography_world_points" in cal and isinstance(cal["homography_world_points"], list):
                    updated["calibration"]["homography_world_points"] = cal["homography_world_points"]

            if "notifications" in patch and isinstance(patch["notifications"], dict):
                npatch = patch["notifications"]
                if "siren_http" in npatch and isinstance(npatch["siren_http"], dict):
                    sh = npatch["siren_http"]
                    for k in ("enabled", "url", "method", "payload_json"):
                        if k in sh:
                            updated["notifications"]["siren_http"][k] = bool(sh[k]) if k == "enabled" else str(sh[k])
                    if sh.get("auth_header"):
                        updated["notifications"]["siren_http"]["auth_header_encrypted"] = encrypt_secret(str(sh["auth_header"]))
                if "siren_gpio" in npatch and isinstance(npatch["siren_gpio"], dict):
                    sg = npatch["siren_gpio"]
                    if "enabled" in sg:
                        updated["notifications"]["siren_gpio"]["enabled"] = bool(sg["enabled"])
                    if "pin" in sg:
                        updated["notifications"]["siren_gpio"]["pin"] = int(sg["pin"])
                    if "duration_seconds" in sg:
                        updated["notifications"]["siren_gpio"]["duration_seconds"] = max(1, min(60, int(sg["duration_seconds"])))
                if "twilio_sms" in npatch and isinstance(npatch["twilio_sms"], dict):
                    tw = npatch["twilio_sms"]
                    for k in ("enabled", "account_sid", "from_number", "to_number"):
                        if k in tw:
                            updated["notifications"]["twilio_sms"][k] = bool(tw[k]) if k == "enabled" else str(tw[k]).strip()
                    if tw.get("auth_token"):
                        updated["notifications"]["twilio_sms"]["auth_token_encrypted"] = encrypt_secret(str(tw["auth_token"]).strip())
                if "telegram" in npatch and isinstance(npatch["telegram"], dict):
                    tg = npatch["telegram"]
                    if "enabled" in tg:
                        updated["notifications"]["telegram"]["enabled"] = bool(tg["enabled"])
                    if "chat_id" in tg:
                        updated["notifications"]["telegram"]["chat_id"] = str(tg["chat_id"]).strip()
                    if tg.get("bot_token"):
                        updated["notifications"]["telegram"]["bot_token_encrypted"] = encrypt_secret(str(tg["bot_token"]).strip())
                if "webhook" in npatch and isinstance(npatch["webhook"], dict):
                    wh = npatch["webhook"]
                    if "enabled" in wh:
                        updated["notifications"]["webhook"]["enabled"] = bool(wh["enabled"])
                    if "url" in wh:
                        updated["notifications"]["webhook"]["url"] = str(wh["url"]).strip()
                    if wh.get("secret"):
                        updated["notifications"]["webhook"]["secret_encrypted"] = encrypt_secret(str(wh["secret"]).strip())

            self._settings = updated
            db.set_setting("nightwatch_settings", self._settings, _utc_iso())

        return self.get_public()


settings_manager = SettingsManager()
