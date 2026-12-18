"""External security notifications: Siren (HTTP relay/GPIO), Twilio SMS, Telegram Bot, Webhook.
All channels are disabled by default and fire ONLY when explicitly enabled and configured."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from auth_security import SNAPSHOTS_DIR, logger
from settings_manager import settings_manager


class NotificationManager:
    """Dispatches alerts to configured hardware relays and messaging endpoints."""

    def dispatch_event(self, event: dict[str, Any]) -> None:
        """Fire enabled notification channels for unauthorized/breach events."""
        if event.get("event_type") not in ("zone_breach", "unauthorized_entry"):
            return

        cfg = settings_manager.get_internal().get("notifications", {})
        snapshot_path: Optional[Path] = None
        if event.get("snapshot_annotated"):
            candidate = SNAPSHOTS_DIR / event["snapshot_annotated"]
            if candidate.exists():
                snapshot_path = candidate

        if cfg.get("siren_http", {}).get("enabled"):
            self._trigger_siren_http(cfg["siren_http"], event)

        if cfg.get("siren_gpio", {}).get("enabled"):
            self._trigger_siren_gpio(cfg["siren_gpio"])

        if cfg.get("twilio_sms", {}).get("enabled"):
            self._send_twilio_sms(cfg["twilio_sms"], event["alert_message"])

        if cfg.get("telegram", {}).get("enabled"):
            self._send_telegram(cfg["telegram"], event["alert_message"], snapshot_path)

        if cfg.get("webhook", {}).get("enabled"):
            self._send_webhook(cfg["webhook"], event)

    def _trigger_siren_http(self, cfg: dict[str, Any], event: dict[str, Any]) -> tuple[bool, str]:
        url = (cfg.get("url") or "").strip()
        if not url:
            return False, "HTTP relay URL not configured"
        headers = {"Content-Type": "application/json"}
        if cfg.get("auth_header"):
            headers["Authorization"] = cfg["auth_header"]
        method = (cfg.get("method") or "POST").upper()
        try:
            payload = json.loads(cfg.get("payload_json") or '{"state": "ON"}')
        except Exception:
            payload = {"state": "ON"}
        payload["event_id"] = event.get("id")
        payload["alert"] = event.get("alert_message")
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.request(method, url, json=payload, headers=headers)
            logger.info("HTTP siren relay triggered (%s -> HTTP %d)", url, resp.status_code)
            return resp.is_success, f"HTTP {resp.status_code}"
        except Exception as exc:
            logger.error("HTTP siren relay error: %s", exc)
            return False, str(exc)

    def _trigger_siren_gpio(self, cfg: dict[str, Any]) -> tuple[bool, str]:
        pin = int(cfg.get("pin", 18))
        duration = int(cfg.get("duration_seconds", 5))
        try:
            import RPi.GPIO as GPIO  # type: ignore

            GPIO.setmode(GPIO.BCM)
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.HIGH)
            time.sleep(min(15, max(1, duration)))
            GPIO.output(pin, GPIO.LOW)
            logger.info("GPIO siren triggered on BCM pin %d for %ds", pin, duration)
            return True, f"GPIO pin {pin} pulsed"
        except ImportError:
            msg = "RPi.GPIO not available on this host OS; GPIO siren requires Raspberry Pi hardware."
            logger.warning(msg)
            return False, msg
        except Exception as exc:
            logger.error("GPIO siren error: %s", exc)
            return False, str(exc)

    def _send_twilio_sms(self, cfg: dict[str, Any], message: str) -> tuple[bool, str]:
        sid = (cfg.get("account_sid") or "").strip()
        token = (cfg.get("auth_token") or "").strip()
        from_num = (cfg.get("from_number") or "").strip()
        to_num = (cfg.get("to_number") or "").strip()
        if not all([sid, token, from_num, to_num]):
            return False, "Twilio SID, auth token, from_number, and to_number are required."
        url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(
                    url,
                    auth=(sid, token),
                    data={"From": from_num, "To": to_num, "Body": f"[NightWatch AI] {message}"},
                )
            if resp.is_success:
                logger.info("Twilio SMS alert sent to %s", to_num)
                return True, "SMS sent"
            logger.error("Twilio SMS failed: HTTP %d %s", resp.status_code, resp.text[:200])
            return False, f"Twilio HTTP {resp.status_code}"
        except Exception as exc:
            logger.error("Twilio SMS error: %s", exc)
            return False, str(exc)

    def _send_telegram(self, cfg: dict[str, Any], message: str, photo_path: Optional[Path] = None) -> tuple[bool, str]:
        token = (cfg.get("bot_token") or "").strip()
        chat_id = (cfg.get("chat_id") or "").strip()
        if not token or not chat_id:
            return False, "Telegram bot token and chat ID are required."
        try:
            with httpx.Client(timeout=10.0) as client:
                if photo_path and photo_path.exists():
                    url = f"https://api.telegram.org/bot{token}/sendPhoto"
                    with photo_path.open("rb") as f:
                        resp = client.post(
                            url,
                            data={"chat_id": chat_id, "caption": f"🚨 NightWatch AI\n{message}"},
                            files={"photo": (photo_path.name, f, "image/jpeg")},
                        )
                else:
                    url = f"https://api.telegram.org/bot{token}/sendMessage"
                    resp = client.post(url, json={"chat_id": chat_id, "text": f"🚨 NightWatch AI\n{message}"})
            if resp.is_success:
                logger.info("Telegram alert delivered to chat %s", chat_id)
                return True, "Telegram alert sent"
            return False, f"Telegram HTTP {resp.status_code}"
        except Exception as exc:
            logger.error("Telegram error: %s", exc)
            return False, str(exc)

    def _send_webhook(self, cfg: dict[str, Any], event: dict[str, Any]) -> tuple[bool, str]:
        url = (cfg.get("url") or "").strip()
        if not url:
            return False, "Webhook URL is required."
        body_bytes = json.dumps({"source": "NightWatch AI", "event": event}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        secret = (cfg.get("secret") or "").strip()
        if secret:
            sig = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
            headers["X-NightWatch-Signature"] = f"sha256={sig}"
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.post(url, content=body_bytes, headers=headers)
            if resp.is_success:
                logger.info("Webhook alert delivered (%s)", url)
                return True, f"Webhook HTTP {resp.status_code}"
            return False, f"Webhook HTTP {resp.status_code}"
        except Exception as exc:
            logger.error("Webhook error: %s", exc)
            return False, str(exc)

    def test_channel(self, channel: str) -> dict[str, Any]:
        cfg = settings_manager.get_internal().get("notifications", {})
        sample_event = {
            "id": "test_notification",
            "event_type": "unauthorized_entry",
            "alert_message": "TEST ALERT – NIGHTWATCH AI PERIMETER NOTIFICATION VERIFICATION",
        }
        if channel == "siren_http":
            ok, msg = self._trigger_siren_http(cfg.get("siren_http", {}), sample_event)
        elif channel == "siren_gpio":
            ok, msg = self._trigger_siren_gpio(cfg.get("siren_gpio", {}))
        elif channel == "twilio_sms":
            ok, msg = self._send_twilio_sms(cfg.get("twilio_sms", {}), sample_event["alert_message"])
        elif channel == "telegram":
            ok, msg = self._send_telegram(cfg.get("telegram", {}), sample_event["alert_message"], None)
        elif channel == "webhook":
            ok, msg = self._send_webhook(cfg.get("webhook", {}), sample_event)
        else:
            return {"success": False, "message": f"Unknown notification channel '{channel}'"}
        return {"success": ok, "message": msg}


notification_manager = NotificationManager()
