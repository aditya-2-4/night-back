"""Real camera connection, smart IP stream auto-discovery, and latest-frame capture buffer."""

from __future__ import annotations

import concurrent.futures
import os
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urlparse, urlunparse

import cv2
import httpx
import numpy as np

from auth_security import (
    decrypt_secret,
    encrypt_secret,
    logger,
    mask_stream_url,
    validate_camera_url,
)
from database import db

# Force low-latency TCP transport & 5s timeout for OpenCV FFmpeg RTSP backend
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000|rw_timeout;5000000",
)

# Common vendor stream paths probed when user provides an IP without a known endpoint
_COMMON_RTSP_PATHS = [
    "/stream1",                             # TP-Link Tapo / generic
    "/stream2",                             # TP-Link Tapo substream (fast)
    "/Streaming/Channels/102",              # Hikvision substream
    "/Streaming/Channels/101",              # Hikvision mainstream
    "/cam/realmonitor?channel=1&subtype=1", # Dahua / Amcrest substream
    "/cam/realmonitor?channel=1&subtype=0", # Dahua / Amcrest mainstream
    "/h264Preview_01_sub",                  # Reolink substream
    "/h264Preview_01_main",                 # Reolink mainstream
    "/live/ch00_0",                         # Generic H.264 IPC
    "/live",
    "/11",
    "/12",
    "/",
]

_COMMON_HTTP_PATHS = [
    "/stream",          # ESP32-CAM CameraWebServer
    "/video",           # Android IP Webcam / generic MJPEG
    "/mjpeg",
    "/videofeed",       # DroidCam / IP Webcam
    "/mjpg/video.mjpg", # Axis / generic MJPEG
    "/cam.mjpg",
]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_host_display(url: str, fallback_ip: str = "") -> str:
    if fallback_ip:
        return fallback_ip
    try:
        parsed = urlparse(url)
        return parsed.hostname or "unknown"
    except Exception:
        return "unknown"


def _parse_ip_and_optional_port(ip_input: str, explicit_port: Optional[int]) -> tuple[str, Optional[int]]:
    """Allow users to type either '192.168.1.20' or '192.168.1.20:81' in the IP field."""
    raw = (ip_input or "").strip()
    if not raw:
        return "", explicit_port
    # Strip accidental scheme if typed into IP box
    if "://" in raw:
        parsed = urlparse(raw)
        return parsed.hostname or raw, explicit_port or parsed.port
    # Handle IPv4:port (skip raw IPv6 without brackets)
    if raw.count(":") == 1 and not raw.startswith("["):
        host, port_str = raw.split(":", 1)
        if port_str.isdigit():
            return host.strip(), explicit_port or int(port_str)
    return raw, explicit_port


def _is_tcp_port_open(host: str, port: int, timeout: float = 0.8) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _probe_single_candidate(proto_kind: str, url: str) -> Optional[dict[str, Any]]:
    """Verify whether a candidate stream URL yields at least 1 real decodable video frame."""
    t0 = time.perf_counter()
    if proto_kind in ("http_mjpeg", "esp32_cam"):
        reader = _HttpMjpegStreamReader(url, timeout=2.5)
        opened, err = reader.open()
        if opened:
            got_frame, frame = reader.read()
            reader.close()
            if got_frame and frame is not None:
                h, w = frame.shape[:2]
                return {
                    "protocol": proto_kind,
                    "url": url,
                    "masked_url": mask_stream_url(url),
                    "resolution": f"{w}x{h}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
        elif "401" in err or "403" in err:
            return {"auth_error": True, "url": url, "error": err}
        return None

    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    try:
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000)
        if not cap.isOpened():
            return None
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            return {
                "protocol": "rtsp",
                "url": url,
                "masked_url": mask_stream_url(url),
                "resolution": f"{w}x{h}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        return None
    finally:
        cap.release()


def _build_stream_url(
    protocol: str,
    full_url: str,
    ip: str,
    port: Optional[int],
    stream_path: str,
    username: str,
    password: str,
) -> tuple[bool, str, str]:
    """Assemble and validate the camera stream URL. Returns (ok, url_or_error, resolved_ip)."""
    proto = (protocol or "rtsp").lower().strip()
    allow_test_video = os.getenv("NIGHTWATCH_ALLOW_TEST_VIDEO", "false").lower() == "true"

    if proto == "webcam":
        idx_str = (full_url or ip or "0").strip()
        try:
            cam_idx = max(0, min(10, int(idx_str)))
        except ValueError:
            cam_idx = 0
        return True, f"webcam://{cam_idx}", f"LOCAL-CAM-{cam_idx}"

    if proto == "test_video":
        if not allow_test_video:
            return False, "Test video file input is disabled by server configuration.", ""
        path_str = (full_url or stream_path or "").strip()
        if not path_str:
            return False, "Provide a valid local video file path for test input.", ""
        p = Path(path_str).expanduser()
        if not p.exists() or not p.is_file():
            return False, f"Test video file not found: {p}", ""
        return True, str(p.resolve()), "LOCAL-TEST-FILE"

    raw_url = (full_url or "").strip()
    if raw_url:
        parsed = urlparse(raw_url)
        scheme = (parsed.scheme or "").lower()
        if not scheme:
            default_scheme = "http" if proto in ("http_mjpeg", "esp32_cam") else "rtsp"
            raw_url = f"{default_scheme}://{raw_url}"
            parsed = urlparse(raw_url)

        if (username or password) and parsed.username is None:
            u = quote(username or "", safe="")
            p = quote(password or "", safe="")
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = f"{u}:{p}@{host}"
            if parsed.port:
                netloc += f":{parsed.port}"
            raw_url = urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))

        ok, err = validate_camera_url(raw_url)
        if not ok:
            return False, err, ""
        return True, raw_url, _extract_host_display(raw_url, ip)

    clean_ip, resolved_port = _parse_ip_and_optional_port(ip, port)
    if not clean_ip:
        return False, "Enter either a Full Stream URL or Camera IP Address.", ""

    scheme = "http" if proto in ("http_mjpeg", "esp32_cam") else "rtsp"
    default_port = 554 if scheme == "rtsp" else (81 if proto == "esp32_cam" else 80)
    use_port = int(resolved_port) if resolved_port else default_port
    path = (stream_path or "").strip()
    if path and not path.startswith("/"):
        path = "/" + path
    if not path:
        if proto == "esp32_cam":
            path = "/stream"
        elif proto == "http_mjpeg":
            path = "/video"
        else:
            path = "/stream1"

    host_part = f"[{clean_ip}]" if (":" in clean_ip and not clean_ip.startswith("[")) else clean_ip
    if username or password:
        u = quote(username or "", safe="")
        p = quote(password or "", safe="")
        auth_part = f"{u}:{p}@"
    else:
        auth_part = ""

    built = f"{scheme}://{auth_part}{host_part}:{use_port}{path}"
    ok, err = validate_camera_url(built)
    if not ok:
        return False, err, ""
    return True, built, clean_ip


def _classify_connection_error(url: str, raw_error: str = "") -> tuple[str, str]:
    """Classify connection errors into clear user-facing diagnostics."""
    err_lower = (raw_error or "").lower()
    if any(k in err_lower for k in ("401", "unauthorized", "auth", "forbidden", "403", "password")):
        return "WRONG_CREDENTIALS", "Authentication failed (wrong username or password)."
    if any(k in err_lower for k in ("timed out", "timeout", "etimedout")):
        return "TIMEOUT", "Connection timed out waiting for camera stream."
    if any(k in err_lower for k in ("refused", "unreachable", "name or service not known", "getaddrinfo", "no route", "reset")):
        return "UNREACHABLE", f"Camera host unreachable or port closed ({raw_error})."
    if any(k in err_lower for k in ("codec", "decode", "corrupt", "invalid data", "unsupported")):
        return "UNSUPPORTED_CODEC", "Stream opened but video codec/format could not be decoded."

    try:
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port or (554 if parsed.scheme in ("rtsp", "rtsps") else (443 if parsed.scheme == "https" else 80))
        if host:
            with socket.create_connection((host, port), timeout=2.5):
                pass
            return "UNSUPPORTED_CODEC", "TCP port is reachable, but stream handshake failed (check stream path, credentials, or codec)."
    except socket.timeout:
        return "TIMEOUT", "Connection timed out reaching camera host/port."
    except OSError as exc:
        return "UNREACHABLE", f"Camera unreachable: {exc.strerror or exc}."

    return "UNREACHABLE", raw_error or "Could not connect to camera stream."


class _HttpMjpegStreamReader:
    """Fast HTTP multipart/x-mixed-replace MJPEG reader for ESP32-CAM and IP cameras."""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout
        self._client: Optional[httpx.Client] = None
        self._resp: Optional[httpx.Response] = None
        self._iter = None
        self._buffer = bytearray()

    def open(self) -> tuple[bool, str]:
        try:
            self._client = httpx.Client(
                timeout=httpx.Timeout(connect=self.timeout, read=8.0, write=5.0, pool=5.0),
                follow_redirects=True,
                verify=False,
            )
            req = self._client.build_request(
                "GET",
                self.url,
                headers={
                    "ngrok-skip-browser-warning": "true",
                    "User-Agent": "NightWatchAI/1.0",
                },
            )
            self._resp = self._client.send(req, stream=True)
            if self._resp.status_code in (401, 403):
                self.close()
                return False, f"HTTP {self._resp.status_code} Unauthorized"
            if self._resp.status_code >= 400:
                code = self._resp.status_code
                self.close()
                return False, f"HTTP {code} error from camera"
            self._iter = self._resp.iter_bytes(chunk_size=32768)
            return True, ""
        except httpx.TimeoutException:
            self.close()
            return False, "Connection timed out"
        except Exception as exc:
            self.close()
            return False, str(exc)

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if not self._iter:
            return False, None
        try:
            while len(self._buffer) < 4_000_000:
                soi = self._buffer.find(b"\xff\xd8")
                if soi != -1:
                    eoi = self._buffer.find(b"\xff\xd9", soi + 2)
                    if eoi != -1:
                        jpg_bytes = bytes(self._buffer[soi : eoi + 2])
                        del self._buffer[: eoi + 2]
                        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            return True, frame
                chunk = next(self._iter, None)
                if chunk is None:
                    return False, None
                self._buffer.extend(chunk)
            self._buffer.clear()
            return False, None
        except Exception:
            return False, None

    def close(self) -> None:
        try:
            if self._resp is not None:
                self._resp.close()
        except Exception:
            pass
        try:
            if self._client is not None:
                self._client.close()
        except Exception:
            pass
        self._resp = None
        self._client = None
        self._iter = None
        self._buffer.clear()


@dataclass
class CameraStatusSnapshot:
    status: str
    camera_name: str
    protocol: str
    camera_ip: str
    masked_url: str
    resolution: str
    width: int
    height: int
    capture_fps: float
    error_code: str
    error_message: str
    reconnect_attempt: int
    is_test_input: bool
    connected_at: Optional[str]


class CameraManager:
    """Manages real camera connection, smart IP discovery, capture thread, and auto-reconnect."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.frame_condition = threading.Condition()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._frame_ts: float = 0.0
        self._fps_timestamps: deque[float] = deque(maxlen=60)

        self._status = "OFFLINE"
        self._camera_name = ""
        self._protocol = "auto"
        self._camera_ip = ""
        self._stream_url = ""
        self._masked_url = ""
        self._width = 0
        self._height = 0
        self._error_code = ""
        self._error_message = ""
        self._reconnect_attempt = 0
        self._is_test_input = False
        self._connected_at: Optional[str] = None
        self._frame_listeners: list[Any] = []

    def add_frame_listener(self, fn: Any) -> None:
        self._frame_listeners.append(fn)

    def _save_camera_config(
        self,
        name: str,
        protocol: str,
        ip: str,
        port: Optional[int],
        stream_path: str,
        stream_url: str,
        username: str,
        password: str,
    ) -> None:
        masked = mask_stream_url(stream_url) if protocol != "test_video" else f"TEST_FILE://{Path(stream_url).name}"
        db.execute("UPDATE camera_configs SET is_active = 0")
        db.execute(
            """
            INSERT INTO camera_configs (
                name, protocol, ip, port, stream_path, masked_url,
                encrypted_url, encrypted_username, encrypted_password, is_active, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                name,
                protocol,
                ip,
                port or 0,
                stream_path,
                masked,
                encrypt_secret(stream_url),
                encrypt_secret(username),
                encrypt_secret(password),
                _utc_iso(),
            ),
        )

    def get_saved_camera_summary(self) -> Optional[dict[str, Any]]:
        row = db.fetch_one("SELECT * FROM camera_configs ORDER BY is_active DESC, id DESC LIMIT 1")
        if not row:
            return None
        return {
            "name": row["name"],
            "protocol": row["protocol"],
            "ip": row["ip"],
            "port": row["port"] or None,
            "stream_path": row["stream_path"],
            "masked_url": row["masked_url"],
            "has_credentials": bool(row["encrypted_username"] or row["encrypted_password"]),
        }

    def auto_discover_stream(
        self,
        ip: str,
        port: Optional[int] = None,
        stream_path: str = "",
        username: str = "",
        password: str = "",
        full_url: str = "",
    ) -> dict[str, Any]:
        """Probe open ports and common camera endpoints in parallel for any camera IP."""
        if full_url.strip():
            # Respect explicit URL if user already gave one
            parsed = urlparse(full_url.strip() if "://" in full_url else f"rtsp://{full_url.strip()}")
            proto_guess = "http_mjpeg" if parsed.scheme in ("http", "https") else "rtsp"
            res = self.test_connection(proto_guess, full_url, ip, port, stream_path, username, password)
            if res["success"]:
                res["protocol"] = proto_guess
                res["stream_path"] = parsed.path or "/"
                res["port"] = parsed.port
                res["url"] = full_url.strip()
            return res

        clean_ip, parsed_port = _parse_ip_and_optional_port(ip, port)
        if not clean_ip:
            return {"success": False, "error_code": "INVALID_URL", "message": "Enter a Camera IP address to auto-detect."}

        # Validate SSRF safety on the host first
        ok_ssrf, err_ssrf = validate_camera_url(f"rtsp://{clean_ip}:{parsed_port or 554}/")
        if not ok_ssrf:
            return {"success": False, "error_code": "INVALID_URL", "message": err_ssrf}

        candidate_ports = [parsed_port] if parsed_port else [554, 81, 8080, 80, 8554, 8081, 4747]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(candidate_ports)) as pool:
            port_results = list(pool.map(lambda p: (p, _is_tcp_port_open(clean_ip, p, 0.85)), candidate_ports))
        open_ports = [p for p, is_open in port_results if is_open]

        if not open_ports:
            is_cloud = bool(os.getenv("RENDER") or os.getenv("RENDER_EXTERNAL_URL"))
            is_local_ip = False
            try:
                ip_obj = ipaddress.ip_address(clean_ip)
                is_local_ip = ip_obj.is_private or ip_obj.is_loopback or clean_ip.startswith("192.0.0.")
            except ValueError:
                pass
            if is_cloud and is_local_ip:
                return {
                    "success": False,
                    "error_code": "UNREACHABLE",
                    "message": (
                        f"Cloud backend cannot reach private/hotspot IP {clean_ip}. "
                        "Use your local dashboard (http://127.0.0.1:5173) on the same Wi-Fi/hotspot, "
                        "or expose the camera via a tunnel (ngrok / localhost.run) and paste the https://.../videofeed URL in FULL STREAM URL."
                    ),
                }
            return {
                "success": False,
                "error_code": "UNREACHABLE",
                "message": f"No open camera ports found on {clean_ip} (checked {', '.join(map(str, candidate_ports))}).",
            }

        auth_part = ""
        if username or password:
            auth_part = f"{quote(username, safe='')}:{quote(password, safe='')}@"
        host_part = f"[{clean_ip}]" if (":" in clean_ip and not clean_ip.startswith("[")) else clean_ip

        candidates: list[tuple[str, str, int, str]] = []  # (proto_kind, url, port, path)
        custom_path = stream_path.strip()
        if custom_path and not custom_path.startswith("/"):
            custom_path = "/" + custom_path

        for p in open_ports:
            if p in (554, 8554):
                paths = ([custom_path] + [x for x in _COMMON_RTSP_PATHS if x != custom_path]) if custom_path else _COMMON_RTSP_PATHS
                for path in paths:
                    candidates.append(("rtsp", f"rtsp://{auth_part}{host_part}:{p}{path}", p, path))
            else:
                proto_kind = "esp32_cam" if p == 81 else "http_mjpeg"
                paths = ([custom_path] + [x for x in _COMMON_HTTP_PATHS if x != custom_path]) if custom_path else _COMMON_HTTP_PATHS
                for path in paths:
                    candidates.append((proto_kind, f"http://{auth_part}{host_part}:{p}{path}", p, path))

        auth_failed = False
        # Probe top candidates in parallel batches so discovery finishes in ~1-3 seconds
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            future_map = {
                pool.submit(_probe_single_candidate, pk, u): (pk, u, prt, pth)
                for pk, u, prt, pth in candidates[:18]
            }
            for fut in concurrent.futures.as_completed(future_map):
                pk, u, prt, pth = future_map[fut]
                try:
                    res = fut.result()
                except Exception:
                    res = None
                if res:
                    if res.get("auth_error"):
                        auth_failed = True
                        continue
                    return {
                        "success": True,
                        "protocol": res["protocol"],
                        "port": prt,
                        "stream_path": pth,
                        "url": res["url"],
                        "masked_url": res["masked_url"],
                        "resolution": res["resolution"],
                        "latency_ms": res["latency_ms"],
                        "camera_ip": clean_ip,
                        "message": f"Auto-detected {res['protocol'].upper()} stream on :{prt}{pth} ({res['resolution']})",
                    }

        if auth_failed:
            return {
                "success": False,
                "error_code": "WRONG_CREDENTIALS",
                "message": f"Camera on {clean_ip} rejected username/password (HTTP 401/403).",
            }

        return {
            "success": False,
            "error_code": "UNSUPPORTED_CODEC",
            "message": f"Port(s) {open_ports} open on {clean_ip}, but no standard RTSP/MJPEG path returned a frame. Check stream path or credentials.",
        }

    def test_connection(
        self,
        protocol: str,
        full_url: str = "",
        ip: str = "",
        port: Optional[int] = None,
        stream_path: str = "",
        username: str = "",
        password: str = "",
    ) -> dict[str, Any]:
        """Synchronously test stream connection by decoding 1 real frame."""
        if (protocol or "").lower().strip() == "auto":
            return self.auto_discover_stream(ip, port, stream_path, username, password, full_url)

        ok, url_or_err, host_disp = _build_stream_url(
            protocol, full_url, ip, port, stream_path, username, password
        )
        if not ok:
            return {"success": False, "error_code": "INVALID_URL", "message": url_or_err}

        url = url_or_err
        t0 = time.perf_counter()

        if protocol in ("http_mjpeg", "esp32_cam"):
            reader = _HttpMjpegStreamReader(url, timeout=5.0)
            opened, err = reader.open()
            if opened:
                got_frame, frame = reader.read()
                reader.close()
                if got_frame and frame is not None:
                    h, w = frame.shape[:2]
                    return {
                        "success": True,
                        "camera_ip": host_disp,
                        "masked_url": mask_stream_url(url),
                        "resolution": f"{w}x{h}",
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "message": f"HTTP MJPEG stream verified ({w}x{h})",
                    }
                code, msg = _classify_connection_error(url, err or "No JPEG frames received")
                return {"success": False, "error_code": code, "message": msg}
            else:
                code, msg = _classify_connection_error(url, err)
                if code == "WRONG_CREDENTIALS":
                    return {"success": False, "error_code": code, "message": msg}

        if protocol == "webcam":
            cam_idx = int(url.replace("webcam://", "")) if url.startswith("webcam://") else 0
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        else:
            backend = cv2.CAP_ANY if protocol == "test_video" else cv2.CAP_FFMPEG
            cap = cv2.VideoCapture(url, backend)
        try:
            if protocol != "webcam":
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
            if not cap.isOpened():
                msg = f"No local camera found at index {cam_idx}" if protocol == "webcam" else "VideoCapture failed to open"
                return {"success": False, "error_code": "UNREACHABLE", "message": msg} if protocol == "webcam" else (lambda c, m: {"success": False, "error_code": c, "message": m})(*_classify_connection_error(url, msg))
            ret, frame = cap.read()
            if not ret or frame is None:
                code, msg = _classify_connection_error(url, "decode failed")
                return {"success": False, "error_code": code, "message": msg}
            h, w = frame.shape[:2]
            return {
                "success": True,
                "camera_ip": host_disp,
                "masked_url": mask_stream_url(url) if protocol != "test_video" else f"TEST_FILE://{Path(url).name}",
                "resolution": f"{w}x{h}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "message": f"Stream verified ({w}x{h})",
            }
        finally:
            cap.release()

    def connect(
        self,
        camera_name: str,
        protocol: str,
        full_url: str = "",
        ip: str = "",
        port: Optional[int] = None,
        stream_path: str = "",
        username: str = "",
        password: str = "",
    ) -> dict[str, Any]:
        """Connect to a real camera stream (with auto-discovery when protocol='auto')."""
        clean_ip, parsed_port = _parse_ip_and_optional_port(ip, port)

        if not password and not username and not full_url:
            saved = db.fetch_one("SELECT * FROM camera_configs ORDER BY is_active DESC, id DESC LIMIT 1")
            if saved and saved.get("ip") == clean_ip:
                username = decrypt_secret(saved.get("encrypted_username", ""))
                password = decrypt_secret(saved.get("encrypted_password", ""))

        resolved_protocol = (protocol or "auto").lower().strip()
        resolved_full_url = full_url.strip()
        resolved_port = parsed_port
        resolved_path = stream_path.strip()

        if resolved_protocol == "auto":
            discovered = self.auto_discover_stream(
                clean_ip,
                resolved_port,
                resolved_path,
                username,
                password,
                resolved_full_url,
            )
            if not discovered.get("success"):
                with self._lock:
                    self._status = "ERROR"
                    self._error_code = discovered.get("error_code", "UNREACHABLE")
                    self._error_message = discovered.get("message", "Auto-discovery failed")
                return {
                    "success": False,
                    "status": "ERROR",
                    "error_code": self._error_code,
                    "message": self._error_message,
                    "camera": self.get_status_dict(),
                }
            resolved_protocol = discovered.get("protocol", "rtsp")
            resolved_full_url = discovered.get("url", resolved_full_url)
            resolved_port = discovered.get("port", resolved_port)
            resolved_path = discovered.get("stream_path", resolved_path)

        ok, url_or_err, host_disp = _build_stream_url(
            resolved_protocol,
            resolved_full_url,
            clean_ip,
            resolved_port,
            resolved_path,
            username,
            password,
        )
        if not ok:
            with self._lock:
                self._status = "ERROR"
                self._error_code = "INVALID_URL"
                self._error_message = url_or_err
            return {"success": False, "error_code": "INVALID_URL", "message": url_or_err}

        self.disconnect(clear_config=False)

        stream_url = url_or_err
        masked = mask_stream_url(stream_url) if resolved_protocol != "test_video" else f"TEST_FILE://{Path(stream_url).name}"
        clean_name = (camera_name or "Perimeter Cam 01").strip()

        self._save_camera_config(
            name=clean_name,
            protocol=resolved_protocol,
            ip=host_disp,
            port=resolved_port,
            stream_path=resolved_path,
            stream_url=stream_url,
            username=username,
            password=password,
        )

        with self._lock:
            self._stop_event.clear()
            self._status = "CONNECTING"
            self._camera_name = clean_name
            self._protocol = resolved_protocol
            self._camera_ip = host_disp
            self._stream_url = stream_url
            self._masked_url = masked
            self._width = 0
            self._height = 0
            self._error_code = ""
            self._error_message = ""
            self._reconnect_attempt = 0
            self._is_test_input = resolved_protocol == "test_video"
            self._connected_at = None
            self._latest_frame = None
            self._fps_timestamps.clear()

        logger.info("Connecting camera '%s' (%s) at %s", clean_name, resolved_protocol, masked)
        self._thread = threading.Thread(target=self._capture_loop, name="NightWatch-Capture", daemon=True)
        self._thread.start()

        deadline = time.monotonic() + 3.5
        while time.monotonic() < deadline:
            st = self.get_status()
            if st.status in ("CONNECTED", "ERROR", "RECONNECTING"):
                break
            time.sleep(0.05)

        st = self.get_status()
        return {
            "success": st.status in ("CONNECTED", "CONNECTING"),
            "status": st.status,
            "error_code": st.error_code,
            "message": st.error_message or f"Camera status: {st.status}",
            "camera": self.get_status_dict(),
        }

    def disconnect(self, clear_config: bool = True) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

        with self._lock:
            self._status = "OFFLINE"
            self._latest_frame = None
            self._width = 0
            self._height = 0
            self._fps_timestamps.clear()
            self._reconnect_attempt = 0
            self._connected_at = None
            if clear_config:
                self._error_code = ""
                self._error_message = ""
        with self.frame_condition:
            self.frame_condition.notify_all()
        logger.info("Camera disconnected (CAMERA OFFLINE)")

    def _publish_frame(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        h, w = frame.shape[:2]
        with self._lock:
            self._latest_frame = frame
            self._frame_id += 1
            self._frame_ts = now
            self._width = w
            self._height = h
            self._fps_timestamps.append(now)
            if self._status != "CONNECTED":
                self._status = "CONNECTED"
                self._error_code = ""
                self._error_message = ""
                self._reconnect_attempt = 0
                if not self._connected_at:
                    self._connected_at = _utc_iso()
        with self.frame_condition:
            self.frame_condition.notify_all()
        for listener in self._frame_listeners:
            try:
                listener(frame, now)
            except Exception:
                pass

    def _capture_loop(self) -> None:
        backoff_schedule = [1.0, 2.0, 4.0, 8.0, 15.0]
        attempt = 0

        while not self._stop_event.is_set():
            with self._lock:
                url = self._stream_url
                proto = self._protocol

            if proto in ("http_mjpeg", "esp32_cam"):
                reader = _HttpMjpegStreamReader(url, timeout=5.0)
                opened, err = reader.open()
                if opened:
                    try:
                        empty_reads = 0
                        while not self._stop_event.is_set():
                            ok, frame = reader.read()
                            if ok and frame is not None:
                                attempt = 0
                                empty_reads = 0
                                self._publish_frame(frame)
                            else:
                                empty_reads += 1
                                if empty_reads >= 3:
                                    err = "Stream interrupted"
                                    break
                    finally:
                        reader.close()

                if self._stop_event.is_set():
                    break

                if attempt == 0 and err and "HTTP 401" not in err and "HTTP 403" not in err:
                    if self._run_opencv_capture(url, proto):
                        continue
                code, msg = _classify_connection_error(url, err)
            else:
                had_frames, err_str = self._run_opencv_capture_with_error(url, proto)
                if self._stop_event.is_set():
                    break
                if had_frames:
                    attempt = 0
                    code, msg = ("TIMEOUT", "Stream connection dropped; attempting reconnect...")
                else:
                    code, msg = _classify_connection_error(url, err_str)

            attempt += 1
            delay = backoff_schedule[min(attempt - 1, len(backoff_schedule) - 1)]
            with self._lock:
                self._latest_frame = None
                self._fps_timestamps.clear()
                self._reconnect_attempt = attempt
                self._error_code = code
                self._error_message = msg
                self._status = "ERROR" if code in ("WRONG_CREDENTIALS", "INVALID_URL") else "RECONNECTING"
            with self.frame_condition:
                self.frame_condition.notify_all()

            logger.warning("Camera stream error [%s]: %s (retry #%d in %.1fs)", code, msg, attempt, delay)
            if code == "WRONG_CREDENTIALS":
                break

            self._stop_event.wait(delay)

    def _run_opencv_capture(self, url: str, proto: str) -> bool:
        had_frames, _ = self._run_opencv_capture_with_error(url, proto)
        return had_frames

    def _run_opencv_capture_with_error(self, url: str, proto: str) -> tuple[bool, str]:
        if proto == "webcam":
            cam_idx = int(url.replace("webcam://", "")) if url.startswith("webcam://") else 0
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        else:
            backend = cv2.CAP_ANY if proto == "test_video" else cv2.CAP_FFMPEG
            cap = cv2.VideoCapture(url, backend)
        had_frames = False
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if proto not in ("test_video", "webcam"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)

            if not cap.isOpened():
                return False, "Failed to open video stream"

            video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_interval = (1.0 / max(5.0, min(60.0, video_fps))) if proto == "test_video" else 0.0
            last_pace = time.perf_counter()

            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    if proto == "test_video" and had_frames:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    return had_frames, "Failed to read frame from stream"

                had_frames = True
                self._publish_frame(frame)

                if frame_interval > 0:
                    elapsed = time.perf_counter() - last_pace
                    sleep_for = frame_interval - elapsed
                    if sleep_for > 0:
                        self._stop_event.wait(sleep_for)
                    last_pace = time.perf_counter()

            return had_frames, ""
        finally:
            cap.release()

    def get_latest_frame(self, copy: bool = True) -> tuple[Optional[np.ndarray], int, float]:
        """Return (frame_or_copy, frame_id, timestamp) or (None, id, 0)."""
        with self._lock:
            if self._latest_frame is None or self._status != "CONNECTED":
                return None, self._frame_id, self._frame_ts
            frame = self._latest_frame.copy() if copy else self._latest_frame
            return frame, self._frame_id, self._frame_ts

    def get_capture_fps(self) -> float:
        with self._lock:
            if len(self._fps_timestamps) < 2 or self._status != "CONNECTED":
                return 0.0
            span = self._fps_timestamps[-1] - self._fps_timestamps[0]
            if span <= 0:
                return 0.0
            return round((len(self._fps_timestamps) - 1) / span, 1)

    def get_status(self) -> CameraStatusSnapshot:
        with self._lock:
            res = f"{self._width}x{self._height}" if self._width and self._height else "0x0"
            return CameraStatusSnapshot(
                status=self._status,
                camera_name=self._camera_name or "Unassigned",
                protocol=self._protocol,
                camera_ip=self._camera_ip or "-",
                masked_url=self._masked_url,
                resolution=res,
                width=self._width,
                height=self._height,
                capture_fps=self.get_capture_fps(),
                error_code=self._error_code,
                error_message=self._error_message,
                reconnect_attempt=self._reconnect_attempt,
                is_test_input=self._is_test_input,
                connected_at=self._connected_at,
            )

    def get_status_dict(self) -> dict[str, Any]:
        s = self.get_status()
        return {
            "status": s.status,
            "camera_name": s.camera_name,
            "protocol": s.protocol,
            "camera_ip": s.camera_ip,
            "masked_url": s.masked_url,
            "resolution": s.resolution,
            "width": s.width,
            "height": s.height,
            "capture_fps": s.capture_fps,
            "error_code": s.error_code,
            "error_message": s.error_message,
            "reconnect_attempt": s.reconnect_attempt,
            "is_test_input": s.is_test_input,
            "connected_at": s.connected_at,
        }


camera_manager = CameraManager()
