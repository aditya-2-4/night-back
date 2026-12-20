"""Security utilities: JWT auth, scrypt password hashing, Fernet credential encryption,
rate limiting, URL masking, and SSRF protection for NightWatch AI."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse, urlunparse

import jwt
from cryptography.fernet import Fernet, InvalidToken
from fastapi import Depends, HTTPException, Request, WebSocket, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
KEYS_FILE = BASE_DIR / ".nightwatch_keys.json"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"
SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
RECORDINGS_DIR = BASE_DIR / "recordings"
RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

_bearer_scheme = HTTPBearer(auto_error=False)
_SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9_\-\.]+\.(jpg|jpeg|png|webp|mp4|avi)$")

# Cloud metadata & unsafe link-local addresses that must never be probed
_BLOCKED_METADATA_IPS = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("169.254.170.2"),
    ipaddress.ip_address("100.100.100.200"),
    ipaddress.ip_address("fd00:ec2::254"),
}


class CredentialLogFilter(logging.Filter):
    """Sanitize any accidentally interpolated credentials in log messages."""

    _URL_CRED_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^:@/\s]+):([^@/\s]*)@")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._URL_CRED_RE.sub(r"\1***:***@", record.msg)
        if record.args:
            sanitized = []
            for arg in record.args if isinstance(record.args, tuple) else (record.args,):
                if isinstance(arg, str):
                    sanitized.append(self._URL_CRED_RE.sub(r"\1***:***@", arg))
                else:
                    sanitized.append(arg)
            record.args = tuple(sanitized)
        return True


def setup_logging() -> logging.Logger:
    """Configure structured logging with credential masking."""
    root_logger = logging.getLogger("nightwatch")
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(CredentialLogFilter())
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)
        root_logger.propagate = False
    return root_logger


logger = setup_logging()


def _load_or_create_keys() -> tuple[str, bytes]:
    """Load JWT secret and Fernet key from env or local key file."""
    env_jwt = os.getenv("NIGHTWATCH_JWT_SECRET", "").strip()
    env_fernet = os.getenv("NIGHTWATCH_CREDENTIAL_KEY", "").strip()

    stored: dict[str, str] = {}
    if KEYS_FILE.exists():
        try:
            stored = json.loads(KEYS_FILE.read_text(encoding="utf-8"))
        except Exception:
            stored = {}

    jwt_secret = env_jwt or stored.get("jwt_secret") or secrets.token_urlsafe(48)
    fernet_key_str = env_fernet or stored.get("fernet_key") or Fernet.generate_key().decode("ascii")

    if not KEYS_FILE.exists() or stored.get("jwt_secret") != jwt_secret or stored.get("fernet_key") != fernet_key_str:
        try:
            KEYS_FILE.write_text(
                json.dumps({"jwt_secret": jwt_secret, "fernet_key": fernet_key_str}, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Could not persist key file: %s", exc)

    return jwt_secret, fernet_key_str.encode("ascii")


_JWT_SECRET, _FERNET_KEY = _load_or_create_keys()
_FERNET = Fernet(_FERNET_KEY)
_JWT_ALGORITHM = "HS256"
_JWT_EXPIRY_HOURS = int(os.getenv("NIGHTWATCH_JWT_EXPIRY_HOURS", "12") or "12")


def encrypt_secret(value: str) -> str:
    """Encrypt sensitive credentials at rest using Fernet."""
    if not value:
        return ""
    return _FERNET.encrypt(value.encode("utf-8")).decode("ascii")


def decrypt_secret(token: str) -> str:
    """Decrypt a stored Fernet secret."""
    if not token:
        return ""
    try:
        return _FERNET.decrypt(token.encode("ascii")).decode("utf-8")
    except InvalidToken:
        return ""


def hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    """Hash a password with scrypt using a cryptographic salt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded_hash: str) -> bool:
    """Constant-time password verification against scrypt$salt$digest."""
    try:
        algo, salt_hex, digest_hex = encoded_hash.split("$", 2)
        if algo != "scrypt":
            return False
        candidate = hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(candidate, encoded_hash)
    except Exception:
        return False


def get_configured_admin_credentials() -> tuple[str, str]:
    """Return configured admin username and scrypt password hash."""
    username = os.getenv("NIGHTWATCH_ADMIN_USER", "admin").strip() or "admin"
    prehashed = os.getenv("NIGHTWATCH_ADMIN_PASSWORD_HASH", "").strip()
    if prehashed.startswith("scrypt$"):
        return username, prehashed
    raw_password = os.getenv("NIGHTWATCH_ADMIN_PASSWORD", "nightwatch-admin")
    return username, hash_password(raw_password)


class LoginRateLimiter:
    """In-memory sliding-window rate limiter for login attempts."""

    def __init__(self, max_attempts: int = 10, window_seconds: int = 60) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._attempts: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, client_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            q = self._attempts[client_ip]
            while q and (now - q[0]) > self.window_seconds:
                q.popleft()
            if len(q) >= self.max_attempts:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                return False, retry_after
            q.append(now)
            return True, 0

    def reset(self, client_ip: str) -> None:
        with self._lock:
            self._attempts.pop(client_ip, None)


login_rate_limiter = LoginRateLimiter(max_attempts=10, window_seconds=60)


def create_access_token(username: str, scope: str = "dashboard", expires_hours: Optional[int] = None) -> str:
    """Create a signed JWT token."""
    hours = expires_hours if expires_hours is not None else _JWT_EXPIRY_HOURS
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "scope": scope,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=hours)).timestamp()),
    }
    return jwt.encode(payload, _JWT_SECRET, algorithm=_JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Decode and validate a JWT token."""
    try:
        return jwt.decode(token, _JWT_SECRET, algorithms=[_JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired") from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid authentication token") from exc


def _extract_token_from_request(request: Request, credentials: Optional[HTTPAuthorizationCredentials]) -> Optional[str]:
    if credentials and credentials.credentials:
        return credentials.credentials
    cookie_token = request.cookies.get("nw_token")
    if cookie_token:
        return cookie_token
    query_token = request.query_params.get("token")
    if query_token:
        return query_token
    return None


async def require_auth(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> str:
    """FastAPI dependency enforcing valid authentication."""
    token = _extract_token_from_request(request, credentials)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    payload = decode_access_token(token)
    sub = payload.get("sub")
    if not sub:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token subject")
    return str(sub)


async def require_ws_auth(websocket: WebSocket) -> str:
    """Authenticate WebSocket connections via query token or HttpOnly cookie."""
    token = websocket.query_params.get("token") or websocket.cookies.get("nw_token")
    if not token:
        await websocket.close(code=4401, reason="Authentication required")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    try:
        payload = decode_access_token(token)
        return str(payload["sub"])
    except Exception as exc:
        await websocket.close(code=4401, reason="Invalid or expired token")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc


def mask_stream_url(url: str) -> str:
    """Mask embedded username/password in any RTSP/HTTP URL."""
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        if not parsed.scheme:
            return url
        if parsed.username is not None or parsed.password is not None:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = f"***:***@{host}"
            if parsed.port:
                netloc += f":{parsed.port}"
            return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
        return url
    except Exception:
        return re.sub(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^:@/\s]+):([^@/\s]*)@", r"\1***:***@", url)


def validate_camera_url(url: str) -> tuple[bool, str]:
    """Validate camera URL syntax and apply SSRF host checks."""
    if not url or not url.strip():
        return False, "Stream URL cannot be empty"

    raw = url.strip()
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()

    if scheme not in {"rtsp", "rtsps", "http", "https"}:
        return False, f"Unsupported URL scheme '{scheme or 'none'}'. Allowed: rtsp, rtsps, http, https."

    hostname = parsed.hostname
    if not hostname:
        return False, "Stream URL must contain a valid hostname or IP address."

    if parsed.port is not None and not (1 <= parsed.port <= 65535):
        return False, "Port must be between 1 and 65535."

    allow_private = os.getenv("NIGHTWATCH_ALLOW_PRIVATE_CAMERAS", "true").lower() == "true"
    allowed_cidrs_raw = os.getenv("NIGHTWATCH_ALLOWED_CAMERA_CIDRS", "").strip()
    allowed_networks = []
    if allowed_cidrs_raw:
        for item in allowed_cidrs_raw.split(","):
            item = item.strip()
            if item:
                try:
                    allowed_networks.append(ipaddress.ip_network(item, strict=False))
                except ValueError:
                    logger.warning("Ignoring invalid NIGHTWATCH_ALLOWED_CAMERA_CIDRS entry: %s", item)

    # Resolve host or parse literal IP to prevent SSRF against metadata endpoints
    resolved_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    try:
        resolved_ips.append(ipaddress.ip_address(hostname))
    except ValueError:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (554 if scheme.startswith("rtsp") else 80))
            for info in infos:
                ip_str = info[4][0].split("%")[0]
                resolved_ips.append(ipaddress.ip_address(ip_str))
        except socket.gaierror:
            # Allow unresolved hostnames to fail cleanly in camera_manager as UNREACHABLE
            return True, ""

    for ip_obj in resolved_ips:
        if ip_obj in _BLOCKED_METADATA_IPS or ip_obj.is_link_local:
            return False, f"Blocked unsafe link-local or metadata address ({ip_obj})."
        if allowed_networks:
            if not any(ip_obj in net for net in allowed_networks):
                return False, f"Host IP {ip_obj} is outside NIGHTWATCH_ALLOWED_CAMERA_CIDRS."
        elif not allow_private and (ip_obj.is_private or ip_obj.is_loopback):
            return False, f"Private/loopback camera IP ({ip_obj}) is disabled by server policy."

    return True, ""


def resolve_safe_snapshot_path(filename: str) -> Path:
    """Safely resolve a snapshot or event clip filename inside SNAPSHOTS_DIR."""
    clean_name = os.path.basename(filename.strip())
    if not clean_name or not _SAFE_FILENAME_RE.match(clean_name):
        raise HTTPException(status_code=400, detail="Invalid snapshot filename")
    candidate = (SNAPSHOTS_DIR / clean_name).resolve()
    root = SNAPSHOTS_DIR.resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Invalid snapshot path")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return candidate


def resolve_safe_recording_path(filename: str) -> Path:
    """Safely resolve a NVR recording filename inside RECORDINGS_DIR."""
    clean_name = os.path.basename(filename.strip())
    if not clean_name or not _SAFE_FILENAME_RE.match(clean_name):
        raise HTTPException(status_code=400, detail="Invalid recording filename")
    candidate = (RECORDINGS_DIR / clean_name).resolve()
    root = RECORDINGS_DIR.resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Invalid recording path")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Recording not found")
    return candidate
