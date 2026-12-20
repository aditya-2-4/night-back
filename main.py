"""FastAPI entry point for NightWatch AI – Real-Time Night Vision Intruder Detection System."""

from __future__ import annotations

import asyncio
import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from ai_detector import ai_detector
from auth_security import (
    PROJECT_ROOT,
    create_access_token,
    get_configured_admin_credentials,
    logger,
    login_rate_limiter,
    require_auth,
    require_ws_auth,
    resolve_safe_recording_path,
    resolve_safe_snapshot_path,
    verify_password,
)
from camera_manager import camera_manager
from database import db
from event_manager import event_manager
from notification_manager import notification_manager
from nvr_recorder import nvr_recorder
from object_tracker import object_tracker
from security_zone import security_zone_manager
from settings_manager import settings_manager
from video_processor import video_processor


@asynccontextmanager
async def lifespan(_: FastAPI):
    loop = asyncio.get_running_loop()
    ai_cfg = settings_manager.get_public()["ai"]
    video_processor.start(loop)
    # Load YOLO model in background so HTTP server & /api/health respond immediately on cloud cold starts
    loader_task = asyncio.create_task(
        asyncio.to_thread(ai_detector.load_model, ai_cfg["model_name"], int(ai_cfg.get("imgsz", 320)))
    )
    logger.info("NightWatch AI backend online (AI model loading asynchronously)")
    try:
        yield
    finally:
        logger.info("NightWatch AI shutting down gracefully...")
        if not loader_task.done():
            loader_task.cancel()
        video_processor.stop()
        camera_manager.disconnect(clear_config=False)


app = FastAPI(
    title="NightWatch AI – Night Security System",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    o.strip()
    for o in os.getenv(
        "NIGHTWATCH_CORS_ORIGINS",
        "https://night-front.vercel.app,http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"https://night-front.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "ngrok-skip-browser-warning"],
)


@app.middleware("http")
async def _private_network_cors_header(request: Request, call_next):
    response = await call_next(request)
    if request.headers.get("access-control-request-private-network") == "true":
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)


class CameraRequest(BaseModel):
    camera_name: str = Field(default="Perimeter Cam 01", max_length=80)
    protocol: str = Field(default="rtsp")  # rtsp | http_mjpeg | esp32_cam | test_video
    full_url: str = Field(default="", max_length=1024)
    ip: str = Field(default="", max_length=255)
    port: Optional[int] = Field(default=None, ge=1, le=65535)
    stream_path: str = Field(default="", max_length=512)
    username: str = Field(default="", max_length=128)
    password: str = Field(default="", max_length=256)


class ZoneCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    zone_type: str = Field(default="polygon")  # polygon | tripwire
    points: list[list[float]]
    direction: str = Field(default="both")  # both | in | out
    enabled: bool = True
    color: str = Field(default="#facc15", max_length=24)


class ZoneUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, max_length=80)
    points: Optional[list[list[float]]] = None
    direction: Optional[str] = None
    enabled: Optional[bool] = None
    color: Optional[str] = Field(default=None, max_length=24)


class NotificationTestRequest(BaseModel):
    channel: str


# ---------------------------------------------------------------------------
# Health & Auth Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def root() -> dict[str, str]:
    return {"service": "NightWatch AI Backend", "status": "online", "health": "/api/health", "docs": "/docs"}


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "online",
        "ai_status": ai_detector.get_status()["status"],
        "camera_status": camera_manager.get_status().status,
        "database": db.backend_name,
        "database_error": db.last_error or None,
        "allow_test_video": os.getenv("NIGHTWATCH_ALLOW_TEST_VIDEO", "false").lower() == "true",
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = login_rate_limiter.check_and_record(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many login attempts. Try again in {retry_after}s.",
        )

    expected_user, expected_hash = get_configured_admin_credentials()
    user_ok = hmac.compare_digest(payload.username.strip(), expected_user)
    pass_ok = verify_password(payload.password, expected_hash)
    if not (user_ok and pass_ok):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")

    login_rate_limiter.reset(client_ip)
    token = create_access_token(expected_user)
    is_https = (request.headers.get("x-forwarded-proto", "").lower() == "https") or (request.url.scheme == "https")
    response.set_cookie(
        key="nw_token",
        value=token,
        httponly=True,
        samesite="none" if is_https else "lax",
        secure=is_https,
        max_age=12 * 3600,
        path="/",
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "username": expected_user,
    }


@app.post("/api/auth/logout")
def logout(response: Response) -> dict[str, bool]:
    response.delete_cookie("nw_token", path="/")
    return {"success": True}


@app.get("/api/auth/me")
def me(user: str = Depends(require_auth)) -> dict[str, str]:
    return {"username": user}


# ---------------------------------------------------------------------------
# Camera Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/camera/status")
def get_camera_status(_: str = Depends(require_auth)) -> dict[str, Any]:
    return {
        "camera": camera_manager.get_status_dict(),
        "saved_config": camera_manager.get_saved_camera_summary(),
        "allow_test_video": os.getenv("NIGHTWATCH_ALLOW_TEST_VIDEO", "false").lower() == "true",
    }


@app.post("/api/camera/test")
async def test_camera_connection(payload: CameraRequest, _: str = Depends(require_auth)) -> dict[str, Any]:
    return await asyncio.to_thread(
        camera_manager.test_connection,
        payload.protocol,
        payload.full_url,
        payload.ip,
        payload.port,
        payload.stream_path,
        payload.username,
        payload.password,
    )


@app.post("/api/camera/auto-detect")
async def auto_detect_camera(payload: CameraRequest, _: str = Depends(require_auth)) -> dict[str, Any]:
    return await asyncio.to_thread(
        camera_manager.auto_discover_stream,
        payload.ip,
        payload.port,
        payload.stream_path,
        payload.username,
        payload.password,
        payload.full_url,
    )


@app.post("/api/camera/connect")
async def connect_camera(payload: CameraRequest, _: str = Depends(require_auth)) -> dict[str, Any]:
    ai_detector.reset_tracker()
    object_tracker.reset()
    return await asyncio.to_thread(
        camera_manager.connect,
        payload.camera_name,
        payload.protocol,
        payload.full_url,
        payload.ip,
        payload.port,
        payload.stream_path,
        payload.username,
        payload.password,
    )


@app.post("/api/camera/disconnect")
def disconnect_camera(_: str = Depends(require_auth)) -> dict[str, Any]:
    camera_manager.disconnect(clear_config=True)
    nvr_recorder.notify_disconnected()
    ai_detector.reset_tracker()
    object_tracker.reset()
    return {"success": True, "camera": camera_manager.get_status_dict()}


# ---------------------------------------------------------------------------
# Protected Live MJPEG Stream & WebSocket Detections
# ---------------------------------------------------------------------------
@app.get("/api/stream/mjpeg")
def live_mjpeg_stream(_: str = Depends(require_auth)) -> StreamingResponse:
    return StreamingResponse(
        video_processor.mjpeg_stream_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.websocket("/ws/detections")
async def ws_detections(websocket: WebSocket) -> None:
    try:
        await require_ws_auth(websocket)
    except HTTPException:
        return

    await websocket.accept()
    video_processor.register_ws(websocket)
    try:
        # Send immediate current snapshot on connect
        await websocket.send_json(video_processor.get_telemetry_snapshot())
        while True:
            # Keep socket alive and process client ping if sent
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        video_processor.unregister_ws(websocket)


# ---------------------------------------------------------------------------
# AI Engine & Settings Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/ai/status")
def get_ai_status(_: str = Depends(require_auth)) -> dict[str, Any]:
    return {
        "ai": ai_detector.get_status(),
        "inference_fps": video_processor.get_inference_fps(),
        "tracker": object_tracker.get_active_summary(),
    }


@app.post("/api/ai/reload")
async def reload_ai_model(_: str = Depends(require_auth)) -> dict[str, Any]:
    model_name = settings_manager.get_public()["ai"]["model_name"]
    ok = await asyncio.to_thread(ai_detector.load_model, model_name)
    return {"success": ok, "ai": ai_detector.get_status()}


@app.get("/api/settings")
def get_settings(_: str = Depends(require_auth)) -> dict[str, Any]:
    return settings_manager.get_public()


@app.put("/api/settings")
async def update_settings(patch: dict[str, Any], _: str = Depends(require_auth)) -> dict[str, Any]:
    prev_model = settings_manager.get_public()["ai"]["model_name"]
    updated = settings_manager.update(patch)
    new_model = updated["ai"]["model_name"]
    if new_model != prev_model:
        await asyncio.to_thread(ai_detector.load_model, new_model)
    return updated


@app.post("/api/notifications/test")
async def test_notification(payload: NotificationTestRequest, _: str = Depends(require_auth)) -> dict[str, Any]:
    return await asyncio.to_thread(notification_manager.test_channel, payload.channel)


# ---------------------------------------------------------------------------
# Security Zones & Tripwires CRUD
# ---------------------------------------------------------------------------
@app.get("/api/zones")
def list_zones(_: str = Depends(require_auth)) -> dict[str, Any]:
    return {"zones": security_zone_manager.list_zones()}


@app.post("/api/zones")
def create_zone(payload: ZoneCreateRequest, _: str = Depends(require_auth)) -> dict[str, Any]:
    try:
        zone = security_zone_manager.create_zone(
            name=payload.name,
            zone_type=payload.zone_type,
            points=payload.points,
            direction=payload.direction,
            enabled=payload.enabled,
            color=payload.color,
        )
        return {"zone": zone}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/zones/{zone_id}")
def update_zone(zone_id: str, payload: ZoneUpdateRequest, _: str = Depends(require_auth)) -> dict[str, Any]:
    try:
        patch = {k: v for k, v in payload.model_dump().items() if v is not None}
        zone = security_zone_manager.update_zone(zone_id, patch)
        if not zone:
            raise HTTPException(status_code=404, detail="Zone not found")
        return {"zone": zone}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/zones/{zone_id}")
def delete_zone(zone_id: str, _: str = Depends(require_auth)) -> dict[str, bool]:
    if not security_zone_manager.delete_zone(zone_id):
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"success": True}


# ---------------------------------------------------------------------------
# Security Events & Protected Snapshots
# ---------------------------------------------------------------------------
@app.get("/api/events")
def list_events(
    filter_type: str = Query(default="all"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _: str = Depends(require_auth),
) -> dict[str, Any]:
    return {
        "events": event_manager.list_events(filter_type=filter_type, limit=limit, offset=offset),
        "stats": event_manager.get_stats(),
    }


@app.get("/api/events/{event_id}")
def get_event(event_id: str, _: str = Depends(require_auth)) -> dict[str, Any]:
    evt = event_manager.get_event(event_id)
    if not evt:
        raise HTTPException(status_code=404, detail="Event not found")
    return {"event": evt}


@app.delete("/api/events/{event_id}")
def delete_event(event_id: str, _: str = Depends(require_auth)) -> dict[str, bool]:
    if not event_manager.delete_event(event_id):
        raise HTTPException(status_code=404, detail="Event not found")
    return {"success": True}


@app.delete("/api/events")
def clear_events(_: str = Depends(require_auth)) -> dict[str, Any]:
    deleted = event_manager.clear_events()
    return {"success": True, "deleted": deleted}


def _serve_range_media(file_path: Path, request: Request, media_type: str) -> Response:
    """Serve MP4 video files with HTTP 206 Partial Content support for instant browser seeking."""
    file_size = file_path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header or not range_header.startswith("bytes="):
        return FileResponse(
            str(file_path),
            media_type=media_type,
            headers={"Accept-Ranges": "bytes"},
        )

    spec = range_header.replace("bytes=", "", 1).split(",")[0].strip()
    start_str, _, end_str = spec.partition("-")
    try:
        start = int(start_str) if start_str else 0
        end = int(end_str) if end_str else file_size - 1
    except ValueError:
        start, end = 0, file_size - 1

    start = max(0, min(start, max(0, file_size - 1)))
    end = max(start, min(end, max(0, file_size - 1)))
    length = (end - start) + 1

    def _iter_range():
        with file_path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(
        _iter_range(),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
        },
    )


@app.get("/api/snapshots/{filename}")
def get_snapshot(filename: str, request: Request, _: str = Depends(require_auth)) -> Response:
    safe_path = resolve_safe_snapshot_path(filename)
    suffix = safe_path.suffix.lower()
    if suffix == ".mp4":
        return _serve_range_media(safe_path, request, "video/mp4")
    media_type = "image/webp" if suffix == ".webp" else "image/jpeg"
    return FileResponse(str(safe_path), media_type=media_type)


@app.get("/api/recordings")
def list_recordings(_: str = Depends(require_auth)) -> dict[str, Any]:
    return {
        "recordings": nvr_recorder.list_recordings(),
        "nvr": settings_manager.get_public().get("nvr", {}),
    }


@app.get("/api/recordings/{filename}")
def get_recording(filename: str, request: Request, _: str = Depends(require_auth)) -> Response:
    safe_path = resolve_safe_recording_path(filename)
    return _serve_range_media(safe_path, request, "video/mp4")


@app.delete("/api/recordings/{filename}")
def delete_recording(filename: str, _: str = Depends(require_auth)) -> dict[str, bool]:
    resolve_safe_recording_path(filename)
    if not nvr_recorder.delete_recording(filename):
        raise HTTPException(status_code=404, detail="Recording not found")
    return {"success": True}


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("NIGHTWATCH_HOST", "127.0.0.1")
    port = int(os.getenv("NIGHTWATCH_PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False, log_level="info")
