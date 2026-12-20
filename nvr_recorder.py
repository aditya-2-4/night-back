"""Continuous rolling H.264 MP4 NVR recorder and MP4 clip encoder powered by PyAV."""

from __future__ import annotations

import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import av
import cv2
import numpy as np

from auth_security import RECORDINGS_DIR, logger
from night_vision import night_vision_processor
from settings_manager import settings_manager


def _even_dims(w: int, h: int) -> tuple[int, int]:
    return max(2, w & ~1), max(2, h & ~1)


def encode_mp4_from_jpeg_ring(
    ring_items: list[tuple[bytes, float]],
    out_path: Path,
    nv_cfg: dict[str, Any],
) -> bool:
    """Encode a list of (jpeg_bytes, monotonic_ts) into a browser-ready H.264 MP4 (+faststart)."""
    if len(ring_items) < 4:
        return False

    first_arr = np.frombuffer(ring_items[0][0], dtype=np.uint8)
    first_bgr = cv2.imdecode(first_arr, cv2.IMREAD_COLOR)
    if first_bgr is None:
        return False

    fh, fw = first_bgr.shape[:2]
    ew, eh = _even_dims(fw, fh)
    nv_enabled = bool(nv_cfg.get("enabled", True))

    # Compute average real-world FPS from captured timestamps for accurate 1x playback
    span = max(0.2, ring_items[-1][1] - ring_items[0][1])
    avg_fps = max(4.0, min(30.0, (len(ring_items) - 1) / span))
    time_base_fps = int(round(avg_fps * 1000))

    container = None
    try:
        container = av.open(str(out_path), mode="w", format="mp4", options={"movflags": "faststart"})
        stream = container.add_stream("libx264", rate=int(round(avg_fps)))
        stream.width = ew
        stream.height = eh
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "27", "tune": "zerolatency"}

        t0 = ring_items[0][1]
        last_pts = -1
        for jpg_bytes, ts in ring_items:
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            if bgr.shape[1] != ew or bgr.shape[0] != eh:
                bgr = cv2.resize(bgr, (ew, eh), interpolation=cv2.INTER_LINEAR)
            if nv_enabled:
                bgr = night_vision_processor.process(bgr, nv_cfg)

            vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
            pts = int(round((ts - t0) * avg_fps))
            if pts <= last_pts:
                pts = last_pts + 1
            last_pts = pts
            vf.pts = pts
            for pkt in stream.encode(vf):
                container.mux(pkt)

        for pkt in stream.encode():
            container.mux(pkt)
        return True
    except Exception as exc:
        logger.error("Failed to encode H.264 MP4 clip (%s): %s", out_path.name, exc)
        return False
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


class NVRRecorder:
    """Segmented disk-backed continuous H.264 MP4 recorder with 1-2+ hour rolling retention."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._queue: queue.Queue[tuple[np.ndarray, float, str]] = queue.Queue(maxsize=36)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_sample_mono: float = 0.0

        self._container: Optional[av.container.OutputContainer] = None
        self._stream: Optional[Any] = None
        self._seg_start_mono: float = 0.0
        self._seg_dims: tuple[int, int] = (0, 0)
        self._seg_pts: int = 0
        self._seg_path: Optional[Path] = None
        self._last_prune_mono: float = 0.0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._writer_loop, name="NightWatch-NVR", daemon=True)
        self._thread.start()
        logger.info("Continuous NVR segment recorder started")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._thread = None
        self._close_segment()
        logger.info("Continuous NVR segment recorder stopped")

    def notify_disconnected(self) -> None:
        """Close active segment cleanly when camera disconnects."""
        with self._lock:
            self._close_segment()

    def push_frame(self, frame: np.ndarray, monotonic_now: float, camera_name: str = "Camera") -> None:
        nvr_cfg = settings_manager.get_public().get("nvr", {})
        if not nvr_cfg.get("enabled", True):
            return
        if (monotonic_now - self._last_sample_mono) < 0.095:  # ~10 FPS
            return
        self._last_sample_mono = monotonic_now

        h, w = frame.shape[:2]
        if w > 640:
            small = cv2.resize(frame, (640, max(2, int(h * 640.0 / w))), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame.copy()

        try:
            self._queue.put_nowait((small, monotonic_now, camera_name))
        except queue.Full:
            pass

    def _open_segment(self, w: int, h: int, camera_name: str, now_mono: float) -> None:
        self._close_segment()
        ew, eh = _even_dims(w, h)
        safe_cam = "".join(c if c.isalnum() else "_" for c in (camera_name or "cam"))[:24].strip("_") or "cam"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = RECORDINGS_DIR / f"nvr_{safe_cam}_{stamp}.mp4"
        try:
            container = av.open(str(path), mode="w", format="mp4", options={"movflags": "faststart"})
            stream = container.add_stream("libx264", rate=10)
            stream.width = ew
            stream.height = eh
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "ultrafast", "crf": "28", "tune": "zerolatency", "threads": "1"}
            self._container = container
            self._stream = stream
            self._seg_start_mono = now_mono
            self._seg_dims = (ew, eh)
            self._seg_pts = -1
            self._seg_path = path
        except Exception as exc:
            logger.error("Could not open NVR segment %s: %s", path.name, exc)
            self._container = None
            self._stream = None
            self._seg_path = None

    def _close_segment(self) -> None:
        if self._container is not None:
            try:
                if self._stream is not None:
                    for pkt in self._stream.encode():
                        self._container.mux(pkt)
                self._container.close()
            except Exception:
                pass
        self._container = None
        self._stream = None
        self._seg_path = None
        self._seg_dims = (0, 0)
        self._seg_pts = -1

    def _prune_old_segments(self, retention_minutes: int) -> None:
        cutoff = time.time() - max(5, retention_minutes) * 60.0
        for p in RECORDINGS_DIR.glob("nvr_*.mp4"):
            if self._seg_path and p.resolve() == self._seg_path.resolve():
                continue
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
            except Exception:
                pass

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame, ts_mono, cam_name = self._queue.get(timeout=0.35)
            except queue.Empty:
                continue

            pub = settings_manager.get_public()
            nvr_cfg = pub.get("nvr", {})
            if not nvr_cfg.get("enabled", True):
                with self._lock:
                    self._close_segment()
                continue

            nv_cfg = pub.get("night_vision", {})
            seg_seconds = max(60, int(nvr_cfg.get("segment_minutes", 5)) * 60)
            retention_mins = max(15, int(nvr_cfg.get("retention_minutes", 120)))

            fh, fw = frame.shape[:2]
            ew, eh = _even_dims(fw, fh)

            with self._lock:
                need_rotate = (
                    self._container is None
                    or self._seg_dims != (ew, eh)
                    or (ts_mono - self._seg_start_mono) >= seg_seconds
                )
                if need_rotate:
                    self._open_segment(ew, eh, cam_name, ts_mono)

                if self._container is not None and self._stream is not None:
                    proc = frame
                    if proc.shape[1] != ew or proc.shape[0] != eh:
                        proc = cv2.resize(proc, (ew, eh), interpolation=cv2.INTER_LINEAR)
                    if nv_cfg.get("enabled", True):
                        proc = night_vision_processor.process(proc, nv_cfg)
                    try:
                        vf = av.VideoFrame.from_ndarray(proc, format="bgr24")
                        pts = int(round((ts_mono - self._seg_start_mono) * 10.0))
                        if pts <= self._seg_pts:
                            pts = self._seg_pts + 1
                        self._seg_pts = pts
                        vf.pts = pts
                        for pkt in self._stream.encode(vf):
                            self._container.mux(pkt)
                    except Exception as exc:
                        logger.error("NVR encode frame error: %s", exc)
                        self._close_segment()

            if (ts_mono - self._last_prune_mono) >= 30.0:
                self._last_prune_mono = ts_mono
                self._prune_old_segments(retention_mins)

    def list_recordings(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        active_resolved = self._seg_path.resolve() if self._seg_path else None
        for p in sorted(RECORDINGS_DIR.glob("nvr_*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                st = p.stat()
                is_active = active_resolved is not None and p.resolve() == active_resolved
                if st.st_size < 1024 and not is_active:
                    continue
                items.append(
                    {
                        "filename": p.name,
                        "size_mb": round(st.st_size / (1024 * 1024), 2),
                        "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                        "is_recording": is_active,
                    }
                )
            except Exception:
                pass
        return items

    def delete_recording(self, filename: str) -> bool:
        target = (RECORDINGS_DIR / Path(filename).name).resolve()
        if not target.is_relative_to(RECORDINGS_DIR.resolve()) or not target.exists():
            return False
        if self._seg_path and target == self._seg_path.resolve():
            with self._lock:
                self._close_segment()
        target.unlink()
        return True


nvr_recorder = NVRRecorder()
