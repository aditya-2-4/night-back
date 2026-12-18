"""Real AI detection & ByteTrack engine powered by Ultralytics YOLO and PyTorch."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from auth_security import PROJECT_ROOT, logger

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_FACE_CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
_FACE_CASCADE = cv2.CascadeClassifier(str(_FACE_CASCADE_PATH)) if _FACE_CASCADE_PATH.exists() else None

# COCO classes: person (0) + animals so animals are never misclassified as person
TARGET_COCO_CLASSES: dict[int, str] = {
    0: "person",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}
TARGET_CLASS_IDS = sorted(TARGET_COCO_CLASSES.keys())


@dataclass
class RawDetection:
    track_id: int
    class_id: int
    class_name: str
    is_person: bool
    confidence: float
    bbox_px: tuple[int, int, int, int]
    bbox_norm: tuple[float, float, float, float]
    center_norm: tuple[float, float]
    ground_norm: tuple[float, float]
    face_bbox_norm: Optional[tuple[float, float, float, float]] = None


class AIDetector:
    """Thread-safe Ultralytics YOLO + ByteTrack detector."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Optional[YOLO] = None
        self._model_name: str = ""
        self._device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._use_half: bool = torch.cuda.is_available()
        self._status: str = "INITIALIZING"  # "INITIALIZING" | "ACTIVE" | "ERROR"
        self._error_message: str = ""
        self._last_inference_ms: float = 0.0

        if not torch.cuda.is_available():
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(max(2, min(8, cpu_count)))

    def load_model(self, model_name: str = "yolo11n.pt") -> bool:
        """Load YOLO model weights from models/ (or download cleanly into models/)."""
        clean_name = Path(model_name.strip() or "yolo11n.pt").name
        model_path = MODELS_DIR / clean_name

        with self._lock:
            if self._model is not None and self._model_name == clean_name and self._status == "ACTIVE":
                return True

            self._status = "INITIALIZING"
            self._error_message = ""
            try:
                logger.info("Loading AI model '%s' on device '%s'...", clean_name, self._device)
                # Point Ultralytics weights download to models/ by passing models/<name>
                model = YOLO(str(model_path))
                # Warm up with a tiny dummy tensor so first live frame is fast
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                predict_kwargs: dict[str, Any] = {
                    "imgsz": 320,
                    "conf": 0.5,
                    "device": self._device,
                    "verbose": False,
                }
                if self._use_half:
                    predict_kwargs["half"] = True
                model.predict(dummy, **predict_kwargs)
                # Clear DetectionPredictor so first .track() call initializes ByteTrack cleanly
                model.predictor = None
                self._model = model
                self._model_name = clean_name
                self._status = "ACTIVE"
                self._error_message = ""
                logger.info("AI model '%s' ACTIVE on %s", clean_name, self._device)
                return True
            except Exception as exc:
                self._model = None
                self._status = "ERROR"
                self._error_message = f"AI ENGINE ERROR: {exc}"
                logger.error("Failed to load AI model '%s': %s", clean_name, exc)
                return False

    def reset_tracker(self) -> None:
        """Reset ByteTrack internal state when switching cameras/streams."""
        with self._lock:
            if self._model is not None and hasattr(self._model, "predictor") and self._model.predictor is not None:
                try:
                    self._model.predictor.trackers = None
                except Exception:
                    pass

    def detect_and_track(
        self,
        frame: np.ndarray,
        conf: float = 0.40,
        iou: float = 0.45,
        imgsz: int = 640,
        model_name: Optional[str] = None,
    ) -> list[RawDetection]:
        """Run real YOLO + ByteTrack inference on a BGR frame."""
        if model_name and model_name != self._model_name:
            self.load_model(model_name)

        with self._lock:
            if self._model is None or self._status != "ACTIVE":
                return []

            h, w = frame.shape[:2]
            if h == 0 or w == 0:
                return []

            t0 = time.perf_counter()
            try:
                track_kwargs: dict[str, Any] = {
                    "persist": True,
                    "tracker": "bytetrack.yaml",
                    "classes": TARGET_CLASS_IDS,
                    "conf": conf,
                    "iou": iou,
                    "imgsz": imgsz,
                    "device": self._device,
                    "verbose": False,
                }
                if self._use_half:
                    track_kwargs["half"] = True
                results = self._model.track(frame, **track_kwargs)
            except Exception as exc:
                self._status = "ERROR"
                self._error_message = f"AI ENGINE ERROR during inference: {exc}"
                logger.error("Inference error: %s", exc)
                return []
            finally:
                self._last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        detections: list[RawDetection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()
        ids_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        for idx in range(len(xyxy_arr)):
            cls_id = int(cls_arr[idx])
            if cls_id not in TARGET_COCO_CLASSES:
                continue
            cls_name = TARGET_COCO_CLASSES[cls_id]
            is_person = cls_id == 0
            score = float(conf_arr[idx])
            x1, y1, x2, y2 = xyxy_arr[idx]

            x1_i = max(0, min(w - 1, int(round(x1))))
            y1_i = max(0, min(h - 1, int(round(y1))))
            x2_i = max(x1_i + 1, min(w, int(round(x2))))
            y2_i = max(y1_i + 1, min(h, int(round(y2))))

            nx1 = max(0.0, min(1.0, float(x1) / w))
            ny1 = max(0.0, min(1.0, float(y1) / h))
            nx2 = max(0.0, min(1.0, float(x2) / w))
            ny2 = max(0.0, min(1.0, float(y2) / h))
            cx = (nx1 + nx2) * 0.5
            cy = (ny1 + ny2) * 0.5
            gx = cx
            gy = ny2  # Bottom-center ground point for zone/tripwire geometry

            track_id = int(ids_arr[idx]) if ids_arr is not None else (9000 + idx)

            # Lightweight real face-ROI check inside upper half of detected person bbox (<1.5ms)
            face_norm: Optional[tuple[float, float, float, float]] = None
            if is_person and _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
                bw = x2_i - x1_i
                bh = y2_i - y1_i
                if bw >= 36 and bh >= 60:
                    upper_y2 = min(h, y1_i + max(24, int(bh * 0.45)))
                    roi = frame[y1_i:upper_y2, x1_i:x2_i]
                    if roi.size > 0:
                        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        faces = _FACE_CASCADE.detectMultiScale(
                            gray_roi,
                            scaleFactor=1.15,
                            minNeighbors=4,
                            minSize=(18, 18),
                        )
                        if len(faces) > 0:
                            # Pick largest detected face inside upper body
                            fx, fy, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
                            face_norm = (
                                round(max(0.0, min(1.0, (x1_i + fx) / w)), 5),
                                round(max(0.0, min(1.0, (y1_i + fy) / h)), 5),
                                round(max(0.0, min(1.0, (x1_i + fx + fw) / w)), 5),
                                round(max(0.0, min(1.0, (y1_i + fy + fh) / h)), 5),
                            )

            detections.append(
                RawDetection(
                    track_id=track_id,
                    class_id=cls_id,
                    class_name=cls_name,
                    is_person=is_person,
                    confidence=round(score, 4),
                    bbox_px=(x1_i, y1_i, x2_i, y2_i),
                    bbox_norm=(round(nx1, 5), round(ny1, 5), round(nx2, 5), round(ny2, 5)),
                    center_norm=(round(cx, 5), round(cy, 5)),
                    ground_norm=(round(gx, 5), round(gy, 5)),
                    face_bbox_norm=face_norm,
                )
            )

        return detections

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            return {
                "status": self._status,
                "model_name": self._model_name or "not_loaded",
                "device": self._device,
                "hardware": gpu_name,
                "fp16": self._use_half,
                "last_inference_ms": self._last_inference_ms,
                "error_message": self._error_message,
            }


ai_detector = AIDetector()
