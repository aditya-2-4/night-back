"""Real AI detection, ByteTrack tracking, and multi-angle Pose face-keypoint lock powered by YOLO11 + ONNX Runtime."""

from __future__ import annotations

import importlib.util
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

_HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None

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
    """Thread-safe Ultralytics YOLO11 + ByteTrack detector with ONNX CPU acceleration and pose face-lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Optional[YOLO] = None
        self._model_name: str = ""
        self._model_imgsz: int = 320
        self._runtime_label: str = "PyTorch"

        self._pose_model: Optional[YOLO] = None
        self._pose_imgsz: int = 192

        self._device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._use_half: bool = torch.cuda.is_available()
        self._status: str = "INITIALIZING"  # "INITIALIZING" | "ACTIVE" | "ERROR"
        self._error_message: str = ""
        self._last_inference_ms: float = 0.0

        if not torch.cuda.is_available():
            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(max(2, min(8, cpu_count)))

    def _load_or_export_onnx(self, pt_path: Path, imgsz: int, task: str) -> tuple[YOLO, str]:
        """Prefer ONNX Runtime on CPU for 3-5x faster inference; fall back to PyTorch .pt cleanly."""
        if torch.cuda.is_available() or not _HAS_ONNXRUNTIME:
            model = YOLO(str(pt_path), task=task)
            return model, ("CUDA" if torch.cuda.is_available() else "PyTorch")

        onnx_path = pt_path.with_name(f"{pt_path.stem}_{imgsz}.onnx")
        if not onnx_path.exists():
            try:
                logger.info("Exporting '%s' to ONNX (imgsz=%d) for fast CPU inference...", pt_path.name, imgsz)
                base_model = YOLO(str(pt_path), task=task)
                exported = base_model.export(format="onnx", imgsz=imgsz, simplify=False)
                exported_path = Path(exported)
                if exported_path.exists() and exported_path.resolve() != onnx_path.resolve():
                    exported_path.replace(onnx_path)
            except Exception as exc:
                logger.warning("ONNX export skipped for %s (%s); using PyTorch .pt", pt_path.name, exc)
                return YOLO(str(pt_path), task=task), "PyTorch"

        if onnx_path.exists():
            return YOLO(str(onnx_path), task=task), "ONNX"
        return YOLO(str(pt_path), task=task), "PyTorch"

    def _ensure_pose_model(self) -> Optional[YOLO]:
        """Lazily load lightweight YOLO11n-pose (imgsz=192 ONNX) for accurate multi-angle face locking."""
        if self._pose_model is not None:
            return self._pose_model
        pose_pt = MODELS_DIR / "yolo11n-pose.pt"
        try:
            pose_model, _ = self._load_or_export_onnx(pose_pt, self._pose_imgsz, task="pose")
            dummy = np.zeros((self._pose_imgsz, self._pose_imgsz, 3), dtype=np.uint8)
            pose_model.predict(dummy, imgsz=self._pose_imgsz, conf=0.35, device=self._device, verbose=False)
            self._pose_model = pose_model
            logger.info("Face-keypoint pose refiner ACTIVE (yolo11n-pose imgsz=%d)", self._pose_imgsz)
            return self._pose_model
        except Exception as exc:
            logger.warning("Could not initialize pose face-keypoint refiner: %s", exc)
            return None

    def load_model(self, model_name: str = "yolo11n.pt", imgsz: int = 320) -> bool:
        """Load YOLO model weights from models/ (using ONNX on CPU when available)."""
        clean_name = Path(model_name.strip() or "yolo11n.pt").name
        model_path = MODELS_DIR / clean_name
        use_imgsz = int(imgsz) if imgsz in (320, 416, 512, 640, 800, 960) else 320

        with self._lock:
            if (
                self._model is not None
                and self._model_name == clean_name
                and self._model_imgsz == use_imgsz
                and self._status == "ACTIVE"
            ):
                return True

            self._status = "INITIALIZING"
            self._error_message = ""
            try:
                logger.info("Loading AI model '%s' (imgsz=%d) on device '%s'...", clean_name, use_imgsz, self._device)
                model, runtime_label = self._load_or_export_onnx(model_path, use_imgsz, task="detect")
                dummy = np.zeros((use_imgsz, use_imgsz, 3), dtype=np.uint8)
                predict_kwargs: dict[str, Any] = {
                    "imgsz": use_imgsz,
                    "conf": 0.5,
                    "device": self._device,
                    "verbose": False,
                }
                if self._use_half:
                    predict_kwargs["half"] = True
                model.predict(dummy, **predict_kwargs)
                model.predictor = None

                self._model = model
                self._model_name = clean_name
                self._model_imgsz = use_imgsz
                self._runtime_label = runtime_label

                # Load pose face-keypoint refiner alongside detector
                self._ensure_pose_model()

                self._status = "ACTIVE"
                self._error_message = ""
                logger.info("AI model '%s' ACTIVE (%s on %s)", clean_name, runtime_label, self._device)
                return True
            except Exception as exc:
                self._model = None
                self._status = "ERROR"
                self._error_message = f"AI ENGINE ERROR: {exc}"
                logger.error("Failed to load AI model '%s': %s", clean_name, exc)
                return False

    def reset_tracker(self) -> None:
        """Reset ByteTrack internal state cleanly when switching cameras/streams."""
        with self._lock:
            if self._model is not None:
                # Setting predictor=None forces Ultralytics to recreate a fresh BYTETracker cleanly
                # (setting predictor.trackers=None causes 'NoneType' is not subscriptable).
                self._model.predictor = None

    def _detect_face_via_pose(
        self,
        frame: np.ndarray,
        bbox_px: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> Optional[tuple[float, float, float, float]]:
        """Run fast 192px pose inference on a person crop to lock onto real nose/eyes/ears at any angle."""
        pose_model = self._pose_model
        if pose_model is None:
            return None

        x1, y1, x2, y2 = bbox_px
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        if bw < 20 or bh < 24:
            return None

        pad_x = int(bw * 0.10)
        pad_y = int(bh * 0.10)
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(frame_w, x2 + pad_x)
        ry2 = min(frame_h, y2 + pad_y)
        crop = frame[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            return None

        try:
            res = pose_model.predict(
                crop,
                imgsz=self._pose_imgsz,
                conf=0.30,
                device=self._device,
                verbose=False,
            )
        except Exception:
            return None

        if not res or res[0].keypoints is None or res[0].keypoints.xy is None or len(res[0].keypoints.xy) == 0:
            return None

        kpts_xy = res[0].keypoints.xy[0].cpu().numpy()
        kpts_conf = res[0].keypoints.conf[0].cpu().numpy() if res[0].keypoints.conf is not None else np.ones(17)

        # Indices 0..4: nose, left_eye, right_eye, left_ear, right_ear; 5..6: shoulders
        face_pts = []
        weights = []
        for idx, weight in ((0, 1.5), (1, 1.3), (2, 1.3), (3, 0.8), (4, 0.8)):
            if kpts_conf[idx] >= 0.35 and (kpts_xy[idx][0] > 1.0 or kpts_xy[idx][1] > 1.0):
                face_pts.append((float(kpts_xy[idx][0]), float(kpts_xy[idx][1])))
                weights.append(weight)

        if len(face_pts) == 0:
            return None

        # Require at least 2 face keypoints OR 1 face keypoint + at least 1 shoulder for reliable scale
        shoulder_pts = [
            (float(kpts_xy[idx][0]), float(kpts_xy[idx][1]))
            for idx in (5, 6)
            if kpts_conf[idx] >= 0.35 and (kpts_xy[idx][0] > 1.0 or kpts_xy[idx][1] > 1.0)
        ]
        if len(face_pts) == 1 and not shoulder_pts:
            return None

        w_sum = sum(weights)
        cx_crop = sum(p[0] * wt for p, wt in zip(face_pts, weights)) / w_sum
        cy_crop = sum(p[1] * wt for p, wt in zip(face_pts, weights)) / w_sum

        # Estimate face half-size in pixels from keypoint spread or shoulder span
        spread = 0.0
        for i in range(len(face_pts)):
            for j in range(i + 1, len(face_pts)):
                d = float(np.hypot(face_pts[i][0] - face_pts[j][0], face_pts[i][1] - face_pts[j][1]))
                if d > spread:
                    spread = d

        if spread >= 6.0:
            radius = spread * 1.15
        elif len(shoulder_pts) == 2:
            sh_dist = float(np.hypot(shoulder_pts[0][0] - shoulder_pts[1][0], shoulder_pts[0][1] - shoulder_pts[1][1]))
            radius = sh_dist * 0.38
        elif shoulder_pts:
            neck_dist = float(np.hypot(cx_crop - shoulder_pts[0][0], cy_crop - shoulder_pts[0][1]))
            radius = neck_dist * 0.52
        else:
            radius = min(bw, bh) * 0.22

        radius = max(min(bw, bh) * 0.14, min(max(bw, bh) * 0.42, radius))

        fx_center = (rx1 + cx_crop) / frame_w
        fy_center = (ry1 + cy_crop) / frame_h
        rx_norm = radius / frame_w
        ry_norm = radius / frame_h

        return (
            round(max(0.0, fx_center - rx_norm), 5),
            round(max(0.0, fy_center - ry_norm), 5),
            round(min(1.0, fx_center + rx_norm), 5),
            round(min(1.0, fy_center + ry_norm), 5),
        )

    def detect_and_track(
        self,
        frame: np.ndarray,
        conf: float = 0.40,
        iou: float = 0.45,
        imgsz: int = 320,
        model_name: Optional[str] = None,
    ) -> list[RawDetection]:
        """Run real YOLO11 + ByteTrack inference + pose face-keypoint refinement on a BGR frame."""
        target_model = model_name or self._model_name or "yolo11n.pt"
        target_imgsz = int(imgsz) if imgsz in (320, 416, 512, 640, 800, 960) else 320
        if target_model != self._model_name or target_imgsz != self._model_imgsz:
            self.load_model(target_model, imgsz=target_imgsz)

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
                    "imgsz": self._model_imgsz,
                    "device": self._device,
                    "verbose": False,
                }
                if self._use_half:
                    track_kwargs["half"] = True
                results = self._model.track(frame, **track_kwargs)
                self._consecutive_errors = 0
            except Exception as exc:
                self._consecutive_errors = getattr(self, "_consecutive_errors", 0) + 1
                logger.exception("Inference error (#%d): %s", self._consecutive_errors, exc)
                # Recover predictor/tracker state cleanly on transient errors; mark ERROR only if persistent
                self._model.predictor = None
                if self._consecutive_errors >= 5:
                    self._status = "ERROR"
                    self._error_message = f"AI ENGINE ERROR during inference: {exc}"
                return []

            detections: list[RawDetection] = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                conf_arr = boxes.conf.cpu().numpy()
                ids_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                # Find primary person (highest confidence) to focus pose face-keypoint lock cleanly
                best_person_idx: Optional[int] = None
                best_person_score = -1.0
                for idx in range(len(xyxy_arr)):
                    if int(cls_arr[idx]) == 0 and float(conf_arr[idx]) > best_person_score:
                        best_person_score = float(conf_arr[idx])
                        best_person_idx = idx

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

                    track_id = int(ids_arr[idx]) if ids_arr is not None else (9000 + idx)

                    face_norm: Optional[tuple[float, float, float, float]] = None
                    if idx == best_person_idx:
                        face_norm = self._detect_face_via_pose(frame, (x1_i, y1_i, x2_i, y2_i), w, h)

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
                            ground_norm=(round(cx, 5), round(ny2, 5)),
                            face_bbox_norm=face_norm,
                        )
                    )

            self._last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return detections

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            return {
                "status": self._status,
                "model_name": f"{self._model_name or 'not_loaded'} ({self._runtime_label})",
                "device": self._device,
                "hardware": gpu_name,
                "fp16": self._use_half,
                "last_inference_ms": self._last_inference_ms,
                "error_message": self._error_message,
            }


ai_detector = AIDetector()
