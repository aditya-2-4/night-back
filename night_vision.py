"""Real-time Night Vision display processor (display-only enhancement; never fabricates IR)."""

from __future__ import annotations

import threading
from typing import Any, Optional

import cv2
import numpy as np


class NightVisionProcessor:
    """Ultra-fast LUT-accelerated phosphor-green night-vision display filter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached_gamma: float = -1.0
        self._gamma_lut: np.ndarray = np.arange(256, dtype=np.uint8)
        self._cached_clahe_clip: float = -1.0
        self._clahe: cv2.CLAHE = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
        self._mask_shape: tuple[int, int, bool, bool] = (0, 0, False, False)
        self._cached_mask_u8: Optional[np.ndarray] = None

        # Precomputed uint8 phosphor color LUTs (zero per-frame float math)
        ramp = np.arange(256, dtype=np.float32)
        self._b_lut = np.clip(ramp * 0.30, 0, 255).astype(np.uint8)
        self._g_lut = np.clip(ramp * 1.04, 0, 255).astype(np.uint8)
        self._r_lut = np.clip(ramp * 0.22, 0, 255).astype(np.uint8)

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        if abs(gamma - self._cached_gamma) > 0.01:
            inv = 1.0 / max(0.1, gamma)
            lut = np.array([min(255, int(((i / 255.0) ** inv) * 255.0)) for i in range(256)], dtype=np.uint8)
            self._gamma_lut = lut
            self._cached_gamma = gamma
        return self._gamma_lut

    def _get_clahe(self, clip: float) -> cv2.CLAHE:
        if abs(clip - self._cached_clahe_clip) > 0.05:
            self._clahe = cv2.createCLAHE(clipLimit=max(0.5, clip), tileGridSize=(8, 8))
            self._cached_clahe_clip = clip
        return self._clahe

    def _get_overlay_mask_u8(self, h: int, w: int, scanlines: bool, vignette: bool) -> Optional[np.ndarray]:
        if not scanlines and not vignette:
            return None
        key = (h, w, scanlines, vignette)
        if key == self._mask_shape and self._cached_mask_u8 is not None:
            return self._cached_mask_u8

        mask = np.ones((h, w), dtype=np.float32)
        if vignette:
            y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            dist_sq = x * x + y * y
            mask *= np.clip(1.0 - 0.34 * dist_sq, 0.42, 1.0)
        if scanlines:
            mask[::3, :] *= 0.90

        # Scale to fixed-point [0..256] uint16 for fast integer shading
        self._mask_shape = key
        self._cached_mask_u8 = np.clip(mask * 256.0, 0, 256).astype(np.uint16)
        return self._cached_mask_u8

    def process(self, frame: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        """Apply fast night-vision enhancement to a BGR frame for display."""
        if not cfg.get("enabled", True):
            return frame

        with self._lock:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            denoise = int(cfg.get("denoise_strength", 1))
            if denoise == 1:
                gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
            elif denoise == 2:
                gray = cv2.medianBlur(gray, 3)
            elif denoise >= 3:
                gray = cv2.bilateralFilter(gray, 5, 35, 35)

            gamma = float(cfg.get("gamma", 1.35))
            if abs(gamma - 1.0) > 0.02:
                gray = cv2.LUT(gray, self._get_gamma_lut(gamma))

            clahe_clip = float(cfg.get("clahe_clip", 2.4))
            gray = self._get_clahe(clahe_clip).apply(gray)

            contrast = float(cfg.get("contrast", 1.12))
            brightness = float(cfg.get("brightness", 8))
            if abs(contrast - 1.0) > 0.01 or abs(brightness) > 0.5:
                gray = cv2.convertScaleAbs(gray, alpha=contrast, beta=brightness)

            mask = self._get_overlay_mask_u8(
                gray.shape[0],
                gray.shape[1],
                bool(cfg.get("scanlines", True)),
                bool(cfg.get("vignette", True)),
            )
            if mask is not None:
                gray = ((gray.astype(np.uint16) * mask) >> 8).astype(np.uint8)

            b = cv2.LUT(gray, self._b_lut)
            g = cv2.LUT(gray, self._g_lut)
            r = cv2.LUT(gray, self._r_lut)
            return cv2.merge((b, g, r))


night_vision_processor = NightVisionProcessor()
