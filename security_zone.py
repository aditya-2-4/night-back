"""Normalized security polygon zones, virtual tripwires, and calibrated distance estimation."""

from __future__ import annotations

import json
import math
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import cv2
import numpy as np

from database import db


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _point_in_polygon(pt: tuple[float, float], poly: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test in normalized [0..1] coordinates."""
    if len(poly) < 3:
        return False
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def _segments_intersect_direction(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> Optional[str]:
    """Check if movement segment a1->a2 crosses tripwire b1->b2. Returns 'in' or 'out' or None."""
    def ccw(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])

    d1 = ccw(b1, b2, a1)
    d2 = ccw(b1, b2, a2)
    d3 = ccw(a1, a2, b1)
    d4 = ccw(a1, a2, b2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        # Sign of d1->d2 determines crossing side relative to oriented line b1->b2
        return "in" if d1 < 0 and d2 > 0 else "out"
    return None


def estimate_calibrated_distance(
    bbox_px: tuple[int, int, int, int],
    ground_norm: tuple[float, float],
    frame_shape: tuple[int, int],
    cal_cfg: dict[str, Any],
) -> Optional[float]:
    """Estimate approximate distance in meters ONLY when user calibration is configured."""
    if not cal_cfg.get("calibrated", False):
        return None

    mode = cal_cfg.get("mode", "reference_height")
    frame_h, frame_w = frame_shape
    x1, y1, x2, y2 = bbox_px
    box_h_px = max(1.0, float(y2 - y1))

    if mode == "reference_height":
        ref_dist = float(cal_cfg.get("ref_distance_m", 10.0))
        ref_px = float(cal_cfg.get("ref_pixel_height", 180.0))
        if ref_dist <= 0 or ref_px <= 0:
            return None
        dist = (ref_dist * ref_px) / box_h_px
        return round(max(0.4, min(200.0, dist)), 1)

    if mode == "camera_geometry":
        cam_h = float(cal_cfg.get("camera_height_m", 3.0))
        tilt_deg = float(cal_cfg.get("camera_tilt_deg", 18.0))
        vfov_deg = float(cal_cfg.get("vertical_fov_deg", 55.0))
        if cam_h <= 0 or vfov_deg <= 1:
            return None
        gy = ground_norm[1]
        # Angle below horizon for the ground contact point
        offset_deg = (gy - 0.5) * vfov_deg
        depress_rad = math.radians(max(1.0, tilt_deg + offset_deg))
        ground_dist = cam_h / math.tan(depress_rad)
        slant = math.hypot(ground_dist, cam_h)
        return round(max(0.4, min(200.0, slant)), 1)

    if mode == "homography":
        img_pts = cal_cfg.get("homography_image_points", [])
        world_pts = cal_cfg.get("homography_world_points", [])
        if len(img_pts) >= 4 and len(world_pts) >= 4:
            try:
                src = np.array([[p[0] * frame_w, p[1] * frame_h] for p in img_pts[:4]], dtype=np.float32)
                dst = np.array(world_pts[:4], dtype=np.float32)
                H, _ = cv2.findHomography(src, dst)
                if H is not None:
                    gp = np.array([[[ground_norm[0] * frame_w, ground_norm[1] * frame_h]]], dtype=np.float32)
                    mapped = cv2.perspectiveTransform(gp, H)[0][0]
                    dist = math.hypot(float(mapped[0]), float(mapped[1]))
                    return round(max(0.2, min(250.0, dist)), 1)
            except Exception:
                return None

    return None


class SecurityZoneManager:
    """Thread-safe CRUD and geometric evaluation for restricted zones & tripwires."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._zones: list[dict[str, Any]] = []
        self._reload_from_db()

    def _reload_from_db(self) -> None:
        rows = db.fetch_all("SELECT * FROM zones ORDER BY created_at ASC")
        parsed: list[dict[str, Any]] = []
        for r in rows:
            try:
                pts = json.loads(r["points_json"])
            except Exception:
                pts = []
            parsed.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "zone_type": r["zone_type"],
                    "points": pts,
                    "direction": r["direction"] or "both",
                    "enabled": bool(r["enabled"]),
                    "color": r["color"] or "#facc15",
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
            )
        with self._lock:
            self._zones = parsed

    def list_zones(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(z, points=[list(p) for p in z["points"]]) for z in self._zones]

    def create_zone(
        self,
        name: str,
        zone_type: str,
        points: list[list[float]],
        direction: str = "both",
        enabled: bool = True,
        color: str = "#facc15",
    ) -> dict[str, Any]:
        ztype = zone_type if zone_type in ("polygon", "tripwire") else "polygon"
        if ztype == "polygon" and len(points) < 3:
            raise ValueError("Polygon zone requires at least 3 points.")
        if ztype == "tripwire" and len(points) != 2:
            raise ValueError("Virtual tripwire requires exactly 2 points.")

        norm_pts = [[max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))] for p in points]
        now = _utc_iso()
        zone_id = f"zone_{uuid.uuid4().hex[:10]}"
        clean_name = name.strip() or ("Tripwire" if ztype == "tripwire" else "Restricted Zone")
        clean_dir = direction if direction in ("both", "in", "out") else "both"

        db.execute(
            """
            INSERT INTO zones (id, name, zone_type, points_json, direction, enabled, color, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (zone_id, clean_name, ztype, json.dumps(norm_pts), clean_dir, 1 if enabled else 0, color, now, now),
        )
        self._reload_from_db()
        return next(z for z in self.list_zones() if z["id"] == zone_id)

    def update_zone(self, zone_id: str, patch: dict[str, Any]) -> Optional[dict[str, Any]]:
        row = db.fetch_one("SELECT * FROM zones WHERE id = ?", (zone_id,))
        if not row:
            return None

        name = str(patch.get("name", row["name"])).strip() or row["name"]
        direction = patch.get("direction", row["direction"])
        if direction not in ("both", "in", "out"):
            direction = row["direction"]
        enabled = bool(patch["enabled"]) if "enabled" in patch else bool(row["enabled"])
        color = str(patch.get("color", row["color"]))

        points_json = row["points_json"]
        if "points" in patch and isinstance(patch["points"], list):
            pts = [[max(0.0, min(1.0, float(p[0]))), max(0.0, min(1.0, float(p[1])))] for p in patch["points"]]
            if row["zone_type"] == "polygon" and len(pts) < 3:
                raise ValueError("Polygon zone requires at least 3 points.")
            if row["zone_type"] == "tripwire" and len(pts) != 2:
                raise ValueError("Virtual tripwire requires exactly 2 points.")
            points_json = json.dumps(pts)

        db.execute(
            """
            UPDATE zones
            SET name = ?, points_json = ?, direction = ?, enabled = ?, color = ?, updated_at = ?
            WHERE id = ?
            """,
            (name, points_json, direction, 1 if enabled else 0, color, _utc_iso(), zone_id),
        )
        self._reload_from_db()
        return next((z for z in self.list_zones() if z["id"] == zone_id), None)

    def delete_zone(self, zone_id: str) -> bool:
        existing = db.fetch_one("SELECT id FROM zones WHERE id = ?", (zone_id,))
        if not existing:
            self._reload_from_db()
            return False
        db.execute("DELETE FROM zones WHERE id = ?", (zone_id,))
        self._reload_from_db()
        return True

    def evaluate_point(
        self,
        ground_norm: tuple[float, float],
        prev_ground_norm: Optional[tuple[float, float]] = None,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Return (inside_polygons, crossed_tripwires) for a ground point."""
        inside_polys: list[dict[str, str]] = []
        crossed_wires: list[dict[str, str]] = []

        with self._lock:
            zones = self._zones

        for z in zones:
            if not z["enabled"]:
                continue
            pts = z["points"]
            if z["zone_type"] == "polygon":
                if _point_in_polygon(ground_norm, pts):
                    inside_polys.append({"id": z["id"], "name": z["name"]})
            elif z["zone_type"] == "tripwire" and prev_ground_norm is not None and len(pts) == 2:
                p1 = (pts[0][0], pts[0][1])
                p2 = (pts[1][0], pts[1][1])
                cross_dir = _segments_intersect_direction(prev_ground_norm, ground_norm, p1, p2)
                if cross_dir is not None:
                    allowed_dir = z.get("direction", "both")
                    if allowed_dir == "both" or allowed_dir == cross_dir:
                        crossed_wires.append({"id": z["id"], "name": z["name"], "direction": cross_dir})

        return inside_polys, crossed_wires


security_zone_manager = SecurityZoneManager()
