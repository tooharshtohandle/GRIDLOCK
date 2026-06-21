"""
camera_config.py — per-camera spatial calibration + geometry + signal state.

Spatial violations (illegal_parking, wrong_side_driving, red_light, stop_line)
need scene geometry that is fixed per camera but varies between cameras. We keep
it in a JSON file per camera (data/camera_configs/<camera_id>.json) — NEVER
hardcoded — so a new camera is a one-time point-click, drawable in the dashboard.

JSON schema (all coordinates in pixels of the camera's native resolution):
{
  "camera_id": "CAM_MG_01",
  "image_width": 1280, "image_height": 720,
  "no_park_polygons":  [{"name": "bus_stop", "points": [[x,y], ...]}],
  "lane_directions":   [{"name": "NB", "zone": [[x,y], ...],
                         "heading_deg": 90, "tolerance_deg": 55}],
  "stop_lines":        [{"name": "north", "segment": [[x1,y1],[x2,y2]],
                         "approach_heading_deg": 90}],
  "traffic_light":     {"roi": [x1,y1,x2,y2], "state_source": "hsv_roi"},
  "dwell_seconds_threshold": 12.0
}

state_source = "hsv_roi"     -> classify red/amber/green from the ROI (demo-grade)
state_source = "external_feed" -> production path: read from the signal controller
                                  (stubbed; returns 'unknown' so it never auto-challans)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "data" / "camera_configs"


# --------------------------------------------------------------------------- #
# Config dataclasses + IO
# --------------------------------------------------------------------------- #
@dataclass
class CameraConfig:
    camera_id: str
    image_width: int = 0
    image_height: int = 0
    no_park_polygons: list = field(default_factory=list)   # [{name, points:[[x,y],...]}]
    lane_directions: list = field(default_factory=list)    # [{name, zone, heading_deg, tolerance_deg}]
    stop_lines: list = field(default_factory=list)         # [{name, segment:[[x,y],[x,y]], approach_heading_deg}]
    traffic_light: dict = field(default_factory=dict)      # {roi:[x1,y1,x2,y2], state_source}
    dwell_seconds_threshold: float = 12.0
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "CameraConfig":
        return cls(
            camera_id=d.get("camera_id", "unknown"),
            image_width=int(d.get("image_width", 0)),
            image_height=int(d.get("image_height", 0)),
            no_park_polygons=d.get("no_park_polygons", []),
            lane_directions=d.get("lane_directions", []),
            stop_lines=d.get("stop_lines", []),
            traffic_light=d.get("traffic_light", {}),
            dwell_seconds_threshold=float(d.get("dwell_seconds_threshold", 12.0)),
            raw=d,
        )


def load_camera_config(camera_id, config_dir=CONFIG_DIR):
    """Load a camera's config, or None if there is no file for it."""
    if not camera_id:
        return None
    path = Path(config_dir) / f"{camera_id}.json"
    if not path.exists():
        return None
    try:
        return CameraConfig.from_dict(json.loads(path.read_text()))
    except Exception as exc:  # noqa: BLE001
        print(f"[camera_config] failed to load {path}: {exc}")
        return None


def write_sample_config(camera_id="CAM_DEMO_01", width=1280, height=720,
                        config_dir=CONFIG_DIR):
    """Write a representative demo config exercising every field. Returns path."""
    Path(config_dir).mkdir(parents=True, exist_ok=True)
    cfg = {
        "camera_id": camera_id,
        "image_width": width, "image_height": height,
        "no_park_polygons": [
            {"name": "bus_stop_zone",
             "points": [[40, 380], [430, 380], [430, 680], [40, 680]]}],
        "lane_directions": [
            {"name": "southbound_left", "heading_deg": 270, "tolerance_deg": 55,
             "zone": [[0, 0], [width // 2, 0], [width // 2, height], [0, height]]},
            {"name": "northbound_right", "heading_deg": 90, "tolerance_deg": 55,
             "zone": [[width // 2, 0], [width, 0], [width, height], [width // 2, height]]}],
        "stop_lines": [
            {"name": "north_approach",
             "segment": [[450, 360], [1150, 360]], "approach_heading_deg": 90}],
        "traffic_light": {"roi": [600, 40, 660, 170], "state_source": "hsv_roi"},
        "dwell_seconds_threshold": 8.0,
    }
    path = Path(config_dir) / f"{camera_id}.json"
    path.write_text(json.dumps(cfg, indent=2))
    return path


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def point_in_polygon(pt, polygon) -> bool:
    """Ray-casting point-in-polygon. polygon = [[x,y], ...]."""
    if not polygon or len(polygon) < 3:
        return False
    x, y = float(pt[0]), float(pt[1])
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and \
                (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1, p2, p3, p4) -> bool:
    """True if segment p1p2 intersects segment p3p4."""
    d1 = _ccw(p3, p4, p1)
    d2 = _ccw(p3, p4, p2)
    d3 = _ccw(p1, p2, p3)
    d4 = _ccw(p1, p2, p4)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    return False


def heading_degrees(p_prev, p_curr):
    """Compass-style heading of motion p_prev->p_curr in degrees [0,360).
    0=East/right, 90=North/up (screen y inverted), 180=West, 270=South/down.
    Returns None if displacement is negligible."""
    dx = float(p_curr[0]) - float(p_prev[0])
    dy = float(p_curr[1]) - float(p_prev[1])
    if (dx * dx + dy * dy) ** 0.5 < 1.5:
        return None
    # screen y grows downward; negate so 'up' = +90.
    ang = math.degrees(math.atan2(-dy, dx))
    return ang % 360.0


def angle_diff_deg(a, b):
    """Smallest absolute difference between two headings in degrees [0,180]."""
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


# --------------------------------------------------------------------------- #
# Traffic-light signal state (HSV on a configured ROI)
# --------------------------------------------------------------------------- #
def classify_traffic_light_state(frame, roi, min_lit_fraction=0.02):
    """Classify a traffic-light ROI as 'red'|'amber'|'green'|'unknown'.

    roi = [x1,y1,x2,y2]. 'unknown' (forces analytics_only, never auto-challan)
    when the ROI is too dark/washed-out to trust (glare, LED bloom, night halo).
    """
    if frame is None or not roi or len(roi) < 4:
        return "unknown"
    import cv2
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in roi[:4]]
    x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Only consider reasonably bright + saturated pixels (the lit lamp).
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    lit = (val > 110) & (sat > 80)
    total = crop.shape[0] * crop.shape[1]
    if total == 0 or (lit.sum() / total) < min_lit_fraction:
        return "unknown"
    hue = hsv[:, :, 0]
    red = (((hue < 10) | (hue > 160)) & lit).sum()
    amber = (((hue >= 10) & (hue < 35)) & lit).sum()
    green = (((hue >= 35) & (hue < 90)) & lit).sum()
    counts = {"red": int(red), "amber": int(amber), "green": int(green)}
    best = max(counts, key=counts.get)
    if counts[best] == 0:
        return "unknown"
    return best


if __name__ == "__main__":
    import cv2
    p = write_sample_config()
    print("wrote sample config ->", p)
    cfg = load_camera_config("CAM_DEMO_01")
    print("loaded:", cfg.camera_id, "polys", len(cfg.no_park_polygons),
          "lanes", len(cfg.lane_directions), "stop_lines", len(cfg.stop_lines),
          "light_roi", cfg.traffic_light.get("roi"))
    # geometry self-tests
    poly = cfg.no_park_polygons[0]["points"]
    assert point_in_polygon([200, 500], poly) is True
    assert point_in_polygon([1000, 100], poly) is False
    assert segments_intersect([500, 300], [500, 420], [450, 360], [1150, 360]) is True
    assert segments_intersect([0, 0], [10, 10], [450, 360], [1150, 360]) is False
    assert abs(heading_degrees([0, 0], [10, 0]) - 0.0) < 1
    assert abs(heading_degrees([0, 0], [0, -10]) - 90.0) < 1   # moving up
    assert angle_diff_deg(10, 350) == 20
    # HSV: synthesize a red and a green light ROI
    red_img = np.zeros((200, 200, 3), dtype="uint8"); red_img[60:120, 80:120] = (0, 0, 255)
    grn_img = np.zeros((200, 200, 3), dtype="uint8"); grn_img[60:120, 80:120] = (0, 255, 0)
    dark_img = np.zeros((200, 200, 3), dtype="uint8")
    assert classify_traffic_light_state(red_img, [0, 0, 200, 200]) == "red"
    assert classify_traffic_light_state(grn_img, [0, 0, 200, 200]) == "green"
    assert classify_traffic_light_state(dark_img, [0, 0, 200, 200]) == "unknown"
    print("camera_config self-test PASSED (geometry + HSV signal state).")
