"""Evidence packager for the Gridlock traffic-violation detection system.

Given a source image plus a list of detections (vehicles, riders, helmets,
license plates) this module renders an annotated evidence image with colour
coded bounding boxes and confidence labels, writes it to the evidence
directory with a timestamped filename, and returns a metadata dictionary
suitable for persisting to the violations / evidence database tables.

Colour convention (BGR, OpenCV):
    RED   -> violation detections  (e.g. "no helmet", "without helmet",
             "triple_riding", "red_light", or any configured violation type)
    GREEN -> compliant detections  (e.g. "helmet", "with helmet")
    BLUE  -> license plate          (e.g. "plate", "number plate")
    GRAY  -> anything else / unknown class

Public signature (relied on by other modules):
    package_evidence(image_path, detections, plate_text, violation_type,
                     metadata) -> dict

Run directly for a self-test:
    python src/enforcement/evidence_packager.py
"""

import os
import sys
import pathlib
from datetime import datetime, timezone

# Make the module runnable both as "python <file>" and "python -m src...".
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "data" / "evidence"

# BGR colours for OpenCV drawing.
COLOR_VIOLATION = (0, 0, 255)    # red
COLOR_COMPLIANT = (0, 200, 0)    # green
COLOR_PLATE = (255, 128, 0)      # blue
COLOR_OTHER = (128, 128, 128)    # gray

# Substrings (lower-cased) used to classify a detection's class name.
VIOLATION_KEYWORDS = (
    "no helmet", "no-helmet", "nohelmet", "without", "without helmet",
    "triple", "triple_riding", "triple riding", "red_light", "red light",
    "violation", "no_helmet", "rider_no_helmet",
)
COMPLIANT_KEYWORDS = (
    "helmet", "with helmet", "with_helmet", "compliant",
)
PLATE_KEYWORDS = (
    "plate", "number plate", "number_plate", "numberplate", "license",
    "licence", "license_plate",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now_iso():
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _classify_color(class_name, violation_type=None):
    """Pick a BGR box colour for a detection based on its class name.

    Args:
        class_name: detected class label (str).
        violation_type: the overall violation type for this evidence package;
            if a detection's class name matches it, the detection is treated
            as a violation. May be None.

    Returns:
        (bgr_color_tuple, category_str) where category is one of
        "violation", "compliant", "plate", "other".
    """
    name = str(class_name or "").strip().lower()
    vtype = str(violation_type or "").strip().lower()

    # Plates first so a "number plate" class never gets caught by other rules.
    if any(kw in name for kw in PLATE_KEYWORDS):
        return COLOR_PLATE, "plate"

    # Explicit violation keywords, or a class name matching the package's
    # declared violation_type.
    if any(kw in name for kw in VIOLATION_KEYWORDS):
        return COLOR_VIOLATION, "violation"
    if vtype and vtype in name:
        return COLOR_VIOLATION, "violation"

    # Compliant (checked after violations so "no helmet" is not mislabelled).
    if any(kw in name for kw in COMPLIANT_KEYWORDS):
        return COLOR_COMPLIANT, "compliant"

    return COLOR_OTHER, "other"


def _coerce_bbox(bbox):
    """Coerce a bbox into a clean (x1, y1, x2, y2) int tuple, or None."""
    if bbox is None:
        return None
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox[:4])
    except (TypeError, ValueError, IndexError):
        return None
    # Normalise so x1<=x2 and y1<=y2.
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def _draw_label(img, text, x, y, color):
    """Draw a filled label box with text just above the point (x, y)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = img.shape[:2]

    # Clamp the label so it stays on-canvas.
    top = max(0, y - th - baseline - 4)
    left = max(0, min(x, w - tw - 2))

    cv2.rectangle(
        img,
        (left, top),
        (left + tw + 2, top + th + baseline + 4),
        color,
        thickness=-1,
    )
    cv2.putText(
        img,
        text,
        (left + 1, top + th + 2),
        font,
        scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )


def _draw_detections(img, detections, violation_type):
    """Draw all detection boxes and labels onto img in place.

    Returns the number of boxes actually drawn.
    """
    drawn = 0
    for det in detections or []:
        if not isinstance(det, dict):
            continue
        bbox = _coerce_bbox(det.get("bbox"))
        if bbox is None:
            continue
        class_name = det.get("class_name", "object")
        conf = det.get("confidence")
        color, _category = _classify_color(class_name, violation_type)

        x1, y1, x2, y2 = bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=2)

        if isinstance(conf, (int, float)):
            label = "{} {:.2f}".format(class_name, float(conf))
        else:
            label = str(class_name)
        _draw_label(img, label, x1, y1, color)
        drawn += 1
    return drawn


def _draw_banner(img, violation_type, plate_text, timestamp):
    """Draw a translucent footer banner with case summary text."""
    h, w = img.shape[:2]
    band_h = 26
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - band_h), (w, h), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)

    plate_disp = plate_text if plate_text else "N/A"
    vtype_disp = violation_type if violation_type else "unknown"
    text = "GRIDLOCK EVIDENCE | {} | PLATE: {} | {}".format(
        vtype_disp, plate_disp, timestamp
    )
    cv2.putText(
        img,
        text,
        (6, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Temporal-evidence helpers (composite montage for video-based violations)
# ---------------------------------------------------------------------------

# BGR colours for traffic-signal-state badges.
SIGNAL_STATE_COLORS = {
    "red": (0, 0, 255),
    "amber": (0, 191, 255),
    "yellow": (0, 191, 255),
    "green": (0, 200, 0),
}

# Colour used to draw a centroid trajectory polyline / stop line.
COLOR_TRAJECTORY = (0, 215, 255)   # amber/gold
COLOR_STOP_LINE = (255, 0, 255)    # magenta


def _load_frame(frame):
    """Load a single frame into a BGR ndarray.

    Args:
        frame: either a path (str/Path) to an image, or an ndarray that is
            already a loaded BGR image.

    Returns:
        a BGR ndarray, or None if the frame could not be loaded.
    """
    if frame is None:
        return None
    if isinstance(frame, np.ndarray):
        return frame
    if isinstance(frame, (str, pathlib.Path)):
        img = cv2.imread(str(frame))
        return img
    # Best-effort: anything array-like that numpy can coerce.
    try:
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[2] in (3, 4):
            return arr[:, :, :3].astype("uint8")
    except Exception:  # noqa: BLE001
        return None
    return None


def _draw_trajectory(img, trajectory):
    """Draw a centroid polyline (list of (x, y)) onto img in place."""
    pts = []
    for pt in trajectory or []:
        try:
            x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
        except (TypeError, ValueError, IndexError):
            continue
        pts.append((x, y))
    if len(pts) >= 2:
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], COLOR_TRAJECTORY, thickness=2,
                     lineType=cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        cv2.circle(img, (x, y), 4, COLOR_TRAJECTORY, thickness=-1)
        if i == 0:
            _draw_label(img, "start", x, y, COLOR_TRAJECTORY)
        elif i == len(pts) - 1:
            _draw_label(img, "end", x, y, COLOR_TRAJECTORY)
    return len(pts)


def _draw_stop_line(img, stop_line):
    """Draw a stop line given as [[x1,y1],[x2,y2]] onto img in place."""
    try:
        (x1, y1), (x2, y2) = stop_line
        p1 = (int(round(float(x1))), int(round(float(y1))))
        p2 = (int(round(float(x2))), int(round(float(y2))))
    except (TypeError, ValueError, IndexError):
        return False
    cv2.line(img, p1, p2, COLOR_STOP_LINE, thickness=2, lineType=cv2.LINE_AA)
    _draw_label(img, "STOP LINE", p1[0], p1[1], COLOR_STOP_LINE)
    return True


def _draw_signal_badge(img, signal_state):
    """Draw a coloured traffic-signal-state badge in the top-right corner."""
    state = str(signal_state or "").strip().lower()
    if not state:
        return False
    color = SIGNAL_STATE_COLORS.get(state, COLOR_OTHER)
    h, w = img.shape[:2]
    text = "SIGNAL: {}".format(state.upper())
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    box_w = tw + 2 * pad + 18
    box_h = th + baseline + 2 * pad
    left = max(0, w - box_w - 4)
    top = 4
    cv2.rectangle(img, (left, top), (left + box_w, top + box_h),
                  (0, 0, 0), thickness=-1)
    cv2.circle(img, (left + pad + 7, top + box_h // 2), 7, color, thickness=-1)
    cv2.putText(img, text, (left + pad + 18, top + box_h - pad - 1),
                font, scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)
    return True


def _draw_dwell_overlay(img, dwell_seconds):
    """Overlay a dwell-time read-out in the top-left corner."""
    try:
        secs = float(dwell_seconds)
    except (TypeError, ValueError):
        return False
    text = "DWELL: {:.1f}s".format(secs)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    cv2.rectangle(img, (4, 4), (4 + tw + 2 * pad, 4 + th + baseline + 2 * pad),
                  (0, 0, 0), thickness=-1)
    cv2.putText(img, text, (4 + pad, 4 + th + pad),
                font, scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)
    return True


def _draw_temporal_annotations(img, annotations):
    """Draw all temporal annotations from the annotations dict onto img.

    Recognised keys: trajectory, stop_line, signal_state, dwell_seconds,
    lane_arrow. Unknown keys are ignored. Operates in place.
    """
    if not isinstance(annotations, dict):
        return
    if annotations.get("stop_line") is not None:
        _draw_stop_line(img, annotations.get("stop_line"))
    if annotations.get("trajectory") is not None:
        _draw_trajectory(img, annotations.get("trajectory"))
    if annotations.get("signal_state") is not None:
        _draw_signal_badge(img, annotations.get("signal_state"))
    if annotations.get("dwell_seconds") is not None:
        _draw_dwell_overlay(img, annotations.get("dwell_seconds"))
    lane_arrow = annotations.get("lane_arrow")
    if lane_arrow:
        h, w = img.shape[:2]
        _draw_label(img, "LANE: {}".format(str(lane_arrow)),
                    6, h - 4, COLOR_TRAJECTORY)


def _label_panel(panel, label):
    """Return a copy of panel with a titled header band drawn on top."""
    if panel is None:
        return None
    out = panel.copy()
    h, w = out.shape[:2]
    band_h = 24
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, band_h), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)
    cv2.putText(out, str(label), (6, band_h - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                lineType=cv2.LINE_AA)
    return out


def _resize_to_height(panel, target_h):
    """Resize a panel to target_h preserving aspect ratio."""
    h, w = panel.shape[:2]
    if h == target_h:
        return panel
    scale = target_h / float(h)
    new_w = max(1, int(round(w * scale)))
    return cv2.resize(panel, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _build_composite(primary_annotated, extra_panels):
    """Build a labelled side-by-side montage.

    Args:
        primary_annotated: the primary annotated frame (already labelled).
        extra_panels: list of (panel_ndarray, label) tuples.

    Returns:
        a single BGR ndarray montage.
    """
    panels = [_label_panel(primary_annotated, "PRIMARY")]
    for panel, label in extra_panels:
        panels.append(_label_panel(panel, label))
    panels = [p for p in panels if p is not None]
    if not panels:
        return None

    target_h = max(p.shape[0] for p in panels)
    resized = [_resize_to_height(p, target_h) for p in panels]

    gap = 8
    total_w = sum(p.shape[1] for p in resized) + gap * (len(resized) - 1)
    canvas = np.full((target_h, total_w, 3), 30, dtype=np.uint8)

    x = 0
    for p in resized:
        pw = p.shape[1]
        canvas[0:target_h, x:x + pw] = p
        x += pw + gap
    return canvas


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def package_evidence(image_path, detections, plate_text, violation_type,
                     metadata=None, output_dir=None,
                     extra_frames=None, annotations=None):
    """Render an annotated evidence image and return its metadata dict.

    Args:
        image_path: path to the source image (str or Path).
        detections: list of detection dicts, each with keys
            class_name (str), confidence (float), bbox ([x1,y1,x2,y2]).
            Missing/invalid entries are skipped gracefully.
        plate_text: recognised license-plate string (may be None/"").
        violation_type: violation category for this package, e.g.
            "helmet", "triple_riding", "red_light" (may be None).
        metadata: optional dict of extra fields merged into the result.
        output_dir: optional output directory; defaults to data/evidence/.
        extra_frames: optional list of (frame, label) tuples used to build a
            temporal composite. Each frame may be an ndarray (already-loaded
            BGR image) or a path. Labels caption each panel, e.g.
            ("first dwell", "last dwell") for parking, trajectory frames for
            wrong-way driving, or the crossing frame for red_light. When
            given, a side-by-side composite montage is also written and its
            path returned under "composite_path".
        annotations: optional dict of temporal annotations drawn onto the
            primary frame and composite. Recognised keys:
                signal_state  -> coloured badge (red/amber/green/...).
                dwell_seconds -> numeric overlay.
                trajectory    -> list of (x, y) centroids drawn as polyline.
                stop_line     -> [[x1,y1],[x2,y2]] line.
                lane_arrow    -> lane/arrow direction label.

    Returns:
        dict with keys: original_path, annotated_path, timestamp,
        violation_type, plate_number, detections, boxes_drawn, plus any
        keys from the passed metadata dict. When extra_frames is provided,
        also includes composite_path and extra_frame_paths. On unrecoverable
        error the dict still returns with annotated_path=None and an
        "error" key.
    """
    metadata = metadata or {}
    out_dir = pathlib.Path(output_dir) if output_dir else DEFAULT_EVIDENCE_DIR

    src_path = pathlib.Path(image_path)
    timestamp = _utc_now_iso()

    result = {
        "original_path": str(src_path),
        "annotated_path": None,
        "timestamp": timestamp,
        "violation_type": violation_type,
        "plate_number": plate_text if plate_text else None,
        "detections": list(detections or []),
        "boxes_drawn": 0,
    }
    # Merge caller metadata first; explicit fields above take precedence only
    # where they were set, so merge metadata then re-apply core fields.
    merged = dict(metadata)
    merged.update(result)
    result = merged

    try:
        print("[evidence_packager] Loading source image: {}".format(src_path))
        img = cv2.imread(str(src_path))
        if img is None:
            raise FileNotFoundError(
                "Could not read image (missing or unsupported): {}".format(src_path)
            )

        annotated = img.copy()
        drawn = _draw_detections(annotated, detections, violation_type)
        # Temporal annotations (no-op when annotations is None/empty).
        _draw_temporal_annotations(annotated, annotations)
        _draw_banner(annotated, violation_type, plate_text, timestamp)
        result["boxes_drawn"] = drawn
        print("[evidence_packager] Drew {} detection box(es).".format(drawn))

        out_dir.mkdir(parents=True, exist_ok=True)

        # Build a filesystem-safe, timestamped filename.
        fname_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        vtype_slug = "".join(
            c if c.isalnum() else "_"
            for c in str(violation_type or "violation")
        ).strip("_") or "violation"
        out_name = "evidence_{}_{}.jpg".format(vtype_slug, fname_ts)
        out_path = out_dir / out_name

        ok = cv2.imwrite(str(out_path), annotated)
        if not ok or not out_path.exists():
            raise IOError("cv2.imwrite failed to write {}".format(out_path))

        result["annotated_path"] = str(out_path)
        print("[evidence_packager] Saved annotated evidence -> {}".format(out_path))

        # ---- Temporal composite (only when extra_frames provided) ----------
        if extra_frames:
            extra_panels = []
            extra_frame_paths = []
            for idx, item in enumerate(extra_frames):
                # Accept (frame, label) or a bare frame.
                if isinstance(item, (tuple, list)) and len(item) >= 1:
                    frame = item[0]
                    label = item[1] if len(item) >= 2 else "frame {}".format(idx + 1)
                else:
                    frame = item
                    label = "frame {}".format(idx + 1)

                panel = _load_frame(frame)
                if panel is None:
                    print(
                        "[evidence_packager] WARN: could not load extra frame "
                        "{} ({}), skipping.".format(idx + 1, label),
                        file=sys.stderr,
                    )
                    continue

                panel = panel.copy()
                # Draw the same temporal annotations on each extra panel.
                _draw_temporal_annotations(panel, annotations)
                extra_panels.append((panel, str(label)))

                ef_name = "evidence_{}_{}_extra{}.jpg".format(
                    vtype_slug, fname_ts, idx + 1
                )
                ef_path = out_dir / ef_name
                if cv2.imwrite(str(ef_path), panel) and ef_path.exists():
                    extra_frame_paths.append(str(ef_path))

            composite = _build_composite(annotated, extra_panels)
            if composite is not None:
                comp_name = "evidence_{}_{}_composite.jpg".format(
                    vtype_slug, fname_ts
                )
                comp_path = out_dir / comp_name
                ok_c = cv2.imwrite(str(comp_path), composite)
                if not ok_c or not comp_path.exists():
                    raise IOError(
                        "cv2.imwrite failed to write composite {}".format(comp_path)
                    )
                result["composite_path"] = str(comp_path)
                result["extra_frame_paths"] = extra_frame_paths
                print(
                    "[evidence_packager] Saved composite evidence "
                    "({} panel(s)) -> {}".format(
                        len(extra_panels) + 1, comp_path
                    )
                )

    except Exception as exc:  # noqa: BLE001 - never crash silently
        result["error"] = str(exc)
        print("[evidence_packager] ERROR: {}".format(exc), file=sys.stderr)

    return result


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("evidence_packager self-test")
    print("=" * 70)

    sample = PROJECT_ROOT / "data" / "samples" / "traffic_bus.jpg"

    fake_detections = [
        {"class_name": "rider_no_helmet", "confidence": 0.91,
         "bbox": [60, 40, 220, 300], "class_id": 0},
        {"class_name": "helmet", "confidence": 0.84,
         "bbox": [260, 50, 360, 150], "class_id": 1},
        {"class_name": "number plate", "confidence": 0.77,
         "bbox": [120, 250, 260, 300], "class_id": 2},
    ]

    pkg = package_evidence(
        image_path=sample,
        detections=fake_detections,
        plate_text="KA 01 AB 1234",
        violation_type="helmet",
        metadata={
            "camera_id": "CAM_01",
            "source_type": "cctv",
            "intersection_name": "Test Junction",
        },
    )

    print("\nReturned evidence metadata dict:")
    for key, value in pkg.items():
        if key == "detections":
            print("  detections: {} item(s)".format(len(value)))
        else:
            print("  {}: {}".format(key, value))

    annotated_path = pkg.get("annotated_path")
    assert "error" not in pkg, "package_evidence reported error: {}".format(
        pkg.get("error")
    )
    assert annotated_path is not None, "annotated_path is None"
    assert pathlib.Path(annotated_path).exists(), (
        "annotated file does not exist: {}".format(annotated_path)
    )
    assert pkg["boxes_drawn"] == 3, (
        "expected 3 boxes drawn, got {}".format(pkg["boxes_drawn"])
    )
    assert pkg["plate_number"] == "KA 01 AB 1234"
    assert pkg["violation_type"] == "helmet"
    assert pkg["camera_id"] == "CAM_01", "metadata not merged"

    print("\nSELF-TEST (single-frame) PASSED: annotated evidence exists at {}".format(
        annotated_path
    ))

    # -----------------------------------------------------------------------
    # Temporal case: synthesize a few frames + an annotations dict and confirm
    # a composite image is written.
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("evidence_packager temporal self-test")
    print("=" * 70)

    base = cv2.imread(str(sample))
    if base is None:
        # Fall back to a synthetic canvas if the sample is unreadable.
        base = np.full((360, 480, 3), 70, dtype=np.uint8)
    h, w = base.shape[:2]

    # Synthesize 3 distinct frames (tinted copies) standing in for first/last
    # dwell + a mid trajectory frame.
    frame_a = base.copy()
    frame_b = (base.astype("int16") + 25).clip(0, 255).astype("uint8")
    frame_c = (base.astype("int16") - 25).clip(0, 255).astype("uint8")

    temporal_annotations = {
        "signal_state": "red",
        "dwell_seconds": 42.5,
        "trajectory": [
            (int(w * 0.20), int(h * 0.80)),
            (int(w * 0.40), int(h * 0.60)),
            (int(w * 0.60), int(h * 0.40)),
            (int(w * 0.80), int(h * 0.25)),
        ],
        "stop_line": [[int(w * 0.10), int(h * 0.70)],
                      [int(w * 0.90), int(h * 0.70)]],
        "lane_arrow": "straight-only",
    }

    temporal_detections = [
        {"class_name": "wrong_side_driving", "confidence": 0.82,
         "bbox": [int(w * 0.30), int(h * 0.35), int(w * 0.60), int(h * 0.75)],
         "class_id": 0},
    ]

    pkg_t = package_evidence(
        image_path=sample,
        detections=temporal_detections,
        plate_text="KA 05 XY 9876",
        violation_type="wrong_side_driving",
        metadata={"camera_id": "CAM_07", "source_type": "cctv"},
        extra_frames=[
            (frame_a, "first dwell"),
            (frame_b, "trajectory mid"),
            (frame_c, "last dwell"),
        ],
        annotations=temporal_annotations,
    )

    print("\nReturned temporal evidence metadata dict:")
    for key, value in pkg_t.items():
        if key == "detections":
            print("  detections: {} item(s)".format(len(value)))
        else:
            print("  {}: {}".format(key, value))

    assert "error" not in pkg_t, "temporal package_evidence reported error: {}".format(
        pkg_t.get("error")
    )
    composite_path = pkg_t.get("composite_path")
    assert composite_path is not None, "composite_path missing for temporal case"
    assert pathlib.Path(composite_path).exists(), (
        "composite file does not exist: {}".format(composite_path)
    )
    assert pkg_t.get("annotated_path") is not None, "temporal annotated_path is None"
    assert pathlib.Path(pkg_t["annotated_path"]).exists()
    extra_paths = pkg_t.get("extra_frame_paths")
    assert isinstance(extra_paths, list) and len(extra_paths) == 3, (
        "expected 3 extra frame paths, got {}".format(extra_paths)
    )
    for ep in extra_paths:
        assert pathlib.Path(ep).exists(), "missing extra frame: {}".format(ep)
    # Composite must be wider than the primary annotated frame (montage).
    comp_img = cv2.imread(composite_path)
    assert comp_img is not None and comp_img.shape[1] > w, (
        "composite does not look like a montage (width {} <= {})".format(
            None if comp_img is None else comp_img.shape[1], w
        )
    )

    print("\nSELF-TEST (temporal) PASSED: composite evidence exists at {}".format(
        composite_path
    ))

    # -----------------------------------------------------------------------
    # Backward-compat guard: omitting extra_frames must NOT add composite keys.
    # -----------------------------------------------------------------------
    pkg_plain = package_evidence(
        image_path=sample,
        detections=fake_detections,
        plate_text="KA 01 AB 1234",
        violation_type="helmet",
    )
    assert "composite_path" not in pkg_plain, (
        "composite_path leaked into a non-temporal package"
    )
    assert "extra_frame_paths" not in pkg_plain, (
        "extra_frame_paths leaked into a non-temporal package"
    )
    print("BACKWARD-COMPAT guard PASSED: no composite keys without extra_frames.")

    print("\nOK")
