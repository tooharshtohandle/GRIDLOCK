"""
run_video.py — Lightweight VIDEO mode for the Gridlock pipeline.

Differentiator add-on: a single physical violation (e.g. one rider without a
helmet) is visible across MANY consecutive video frames. Naively running every
frame through the image pipeline would insert that ONE offence N times, wildly
inflating the challan count. This module processes every Nth frame through the
EXISTING image pipeline (demo.run_demo.run_pipeline / its components) and uses a
lightweight centroid + IoU tracker to link a violation's box across the
processed frames, so the same physical violation collapses into ONE database
record instead of N.

It deliberately reuses the already-built, already-validated components rather
than re-implementing detection/enforcement:
    - resolve_model_path / detect_violations  (detection)
    - classify_weather / enhance_image        (preprocessing)
    - _derive_violations / _find_plate        (run_demo violation derivation)
    - compute_overall_confidence / route_violation (enforcement)
    - find_duplicate / merge_violations       (cross-source dedup)
    - package_evidence                         (evidence)
    - db_manager.insert_violation / insert_evidence / update_violation

NO heavy DeepSORT dependency: the tracker is ~70 lines of centroid + IoU
association with a small max-age, which is plenty for sparse, strided frames.

Public API
----------
    iou(box_a, box_b) -> float
    centroid(box) -> (cx, cy)
    CentroidIoUTracker(...).update(boxes) -> list[track_id per box]
    process_video(video_path, stride=15, source_type="cctv", camera_id=...,
                  lat=..., lon=..., intersection_name=None, db_path=None,
                  save_video=False) -> summary dict
    create_sample_clip(out_path, ...) -> path   (used when no MP4 exists)

CLI
---
    python demo/run_video.py --video data/samples/demo_clip.mp4 \
        --stride 15 --source_type cctv --camera_id CAM_VID_01 \
        --lat 12.9759 --lon 77.6050 --intersection "MG Road Junction" \
        --save-video

This module is independently runnable: with no MP4 present it first synthesises
data/samples/demo_clip.mp4 from real helmet test images, then processes it.
"""

import os
import sys
import time
import pathlib

# Make this runnable as "python demo/run_video.py" and "python -m demo.run_video".
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# Must be set BEFORE ultralytics is imported anywhere downstream.
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import cv2

# Reuse the existing pipeline pieces. We import run_demo as a module so we can
# call its (private but stable) violation-derivation helpers without copying
# logic. Public entry points are imported by name.
from demo import run_demo
from demo.run_demo import (
    run_pipeline,            # re-exported for callers / parity with the brief
    _derive_violations,
    _find_plate,
)
from src.preprocessing.weather_classifier import classify_weather
from src.preprocessing.adaptive_enhance import enhance_image
from src.detection.violation_detector import (
    detect_violations, detect_unioned, resolve_model_path)
from src.detection.registry import FrameContext, run_detectors, load_builtin_detectors
from src.detection.camera_config import load_camera_config, classify_traffic_light_state
from src.detection.ocr_reader import read_plate
from src.enforcement.confidence_router import (
    compute_overall_confidence,
    route_violation,
)
from src.enforcement.dedup_engine import find_duplicate, merge_violations
from src.enforcement.evidence_packager import package_evidence
from src.analytics.db_manager import (
    DEFAULT_DB,
    init_db,
    insert_violation,
    insert_evidence,
    update_violation,
    execute_raw,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_CLIP = PROJECT_ROOT / "data" / "samples" / "demo_clip.mp4"


# =========================================================================== #
# Geometry helpers                                                            #
# =========================================================================== #

def iou(box_a, box_b):
    """Intersection-over-union of two [x1,y1,x2,y2] boxes (0.0 on bad input)."""
    try:
        ax1, ay1, ax2, ay2 = (float(v) for v in box_a[:4])
        bx1, by1, bx2, by2 = (float(v) for v in box_b[:4])
    except (TypeError, ValueError, IndexError):
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def centroid(box):
    """Return the (cx, cy) centre of an [x1,y1,x2,y2] box."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _diag(box):
    """Box diagonal length — used to scale the centroid-distance gate."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


# =========================================================================== #
# Lightweight centroid + IoU tracker (no DeepSORT)                            #
# =========================================================================== #

class CentroidIoUTracker:
    """Associate per-frame violation boxes into persistent tracks.

    A detection in the current frame is matched to an existing track when EITHER
    their IoU >= iou_thresh OR the centroid distance is within a fraction of the
    box diagonal (dist_frac). The best (highest-IoU, then nearest) match wins.
    Unmatched detections spawn new tracks. Tracks unseen for `max_age` processed
    frames are retired. Each track == ONE physical violation.

    Tracks are keyed per violation_type so a helmet box never merges into a
    triple-riding box at the same location.
    """

    def __init__(self, iou_thresh=0.3, dist_frac=0.6, max_age=3):
        self.iou_thresh = float(iou_thresh)
        self.dist_frac = float(dist_frac)
        self.max_age = int(max_age)
        self._tracks = {}      # track_id -> dict(box, centroid, type, last_seen, hits)
        self._next_id = 1
        self._frame_idx = 0

    def update(self, boxes, types=None):
        """Match this frame's boxes to tracks; return one track_id per box.

        Args:
            boxes: list of [x1,y1,x2,y2] for the current processed frame.
            types: optional parallel list of violation_type strings (so tracks
                   stay type-consistent). Defaults to all "".

        Returns:
            list[int] track ids aligned with `boxes` (-1 only on unusable box).
        """
        self._frame_idx += 1
        types = types or [""] * len(boxes)
        assigned = [-1] * len(boxes)
        used_tracks = set()

        # Build candidate (det_index, track_id, iou, dist) matches.
        candidates = []
        for di, box in enumerate(boxes):
            try:
                c = centroid(box)
                d = _diag(box) or 1.0
            except (TypeError, ValueError, IndexError):
                continue
            for tid, tr in self._tracks.items():
                if tr["type"] != types[di]:
                    continue
                ov = iou(box, tr["box"])
                dist = ((c[0] - tr["centroid"][0]) ** 2 +
                        (c[1] - tr["centroid"][1]) ** 2) ** 0.5
                near = dist <= self.dist_frac * d
                if ov >= self.iou_thresh or near:
                    # Rank: prefer higher IoU, then smaller normalised distance.
                    candidates.append((di, tid, ov, dist / d))

        # Greedy assignment, best matches first.
        candidates.sort(key=lambda t: (-t[2], t[3]))
        for di, tid, _ov, _nd in candidates:
            if assigned[di] != -1 or tid in used_tracks:
                continue
            assigned[di] = tid
            used_tracks.add(tid)
            tr = self._tracks[tid]
            tr["box"] = list(boxes[di][:4])
            tr["centroid"] = centroid(boxes[di])
            tr["last_seen"] = self._frame_idx
            tr["hits"] += 1
            tr["centroid_history"].append(tr["centroid"])
            if len(tr["centroid_history"]) > 64:
                tr["centroid_history"] = tr["centroid_history"][-64:]

        # Unmatched detections -> new tracks.
        for di, box in enumerate(boxes):
            if assigned[di] != -1:
                continue
            try:
                c = centroid(box)
            except (TypeError, ValueError, IndexError):
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                "box": list(box[:4]),
                "centroid": c,
                "type": types[di],
                "first_seen": self._frame_idx,
                "last_seen": self._frame_idx,
                "hits": 1,
                "centroid_history": [c],
            }
            assigned[di] = tid

        # Retire stale tracks.
        stale = [tid for tid, tr in self._tracks.items()
                 if self._frame_idx - tr["last_seen"] > self.max_age]
        for tid in stale:
            del self._tracks[tid]

        return assigned

    def snapshot(self):
        """Return a shallow copy of current tracks (with id) for a FrameContext.

        Each track: {track_id, box, centroid, centroid_history, type, hits,
        first_seen, last_seen}. Detectors derive dwell (hits/elapsed), heading
        (centroid_history delta) and line-crossings from this.
        """
        return {tid: {"track_id": tid, **dict(tr)} for tid, tr in self._tracks.items()}


# =========================================================================== #
# Sample-clip synthesis                                                       #
# =========================================================================== #

def _pick_source_images(n_sources=2):
    """Pick a few real no-helmet test images to build the sample clip from.

    Prefers images that the deployed model detects a no-helmet box in, so the
    synthesised clip actually yields violations. Falls back to any test image.
    """
    test_dir = PROJECT_ROOT / "data" / "helmet_dataset" / "test" / "images"
    # Known-good no-helmet + plate frames (verified against the deployed model).
    preferred = [
        "frame_12_1313_jpg.rf.967c36ff082a1ef59d79b6ac2fa6406b.jpg",
        "frame_10_577_jpg.rf.eacd4b6127328061eefb140cf4340d37.jpg",
        "163256_jpg.rf.aa869cf792410a282bab0b85ff4446af.jpg",
        "162363_jpg.rf.11f586cc7b51832db85d166b3c3da94d.jpg",
    ]
    chosen = []
    for name in preferred:
        p = test_dir / name
        if p.exists():
            chosen.append(p)
        if len(chosen) >= n_sources:
            break
    if not chosen and test_dir.exists():
        chosen = sorted(test_dir.glob("*.jpg"))[:n_sources]
    return chosen


def create_sample_clip(out_path=DEFAULT_SAMPLE_CLIP, fps=10, seconds_per_source=7,
                       size=(960, 540), n_sources=2):
    """Synthesise an MP4 from real helmet test images with a slow pan/zoom.

    Each source image is animated with a gentle Ken-Burns pan+zoom so the SAME
    violation persists across many frames (a moving but identical offender),
    which is exactly the duplicate-explosion the tracker must collapse. Distinct
    source images give the clip more than one unique track so the demo is honest.

    Returns the output path (str). Never raises on a single bad frame.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sources = _pick_source_images(n_sources=n_sources)
    if not sources:
        raise FileNotFoundError("no helmet test images found to build a sample clip")

    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter could not open {out_path}")

    frames_per_source = int(fps * seconds_per_source)
    total_written = 0
    print(f"[run_video] Synthesising sample clip {out_path} "
          f"({len(sources)} source(s) x {frames_per_source} frames @ {fps}fps)...")

    for src in sources:
        base = cv2.imread(str(src))
        if base is None:
            print(f"[run_video] WARNING: could not read {src}; skipping.")
            continue
        bh, bw = base.shape[:2]
        for f in range(frames_per_source):
            t = f / max(1, frames_per_source - 1)        # 0..1
            # Zoom from 1.00 -> 1.15 and pan diagonally across the frame.
            zoom = 1.0 + 0.15 * t
            cw, ch = int(bw / zoom), int(bh / zoom)
            max_x, max_y = bw - cw, bh - ch
            x0 = int(max_x * t)
            y0 = int(max_y * (1.0 - t))
            crop = base[y0:y0 + ch, x0:x0 + cw]
            try:
                frame = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
            except cv2.error:
                frame = cv2.resize(base, (w, h))
            writer.write(frame)
            total_written += 1

    writer.release()
    print(f"[run_video] Sample clip written: {total_written} frames -> {out_path}")
    return str(out_path)


# =========================================================================== #
# Per-frame processing (reuses the run_demo components)                       #
# =========================================================================== #

def _process_frame(frame_bgr, model_path, helmet_model_active, tmp_path):
    """Run ONE frame through preprocessing + detection + violation derivation.

    Reuses run_demo's _derive_violations / _find_plate so behaviour matches the
    image pipeline exactly. Returns (violations, plate_text, plate_conf,
    detections, weather, preprocessing). Never raises.
    """
    # Persist the frame so the file-path-based components work unchanged.
    cv2.imwrite(str(tmp_path), frame_bgr)

    # Weather + adaptive enhancement (mirrors run_pipeline steps 1-2).
    try:
        weather = classify_weather(str(tmp_path)).get("condition", "Clear")
    except Exception:  # noqa: BLE001
        weather = "Clear"
    detect_target = str(tmp_path)
    preprocessing = "none"
    try:
        enhanced, applied = enhance_image(str(tmp_path), condition=weather)
        preprocessing = applied
        if applied != "none" and enhanced is not None and enhanced.size > 9:
            enh_path = tmp_path.with_name(tmp_path.stem + "_enh.jpg")
            if cv2.imwrite(str(enh_path), enhanced):
                detect_target = str(enh_path)
    except Exception:  # noqa: BLE001
        preprocessing = "none"

    # Detection.
    try:
        detections = detect_violations(detect_target, model_path=model_path,
                                       confidence_threshold=0.25)
    except Exception:  # noqa: BLE001
        detections = []

    # Violation derivation + plate OCR — identical logic to the image pipeline.
    derived, _is_fallback = _derive_violations(detections, helmet_model_active)
    plate_text, plate_conf, _note, _src, _valid = _find_plate(detections, str(tmp_path))
    return derived, plate_text, plate_conf, detections, weather, preprocessing


# =========================================================================== #
# Main video processing                                                       #
# =========================================================================== #

def process_video(
    video_path,
    stride=15,
    source_type="cctv",
    camera_id="CAM_VID_01",
    lat=12.9759,
    lon=77.6050,
    intersection_name=None,
    db_path=None,
    save_video=False,
):
    """Process every `stride`-th frame and insert cross-frame-deduped violations.

    Pipeline per processed frame: preprocess -> detect -> derive violations ->
    OCR plate. The CentroidIoUTracker links each violation box to a persistent
    track across frames. At the end, each TRACK yields at most ONE database
    record (its peak-detection-confidence frame), so a violation visible in N
    frames is inserted once, not N times. Existing-DB dedup (find_duplicate /
    merge_violations) still runs so cross-source fusion is preserved.

    Returns a summary dict with the raw-vs-unique counts and runtime. Never
    raises — any per-frame failure is counted and the run continues.
    """
    db_path = db_path or DEFAULT_DB
    video_path = str(video_path)
    t_start = time.time()

    summary = {
        "video_path": video_path,
        "stride": stride,
        "source_type": source_type,
        "camera_id": camera_id,
        "total_frames": 0,
        "frames_processed": 0,
        "raw_violation_detections": 0,   # sum over processed frames (pre-track)
        "unique_violations": 0,          # distinct tracks (post cross-frame dedup)
        "db_inserted": 0,
        "db_merged": 0,
        "annotated_video": None,
        "runtime_sec": 0.0,
        "errors": [],
        "tracks": [],                    # per-track summary for printing
    }

    print("=" * 74)
    print(f"GRIDLOCK VIDEO PIPELINE  |  {video_path}  (stride={stride})")
    print("=" * 74)

    if not Path(video_path).exists():
        msg = f"input video not found: {video_path}"
        print(f"[run_video] ERROR: {msg}")
        summary["errors"].append(msg)
        return summary

    try:
        init_db(db_path)
    except Exception as exc:  # noqa: BLE001
        summary["errors"].append(f"init_db failed: {exc}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        msg = f"could not open video: {video_path}"
        print(f"[run_video] ERROR: {msg}")
        summary["errors"].append(msg)
        return summary

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    summary["total_frames"] = total_frames

    try:
        model_path = resolve_model_path()
    except Exception as exc:  # noqa: BLE001
        model_path = None
        summary["errors"].append(f"model resolution failed: {exc}")
    helmet_model_active = bool(model_path) and "helmet" in str(model_path).lower()

    tmp_dir = PROJECT_ROOT / "data" / "_video_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / "frame.jpg"

    tracker = CentroidIoUTracker(iou_thresh=0.3, dist_frac=0.6, max_age=3)

    # Classes we TRACK across frames so the temporal detectors have stable tracks
    # (vehicles + riders + persons). Single-frame detectors read ctx.detections.
    TRACK_CLASSES = {"car", "bus", "truck", "motorcycle", "bicycle", "bike",
                     "person", "no-helmet"}
    camera_config = load_camera_config(camera_id)
    if camera_config is None:
        print(f"[run_video] No camera config for '{camera_id}' -> spatial detectors "
              f"(parking/wrong-way/red-light/stop-line) inactive this run.")
    load_builtin_detectors()
    sec_per_frame = stride / max(1.0, fps)   # real seconds between processed frames

    def _frame_plate_lookup(frame_bgr):
        def _lookup(bbox):
            try:
                x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
                crop = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if crop.size == 0:
                    return (None, 0.0, None, False)
                ocr = read_plate(crop)
                return (ocr.get("text") or None, float(ocr.get("confidence", 0.0)),
                        ocr.get("source"), bool(ocr.get("is_valid_indian_plate")))
            except Exception:  # noqa: BLE001
                return (None, 0.0, None, False)
        return _lookup

    def _signal_state(frame_bgr):
        tl = camera_config.traffic_light if camera_config else {}
        roi = (tl or {}).get("roi")
        if not roi or (tl or {}).get("state_source", "hsv_roi") != "hsv_roi":
            return None  # external_feed not wired -> unknown -> never auto-challan
        try:
            return classify_traffic_light_state(frame_bgr, roi)
        except Exception:  # noqa: BLE001
            return "unknown"

    # (violation_type, track_id) -> obs dict (best evidence_strength so far).
    best_candidates = {}

    writer = None
    out_video_path = None
    if save_video:
        out_video_path = (PROJECT_ROOT / "data" / "samples" / "_out" /
                          (Path(video_path).stem + "_annotated.mp4"))
        out_video_path.parent.mkdir(parents=True, exist_ok=True)
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 960
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 540
        writer = cv2.VideoWriter(
            str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, fps / max(1, stride)), (ow, oh))
        if not writer.isOpened():
            print("[run_video] WARNING: could not open annotated writer; skipping save.")
            writer = None

    frame_idx = -1
    processed = 0
    # Base timestamp; each processed frame advances by its real video offset so
    # cross-source dedup time windows behave sensibly.
    base_ts = datetime.now()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % stride != 0:
            continue
        processed += 1

        try:
            dets = detect_unioned(frame, confidence_threshold=0.25)
        except Exception as exc:  # noqa: BLE001
            summary["errors"].append(f"frame {frame_idx} detect failed: {exc}")
            continue

        # Track vehicles/riders/persons so temporal detectors have stable tracks.
        tb, tt = [], []
        for d in dets:
            cn = (d.get("class_name") or "").lower()
            if cn in TRACK_CLASSES and d.get("bbox"):
                tb.append(d["bbox"]); tt.append(cn)
        if tb:
            tracker.update(tb, tt)
        tracks = tracker.snapshot()
        for tr in tracks.values():
            tr["dwell_seconds"] = (tr["last_seen"] - tr["first_seen"]) * sec_per_frame

        frame_ts = (base_ts + timedelta(seconds=frame_idx / max(1.0, fps))) \
            .isoformat(timespec="seconds")
        ctx = FrameContext(
            detections=dets, timestamp=frame_ts, frame=frame, image_path=None,
            tracks=tracks, camera_config=camera_config,
            signal_state=_signal_state(frame),
            plate_lookup=_frame_plate_lookup(frame),
            fps=1.0 / max(sec_per_frame, 1e-6))
        try:
            cands = run_detectors(ctx, video=True)   # single-frame + temporal
        except Exception as exc:  # noqa: BLE001
            summary["errors"].append(f"detectors frame {frame_idx}: {exc}")
            cands = []
        summary["raw_violation_detections"] += len(cands)

        # Single-frame detectors (helmet/triple/seatbelt) emit candidates with
        # track_id=None. Assign each the tracker track whose box best overlaps it
        # so the (type, track_id) cross-frame dedup actually collapses the same
        # physical violation seen across many frames into ONE record (adversarial-
        # audit fix: a bbox-keyed fallback never collapses, over-inserting N times).
        for c in cands:
            if c.track_id is None and c.bbox:
                best_tid, best_ov = None, 0.0
                for tid, tr in tracks.items():
                    ov = iou(c.bbox, tr.get("box") or [0, 0, 0, 0])
                    if ov > best_ov:
                        best_ov, best_tid = ov, tid
                if best_tid is not None and best_ov >= 0.3:
                    c.track_id = best_tid

        for c in cands:
            tkey = c.track_id if c.track_id is not None else f"bx{tuple(c.bbox or [])}"
            key = (c.violation_type, tkey)
            prev = best_candidates.get(key)
            if prev is None or float(c.evidence_strength) > prev["detection_confidence"]:
                ev_img = tmp_dir / f"ev_{c.violation_type}_{processed}.jpg"
                cv2.imwrite(str(ev_img), frame)
                best_candidates[key] = {
                    "track_id": c.track_id if c.track_id is not None else -1,
                    "violation_type": c.violation_type,
                    "detection_confidence": float(c.evidence_strength),
                    "plate_number": c.plate_text,
                    "plate_confidence": float(c.plate_confidence or 0.0),
                    "bbox": list(c.bbox or []),
                    "weather": "Clear", "preprocessing": "none",
                    "image_path": str(ev_img), "timestamp": frame_ts, "hits": 1,
                    "cannot_tell": bool(c.cannot_tell), "mechanism": c.mechanism,
                }
            else:
                best_candidates[key]["hits"] += 1

        if writer is not None:
            writer.write(frame)
        if processed % 5 == 0 or cands:
            print(f"[run_video] frame {frame_idx:>4}: {len(cands)} candidate(s); "
                  f"unique so far={len(best_candidates)}.")

    cap.release()
    if writer is not None:
        writer.release()
        summary["annotated_video"] = str(out_video_path)
        print(f"[run_video] Annotated video -> {out_video_path}")

    summary["frames_processed"] = processed
    summary["unique_violations"] = len(best_candidates)

    # ---- Persist one record per unique (type, track). Video NEVER auto-challans
    # (single-frame video reads are unstable); _persist_track caps auto->review and
    # restricts cross-source dedup to PRE-EXISTING records so distinct same-run
    # tracks cannot collapse into one and drop a real violation. ---------------
    try:
        rows = execute_raw("SELECT COALESCE(MAX(id), 0) AS m FROM violations",
                           db_path=db_path)
        pre_run_max_id = int(rows[0]["m"]) if rows else 0
    except Exception:  # noqa: BLE001
        pre_run_max_id = 0

    for _key, obs in sorted(best_candidates.items(), key=lambda kv: str(kv[0])):
        rec = _persist_track(obs, source_type, camera_id, lat, lon,
                             intersection_name, db_path, dedup_max_id=pre_run_max_id)
        summary["tracks"].append(rec)
        if rec["action"] == "inserted":
            summary["db_inserted"] += 1
        elif rec["action"] == "merged":
            summary["db_merged"] += 1

    summary["runtime_sec"] = round(time.time() - t_start, 2)
    print(_render_video_summary(summary))
    return summary


def _annotate(frame, derived, track_ids):
    """Draw violation boxes + track ids on a copy of the frame for --save-video."""
    out = frame.copy()
    for v, tid in zip(derived, track_ids):
        bbox = v.get("bbox")
        if not bbox:
            continue
        x1, y1, x2, y2 = (int(round(float(c))) for c in bbox[:4])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{v.get('violation_type', '?')} #T{tid}"
        cv2.putText(out, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


def _persist_track(obs, source_type, camera_id, lat, lon, intersection_name, db_path,
                   dedup_max_id=None):
    """Route, dedup-against-DB, insert/merge and package ONE unique violation.

    dedup_max_id: if set, a cross-source duplicate is only accepted when the
    matched record id is <= dedup_max_id (i.e. it pre-existed this video run),
    preventing two distinct same-run tracks from merging into one record.
    """
    vtype = obs["violation_type"]
    det_conf = obs["detection_confidence"]
    plate_text = obs.get("plate_number")
    plate_conf = obs.get("plate_confidence", 0.0)

    rec = {
        "track_id": obs["track_id"],
        "violation_type": vtype,
        "frames_seen": obs.get("hits", 1),
        "detection_confidence": round(det_conf, 4),
        "plate_number": plate_text,
        "overall_confidence": None,
        "routing_tier": None,
        "action": None,
        "violation_id": None,
        "evidence_image_path": None,
    }

    try:
        overall = compute_overall_confidence(det_conf, plate_conf, vtype)
        routing = route_violation(overall, vtype)
        tier = routing["tier"]
        # SAFETY (post-adversarial-review): a plate read from a SINGLE video frame
        # is unstable and can flip between frames (and the VLM can hallucinate on
        # blur). Video is therefore NEVER allowed to auto-challan — the strongest
        # tier it can reach is human_review, so an officer verifies the plate
        # across frames before any fine is issued.
        if tier == "auto_challan":
            tier = "human_review"
        # A detector abstention (VLM cannot_tell, or red-light with unknown signal
        # state) is logged for analytics only — never an enforcement action.
        if obs.get("cannot_tell"):
            tier = "analytics_only"
        rec["overall_confidence"] = overall
        rec["routing_tier"] = tier
    except Exception as exc:  # noqa: BLE001
        overall = 0.0
        rec["overall_confidence"] = 0.0
        rec["routing_tier"] = "analytics_only"
        print(f"[run_video] routing failed for track {obs['track_id']} ({exc}).")

    violation_row = {
        "plate_number": plate_text,
        "plate_confidence": round(float(plate_conf), 4),
        "violation_type": vtype,
        "detection_confidence": round(det_conf, 4),
        "overall_confidence": rec["overall_confidence"],
        "routing_tier": rec["routing_tier"],
        "source_type": source_type,
        "camera_id": camera_id,
        "latitude": lat,
        "longitude": lon,
        "intersection_name": intersection_name,
        "timestamp": obs.get("timestamp"),
        "weather_condition": obs.get("weather"),
        "preprocessing_applied": obs.get("preprocessing"),
        "evidence_image_path": None,
        "merged_with": None,
        "status": "pending",
    }

    # Cross-source dedup against the existing DB (plate-keyed) — preserved, but
    # restricted to PRE-EXISTING records so two distinct tracks from this same
    # video cannot collapse into one (which would drop a real violation).
    existing_id = None
    if plate_text:
        try:
            existing_id = find_duplicate(violation_row, db_path=db_path)
            if (existing_id is not None and dedup_max_id is not None
                    and int(existing_id) > dedup_max_id):
                existing_id = None  # same-run sibling track -> keep as distinct record
        except Exception:  # noqa: BLE001
            existing_id = None

    if existing_id:
        try:
            merge_violations(existing_id, violation_row, db_path=db_path)
            rec["action"] = "merged"
            rec["violation_id"] = int(existing_id)
        except Exception as exc:  # noqa: BLE001
            rec["action"] = "failed"
            print(f"[run_video] merge failed for track {obs['track_id']} ({exc}).")
            return rec
    else:
        try:
            new_id = insert_violation(violation_row, db_path=db_path)
            rec["action"] = "inserted"
            rec["violation_id"] = int(new_id)
            try:
                insert_evidence(
                    {
                        "violation_id": new_id,
                        "source_type": source_type,
                        "image_path": obs.get("image_path"),
                        "camera_id": camera_id,
                        "timestamp": obs.get("timestamp"),
                        "raw_image_path": obs.get("image_path"),
                    },
                    db_path=db_path,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[run_video] evidence insert failed ({exc}).")
        except Exception as exc:  # noqa: BLE001
            rec["action"] = "failed"
            print(f"[run_video] insert failed for track {obs['track_id']} ({exc}).")
            return rec

    # Package annotated evidence from the track's peak frame.
    try:
        pkg = package_evidence(
            image_path=obs.get("image_path"),
            detections=obs.get("detections", []),
            plate_text=plate_text,
            violation_type=vtype,
            metadata={
                "camera_id": camera_id,
                "source_type": source_type,
                "intersection_name": intersection_name,
                "violation_id": rec["violation_id"],
                "routing_tier": rec["routing_tier"],
                "track_id": obs["track_id"],
            },
        )
        annotated = pkg.get("annotated_path")
        rec["evidence_image_path"] = annotated
        if annotated and rec["violation_id"] is not None:
            try:
                update_violation(rec["violation_id"],
                                 {"evidence_image_path": annotated}, db_path=db_path)
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        print(f"[run_video] evidence packaging failed for track "
              f"{obs['track_id']} ({exc}).")

    return rec


def _render_video_summary(summary):
    """Human-readable summary highlighting the duplicate-collapse ratio."""
    raw = summary["raw_violation_detections"]
    uniq = summary["unique_violations"]
    ratio = (raw / uniq) if uniq else 0.0
    lines = ["=" * 74, "VIDEO PIPELINE SUMMARY", "-" * 74]
    lines.append(f"  Video                  : {summary['video_path']}")
    lines.append(f"  Total frames           : {summary['total_frames']}")
    lines.append(f"  Stride                 : {summary['stride']}  "
                 f"(frames processed: {summary['frames_processed']})")
    lines.append(f"  RAW violation dets     : {raw}  (one per detection per frame)")
    lines.append(f"  UNIQUE violations      : {uniq}  (after cross-frame tracking)")
    lines.append(f"  >>> DUPLICATE COLLAPSE : {raw} raw -> {uniq} unique "
                 f"({ratio:.1f}x, {raw - uniq} duplicates removed)")
    lines.append(f"  DB records inserted    : {summary['db_inserted']}")
    lines.append(f"  DB records merged      : {summary['db_merged']}")
    lines.append(f"  Runtime                : {summary['runtime_sec']} s")
    if summary["annotated_video"]:
        lines.append(f"  Annotated video        : {summary['annotated_video']}")
    if summary["tracks"]:
        lines.append("  Unique violations recorded:")
        for r in summary["tracks"]:
            lines.append(
                f"    T{r['track_id']:<3} {r['violation_type']:<13} "
                f"seen_in={r['frames_seen']:>2} frame(s)  "
                f"det={r['detection_confidence']}  "
                f"overall={r['overall_confidence']}  "
                f"tier={r['routing_tier']:<14} "
                f"action={r['action']} id={r['violation_id']}")
    if summary["errors"]:
        lines.append("  Errors:")
        for e in summary["errors"]:
            lines.append(f"    - {e}")
    lines.append("-" * 74)
    return "\n".join(lines)


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description="Gridlock VIDEO mode: stride-sample frames, track violations "
                    "across frames, and insert cross-frame-deduped records.")
    p.add_argument("--video", default=str(DEFAULT_SAMPLE_CLIP),
                   help="Path to input MP4 (synthesised if missing).")
    p.add_argument("--stride", type=int, default=15,
                   help="Process every Nth frame (default: 15).")
    p.add_argument("--source_type", default="cctv",
                   choices=["cctv", "bodycam", "citizen_app"])
    p.add_argument("--camera_id", default="CAM_VID_01")
    p.add_argument("--lat", type=float, default=12.9759)
    p.add_argument("--lon", type=float, default=77.6050)
    p.add_argument("--intersection", default="MG Road Junction")
    p.add_argument("--db", default=None,
                   help="SQLite DB path (default: data/violations.db).")
    p.add_argument("--save-video", action="store_true",
                   help="Write an annotated output video.")
    return p


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    try:
        video = args.video
        if not Path(video).exists():
            print(f"[run_video] No video at {video}; synthesising a sample clip...")
            video = create_sample_clip(DEFAULT_SAMPLE_CLIP)
        process_video(
            video_path=video,
            stride=args.stride,
            source_type=args.source_type,
            camera_id=args.camera_id,
            lat=args.lat,
            lon=args.lon,
            intersection_name=args.intersection,
            db_path=args.db,
            save_video=args.save_video,
        )
    except Exception as exc:  # noqa: BLE001 - top-level guard; never crash hard
        print(f"[run_video] FATAL: video pipeline crashed unexpectedly: {exc}")
        sys.exit(1)
