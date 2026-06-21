"""
run_demo.py — End-to-end pipeline integration for the Gridlock system.

This is the glue that wires every Gridlock component into a single,
image-to-database flow so the dashboard (and a CLI operator) can run one
violation through the entire stack:

    1. Weather classification          (preprocessing.weather_classifier)
    2. Condition-adaptive enhancement   (preprocessing.adaptive_enhance)
    3. YOLO detection                   (detection.violation_detector)
    4. Violation derivation             (helmet model classes OR COCO fallback)
    5. License-plate OCR                 (detection.ocr_reader)
    6. Confidence fusion + tier routing  (enforcement.confidence_router)
    7. Multi-source dedup / merge        (enforcement.dedup_engine)
    8. Evidence packaging                (enforcement.evidence_packager)
    9. Persistence + linked evidence     (analytics.db_manager)

The pipeline is defensive at every step: any single failure degrades to a
sensible default and is reported in the printed summary rather than crashing.

Public API (relied upon by the dashboard):
    run_pipeline(image_path, source_type="cctv", camera_id="CAM_01",
                 lat=12.9716, lon=77.5946, db_path=None,
                 intersection_name=None) -> summary dict

CLI:
    python demo/run_demo.py --image data/samples/traffic_bus.jpg \
        --source_type cctv --camera_id CAM_MG_01 \
        --lat 12.9759 --lon 77.6050 --intersection "MG Road Junction"
"""

import os
import sys
import pathlib

# Make this module runnable both as "python demo/run_demo.py" and as
# "python -m demo.run_demo" by ensuring the project root is importable BEFORE
# importing any sibling src modules.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# Must be set BEFORE ultralytics is imported anywhere downstream.
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import argparse
from datetime import datetime
from pathlib import Path

import cv2

from src.preprocessing.weather_classifier import classify_weather
from src.preprocessing.adaptive_enhance import enhance_image
from src.detection.violation_detector import (
    detect_violations, detect_unioned, resolve_model_path)
from src.detection.registry import FrameContext, run_detectors, load_builtin_detectors
from src.detection.camera_config import load_camera_config
from src.detection.ocr_reader import read_plate
from src.enforcement.confidence_router import (
    compute_overall_confidence,
    route_violation,
)
from src.enforcement.dedup_engine import find_duplicate, merge_violations
from src.enforcement.evidence_packager import package_evidence
from src.analytics import db_manager
from src.analytics.db_manager import (
    DEFAULT_DB,
    init_db,
    insert_violation,
    insert_evidence,
    update_violation,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Class-name -> violation mapping
# ---------------------------------------------------------------------------
# Fine-tuned helmet model class names (and common variants) that indicate a
# helmet violation. Matching is done on a lower-cased, space/underscore-folded
# form of the detected class name.
HELMET_VIOLATION_KEYWORDS = (
    "no helmet", "nohelmet", "without helmet", "withouthelmet",
    "no_helmet", "without_helmet", "rider_no_helmet", "head",
)
# Class names that indicate a license-plate box we can crop and OCR.
PLATE_KEYWORDS = (
    "plate", "number plate", "numberplate", "number_plate",
    "license", "licence", "license_plate", "licenceplate",
)
# COCO class names that imply a "rider" / two-wheeler scene we can fall back to.
COCO_RIDER_CLASSES = ("motorcycle", "motorbike", "bicycle")
COCO_PERSON_CLASSES = ("person",)


def _norm(name):
    """Lower-case and fold separators so class names compare leniently."""
    return str(name or "").strip().lower().replace("-", " ").replace("_", " ")


def _is_plate(class_name):
    """True if a detection's class name looks like a license plate."""
    n = _norm(class_name)
    return any(kw in n for kw in PLATE_KEYWORDS)


def _is_helmet_violation(class_name):
    """True if a class name explicitly denotes a no-helmet violation."""
    n = _norm(class_name)
    # Treat "no helmet" style first; do NOT match a bare "helmet" (compliant).
    return any(kw.replace("_", " ") in n for kw in HELMET_VIOLATION_KEYWORDS)


def _is_coco_rider(class_name):
    """True for COCO two-wheeler classes used by the fallback path."""
    return _norm(class_name) in COCO_RIDER_CLASSES


def _is_coco_person(class_name):
    """True for the COCO person class used by the fallback path."""
    return _norm(class_name) in COCO_PERSON_CLASSES


def _crop_bbox(image_path, bbox):
    """Return a BGR crop for a [x1,y1,x2,y2] bbox, or None on failure."""
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox[:4])
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            return None
        return img[y1:y2, x1:x2].copy()
    except Exception as exc:  # noqa: BLE001 - never crash on a bad crop
        print(f"[run_demo] WARNING: plate crop failed ({exc}).")
        return None


def _derive_violations(detections, helmet_model_active=False):
    """Translate raw YOLO detections into structured violation candidates.

    Handles BOTH the fine-tuned helmet model (explicit "No Helmet" style classes
    and rider counting for triple-riding) AND the stock COCO model (person /
    motorcycle), where no purpose-built helmet model exists yet.

    Returns a tuple (violations, is_fallback) where:
        violations  : list of dicts {violation_type, detection_confidence,
                       trigger_class, bbox, note}
        is_fallback : True when the violations were synthesised from generic
                      COCO classes rather than a real helmet model.
    """
    violations = []

    # --- Path A: explicit helmet-violation classes (fine-tuned model) -------
    helmet_dets = [d for d in detections if _is_helmet_violation(d.get("class_name"))]
    for d in helmet_dets:
        violations.append({
            "violation_type": "helmet",
            "detection_confidence": float(d.get("confidence", 0.0)),
            "trigger_class": d.get("class_name"),
            "bbox": d.get("bbox"),
            "note": "no-helmet class detected",
        })

    # --- Triple-riding heuristic: many persons clustered on/near a bike -----
    person_dets = [d for d in detections if _is_coco_person(d.get("class_name"))]
    rider_dets = [d for d in detections if _is_coco_rider(d.get("class_name"))]
    if rider_dets and len(person_dets) >= 3:
        # Confidence: blend the strongest rider + person signals.
        best_person = max(person_dets, key=lambda d: d.get("confidence", 0.0))
        best_bike = max(rider_dets, key=lambda d: d.get("confidence", 0.0))
        conf = round(
            0.5 * float(best_bike.get("confidence", 0.0))
            + 0.5 * float(best_person.get("confidence", 0.0)),
            4,
        )
        violations.append({
            "violation_type": "triple_riding",
            "detection_confidence": conf,
            "trigger_class": f"{len(person_dets)} persons + motorcycle",
            "bbox": best_bike.get("bbox"),
            "note": f"{len(person_dets)} riders detected on a two-wheeler",
        })

    if violations:
        return violations, False

    # When the purpose-built helmet model is active, the absence of a "no-helmet"
    # detection means the scene is genuinely compliant (rider wearing a helmet, or
    # no rider present). That is a correct "no violation" outcome — we must NOT
    # synthesise a fake one. The COCO fallback below only applies when running the
    # generic COCO model, which has no helmet classes of its own.
    if helmet_model_active:
        return [], False

    # --- Path B (fallback, COCO model only): no helmet classes available, so ----
    # synthesise ONE demonstrative helmet violation from a detected motorcycle
    # (preferred) or person, purely so the end-to-end demo still produces a record.
    fallback_source = None
    if rider_dets:
        fallback_source = max(rider_dets, key=lambda d: d.get("confidence", 0.0))
    elif person_dets:
        fallback_source = max(person_dets, key=lambda d: d.get("confidence", 0.0))

    if fallback_source is not None:
        violations.append({
            "violation_type": "helmet",
            "detection_confidence": float(fallback_source.get("confidence", 0.0)),
            "trigger_class": fallback_source.get("class_name"),
            "bbox": fallback_source.get("bbox"),
            "note": ("DEMO FALLBACK: running the generic COCO model (no helmet "
                     "classes); synthesised a helmet violation from a COCO "
                     f"'{fallback_source.get('class_name')}' detection."),
        })
        return violations, True

    return [], False


def _find_plate(detections, image_path):
    """Locate a plate box, OCR it, and return (plate_text, plate_conf, info, source).

    `source` is the OCR engine that produced the read ('easyocr'|'paddleocr'|
    'qwen-vl'|'none'|None) — the routing guard uses it to forbid auto-challan on
    an unverified VLM read. If no plate-class detection exists (e.g. the COCO
    model has no plate class), returns (None, 0.0, note, None).
    """
    plate_dets = [d for d in detections if _is_plate(d.get("class_name"))]
    if not plate_dets:
        return None, 0.0, "no plate box detected", None, False

    best = max(plate_dets, key=lambda d: d.get("confidence", 0.0))
    crop = _crop_bbox(image_path, best.get("bbox"))
    if crop is None:
        return None, 0.0, "plate box found but crop failed", None, False

    try:
        ocr = read_plate(crop)
    except Exception as exc:  # noqa: BLE001 - OCR must not crash the pipeline
        print(f"[run_demo] WARNING: OCR failed ({exc}).")
        return None, 0.0, f"OCR error: {exc}", None, False

    text = ocr.get("text") or None
    conf = float(ocr.get("confidence", 0.0))
    valid = bool(ocr.get("is_valid_indian_plate"))
    note = "valid Indian plate" if valid else "plate read"
    return text, conf, note, ocr.get("source"), valid


def _make_plate_lookup(image_path):
    """Return a callable bbox -> (text, conf, source, is_valid) using the OCR cascade.

    Detectors call ctx.plate_lookup(plate_bbox) to attach a plate to a violation,
    so each violation gets the plate nearest IT (not one frame-global plate).
    """
    def _lookup(bbox):
        try:
            crop = _crop_bbox(image_path, bbox)
            if crop is None:
                return (None, 0.0, None, False)
            ocr = read_plate(crop)
            return (ocr.get("text") or None, float(ocr.get("confidence", 0.0)),
                    ocr.get("source"), bool(ocr.get("is_valid_indian_plate")))
        except Exception:  # noqa: BLE001
            return (None, 0.0, None, False)
    return _lookup


def run_pipeline(
    image_path,
    source_type="cctv",
    camera_id="CAM_01",
    lat=12.9716,
    lon=77.5946,
    db_path=None,
    intersection_name=None,
):
    """Run one image end-to-end through the Gridlock pipeline.

    Args:
        image_path: path to the input image.
        source_type: one of "cctv", "bodycam", "citizen_app".
        camera_id: identifier for the capturing device.
        lat, lon: capture location (decimal degrees).
        db_path: SQLite database path; None -> db_manager.DEFAULT_DB.
        intersection_name: human-readable junction name (optional).

    Returns:
        dict summarising the run: weather, enhancement method, detection count,
        derived violations (with overall confidence + routing tier), plate text,
        and whether each violation was inserted or merged. Never raises.
    """
    db_path = db_path or DEFAULT_DB
    image_path = str(image_path)
    timestamp = datetime.now().isoformat(timespec="seconds")

    summary = {
        "image_path": image_path,
        "source_type": source_type,
        "camera_id": camera_id,
        "latitude": lat,
        "longitude": lon,
        "intersection_name": intersection_name,
        "timestamp": timestamp,
        "weather_condition": None,
        "preprocessing_applied": None,
        "num_detections": 0,
        "plate_number": None,
        "plate_confidence": 0.0,
        "is_fallback": False,
        "violations": [],   # one entry per recorded violation
        "errors": [],
    }

    print("=" * 74)
    print(f"GRIDLOCK PIPELINE  |  {image_path}")
    print("=" * 74)

    if not Path(image_path).exists():
        msg = f"input image not found: {image_path}"
        print(f"[run_demo] ERROR: {msg}")
        summary["errors"].append(msg)
        return summary

    # Ensure the schema exists before any insert/dedup query.
    try:
        init_db(db_path)
    except Exception as exc:  # noqa: BLE001
        summary["errors"].append(f"init_db failed: {exc}")
        print(f"[run_demo] ERROR: init_db failed ({exc}).")

    # ---- Step 1: weather classification ------------------------------------
    try:
        weather = classify_weather(image_path)
        condition = weather.get("condition", "Clear")
        summary["weather_condition"] = condition
        print(f"[1/9] Weather: {condition} "
              f"(brightness={weather.get('brightness')}, "
              f"contrast={weather.get('contrast')}, "
              f"conf={weather.get('confidence')})")
    except Exception as exc:  # noqa: BLE001
        condition = "Clear"
        summary["weather_condition"] = condition
        summary["errors"].append(f"weather classification failed: {exc}")
        print(f"[1/9] Weather: classification failed ({exc}); assuming Clear.")

    # ---- Step 2: condition-adaptive enhancement ----------------------------
    # Use the enhanced image for detection. We persist it to a temp path because
    # detect_violations() and read_plate() take a file path / image; YOLO is
    # happiest with a real file, so write the enhanced frame out once.
    detect_target = image_path
    try:
        enhanced_img, applied_method = enhance_image(image_path, condition=condition)
        summary["preprocessing_applied"] = applied_method
        if applied_method != "none" and enhanced_img is not None and enhanced_img.size > 9:
            tmp_dir = PROJECT_ROOT / "data" / "_pipeline_tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            enhanced_path = tmp_dir / f"enhanced_{Path(image_path).stem}.jpg"
            if cv2.imwrite(str(enhanced_path), enhanced_img):
                detect_target = str(enhanced_path)
        print(f"[2/9] Enhancement: {applied_method} "
              f"(detection runs on {'enhanced' if detect_target != image_path else 'original'} image)")
    except Exception as exc:  # noqa: BLE001
        summary["preprocessing_applied"] = "none"
        summary["errors"].append(f"enhancement failed: {exc}")
        print(f"[2/9] Enhancement failed ({exc}); using original image.")

    # ---- Step 3: detection (UNION of fine-tuned helmet model + COCO classes) -
    detections = []
    try:
        detections = detect_unioned(detect_target, confidence_threshold=0.25)
        summary["num_detections"] = len(detections)
        n_h = sum(1 for d in detections if d.get("source") == "helmet_model")
        n_c = len(detections) - n_h
        print(f"[3/9] Detection (union): {len(detections)} object(s) "
              f"({n_h} helmet-model + {n_c} COCO).")
    except Exception as exc:  # noqa: BLE001
        summary["errors"].append(f"detection failed: {exc}")
        print(f"[3/9] Detection failed ({exc}).")

    # ---- Step 4: run the SINGLE-FRAME violation detectors via the registry --
    load_builtin_detectors()
    try:
        frame_img = cv2.imread(image_path)
    except Exception:  # noqa: BLE001
        frame_img = None
    ctx = FrameContext(
        detections=detections, timestamp=timestamp, frame=frame_img,
        image_path=image_path, plate_lookup=_make_plate_lookup(image_path),
        camera_config=load_camera_config(camera_id), tracks=None, fps=1.0)
    candidates = run_detectors(ctx, video=False)   # helmet, triple_riding, seatbelt
    summary["is_fallback"] = any(getattr(c, "vlm_lead_only", False) for c in candidates)
    if not candidates:
        print("[4/9] Violations: none derived.")
        print("=" * 74)
        print(_render_summary(summary))
        return summary
    print(f"[4/9] Candidates: {len(candidates)}")
    for c in candidates:
        print(f"        - {c.violation_type:<18} strength={c.evidence_strength:.2f} "
              f"mech={c.mechanism} lead_only={c.vlm_lead_only} cannot_tell={c.cannot_tell}")

    # ---- Steps 5-9: route, dedup, evidence, persist each candidate ----------
    for idx, c in enumerate(candidates, start=1):
        v = {"violation_type": c.violation_type,
             "detection_confidence": c.evidence_strength,
             "trigger_class": c.mechanism, "bbox": c.bbox, "note": c.note}
        record = _process_one_violation(
            v=v,
            plate_text=c.plate_text, plate_conf=c.plate_confidence,
            plate_source=c.plate_source, plate_valid=c.plate_valid,
            detections=detections, image_path=image_path,
            source_type=source_type, camera_id=camera_id, lat=lat, lon=lon,
            intersection_name=intersection_name, timestamp=timestamp,
            condition=summary["weather_condition"],
            preprocessing=summary["preprocessing_applied"],
            is_fallback=c.vlm_lead_only, db_path=db_path, seq=idx,
            vlm_lead_only=c.vlm_lead_only, cannot_tell=c.cannot_tell,
        )
        summary["violations"].append(record)
        if record.get("plate_number") and not summary.get("plate_number"):
            summary["plate_number"] = record["plate_number"]
            summary["plate_confidence"] = record["plate_confidence"]

    print("=" * 74)
    print(_render_summary(summary))
    return summary


# A plate is trustworthy enough to AUTO-challan only if it was read by a classical
# OCR engine (not the hallucination-prone VLM) at sufficient confidence.
TRUSTED_PLATE_SOURCES = ("easyocr", "paddleocr")
TRUSTED_PLATE_MIN_CONF = 0.50


def _process_one_violation(
    v, plate_text, plate_conf, detections, image_path, source_type,
    camera_id, lat, lon, intersection_name, timestamp, condition,
    preprocessing, is_fallback, db_path, seq, plate_source=None, plate_valid=False,
    vlm_lead_only=False, cannot_tell=False,
):
    """Route, dedup/insert, package evidence and persist ONE violation.

    vlm_lead_only: VLM/heuristic-derived -> capped at human_review (never auto).
    cannot_tell:   detector abstained -> analytics_only.
    Returns a per-violation record dict for the summary. Never raises.
    """
    vtype = v["violation_type"]
    det_conf = float(v.get("detection_confidence", 0.0))

    record = {
        "violation_type": vtype,
        "detection_confidence": round(det_conf, 4),
        "plate_number": plate_text,
        "plate_confidence": round(float(plate_conf), 4),
        "overall_confidence": None,
        "routing_tier": None,
        "auto_action": None,
        "action": None,          # "inserted" | "merged" | "failed"
        "violation_id": None,
        "evidence_image_path": None,
        "is_fallback": is_fallback,
        "note": v.get("note"),
    }

    # ---- Step 6: confidence fusion + routing -------------------------------
    try:
        overall = compute_overall_confidence(det_conf, plate_conf, vtype)
        routing = route_violation(overall, vtype)
        tier, auto = routing["tier"], routing["auto_action"]

        # Detector-level enforcement signals (registry): a VLM/heuristic lead can
        # never auto-challan, and an explicit abstention is analytics-only.
        if cannot_tell:
            tier, auto = "analytics_only", False
            print(f"[6/9][v{seq}] {vtype}: detector abstained (cannot_tell) -> analytics_only")
        elif vlm_lead_only and tier == "auto_challan":
            tier, auto = "human_review", False
            print(f"[6/9][v{seq}] {vtype}: VLM/heuristic lead -> capped at human_review")

        # ENFORCEMENT GUARD (post-adversarial-review): never AUTO-challan without a
        # verified plate from a trusted classical OCR engine. A challan must name a
        # vehicle, and a VLM-recovered or low-confidence plate can be a plausible
        # hallucination — fining the wrong citizen. Such cases are demoted to human
        # review rather than auto-issued.
        plate_trusted = (
            bool(plate_text)
            and plate_valid
            and plate_source in TRUSTED_PLATE_SOURCES
            and float(plate_conf) >= TRUSTED_PLATE_MIN_CONF
        )
        if tier == "auto_challan" and not plate_trusted:
            if not plate_text:
                reason = "no plate read"
            elif not plate_valid:
                reason = f"plate '{plate_text}' is not a valid Indian-format plate"
            elif plate_source not in TRUSTED_PLATE_SOURCES:
                reason = f"plate from '{plate_source}' (unverified) not trusted for auto-challan"
            else:
                reason = f"plate confidence {float(plate_conf):.2f} below auto bar"
            tier, auto = "human_review", False
            print(f"[6/9][v{seq}] {vtype}: auto-challan DEMOTED to human_review "
                  f"({reason})")

        record["overall_confidence"] = overall
        record["routing_tier"] = tier
        record["auto_action"] = auto
        print(f"[6/9][v{seq}] {vtype}: overall={overall:.4f} -> "
              f"tier={tier} (auto={auto})")
    except Exception as exc:  # noqa: BLE001
        overall = 0.0
        record["overall_confidence"] = overall
        record["routing_tier"] = "analytics_only"
        record["note"] = f"{record['note']} | routing failed: {exc}"
        print(f"[6/9][v{seq}] routing failed ({exc}); defaulting to analytics_only.")

    # Build the canonical violation row used by dedup / insert.
    violation_row = {
        "plate_number": plate_text,
        "plate_confidence": round(float(plate_conf), 4),
        "violation_type": vtype,
        "detection_confidence": round(det_conf, 4),
        "overall_confidence": record["overall_confidence"],
        "routing_tier": record["routing_tier"],
        "source_type": source_type,
        "camera_id": camera_id,
        "latitude": lat,
        "longitude": lon,
        "intersection_name": intersection_name,
        "timestamp": timestamp,
        "weather_condition": condition,
        "preprocessing_applied": preprocessing,
        "evidence_image_path": None,
        "merged_with": None,
        "status": "pending",
    }

    # ---- Step 7: dedup -> merge OR insert ----------------------------------
    existing_id = None
    if plate_text:  # dedup is plate-keyed; skip when we have no plate
        try:
            existing_id = find_duplicate(violation_row, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            existing_id = None
            print(f"[7/9][v{seq}] dedup search failed ({exc}); treating as new.")

    if existing_id:
        try:
            merge_violations(existing_id, violation_row, db_path=db_path)
            record["action"] = "merged"
            record["violation_id"] = int(existing_id)
            print(f"[7/9][v{seq}] MERGED into existing violation id={existing_id}.")
        except Exception as exc:  # noqa: BLE001
            record["action"] = "failed"
            record["note"] = f"{record['note']} | merge failed: {exc}"
            print(f"[7/9][v{seq}] merge failed ({exc}).")
            return record
    else:
        try:
            new_id = insert_violation(violation_row, db_path=db_path)
            record["action"] = "inserted"
            record["violation_id"] = int(new_id)
            print(f"[7/9][v{seq}] INSERTED new violation id={new_id}.")

            # Linked evidence row for the freshly-inserted violation.
            try:
                insert_evidence(
                    {
                        "violation_id": new_id,
                        "source_type": source_type,
                        "image_path": image_path,
                        "camera_id": camera_id,
                        "timestamp": timestamp,
                        "raw_image_path": image_path,
                    },
                    db_path=db_path,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[7/9][v{seq}] WARNING: evidence insert failed ({exc}).")
        except Exception as exc:  # noqa: BLE001
            record["action"] = "failed"
            record["note"] = f"{record['note']} | insert failed: {exc}"
            print(f"[7/9][v{seq}] insert failed ({exc}).")
            return record

    # ---- Step 8: package annotated evidence + store its path ---------------
    try:
        pkg = package_evidence(
            image_path=image_path,
            detections=detections,
            plate_text=plate_text,
            violation_type=vtype,
            metadata={
                "camera_id": camera_id,
                "source_type": source_type,
                "intersection_name": intersection_name,
                "violation_id": record["violation_id"],
                "routing_tier": record["routing_tier"],
            },
        )
        annotated = pkg.get("annotated_path")
        record["evidence_image_path"] = annotated
        if annotated and record["violation_id"] is not None:
            try:
                update_violation(
                    record["violation_id"],
                    {"evidence_image_path": annotated},
                    db_path=db_path,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[8/9][v{seq}] WARNING: could not store evidence path ({exc}).")
        print(f"[8/9][v{seq}] Evidence: {annotated} "
              f"({pkg.get('boxes_drawn', 0)} box(es)).")
    except Exception as exc:  # noqa: BLE001
        print(f"[8/9][v{seq}] evidence packaging failed ({exc}).")

    return record


def _render_summary(summary):
    """Build a clean, human-readable multi-line summary string (step 9)."""
    lines = []
    lines.append("PIPELINE SUMMARY")
    lines.append("-" * 74)
    lines.append(f"  Image            : {summary['image_path']}")
    lines.append(f"  Source / camera  : {summary['source_type']} / {summary['camera_id']}")
    loc = f"{summary['latitude']}, {summary['longitude']}"
    if summary.get("intersection_name"):
        loc += f"  ({summary['intersection_name']})"
    lines.append(f"  Location         : {loc}")
    lines.append(f"  Weather          : {summary['weather_condition']}")
    lines.append(f"  Preprocessing    : {summary['preprocessing_applied']}")
    lines.append(f"  Detections       : {summary['num_detections']}")
    plate = summary.get("plate_number")
    lines.append(f"  Plate            : {plate if plate else 'N/A'} "
                 f"(conf={summary.get('plate_confidence', 0.0):.3f})")
    if summary.get("is_fallback"):
        lines.append("  NOTE             : DEMO FALLBACK — violation synthesised from "
                     "generic COCO classes (no fine-tuned helmet model yet).")

    if not summary["violations"]:
        lines.append("  Violations       : none recorded")
    else:
        lines.append(f"  Violations       : {len(summary['violations'])} recorded")
        for i, v in enumerate(summary["violations"], 1):
            lines.append(
                f"    [{i}] {v['violation_type']:<13} "
                f"overall={v['overall_confidence']} "
                f"tier={v['routing_tier']:<14} "
                f"action={v['action']} "
                f"id={v['violation_id']}"
            )
            if v.get("evidence_image_path"):
                lines.append(f"        evidence -> {v['evidence_image_path']}")

    if summary.get("errors"):
        lines.append("  Errors           :")
        for e in summary["errors"]:
            lines.append(f"    - {e}")
    lines.append("-" * 74)
    return "\n".join(lines)


def _build_arg_parser():
    """Construct the argparse CLI for the demo pipeline."""
    parser = argparse.ArgumentParser(
        description="Gridlock end-to-end traffic-violation pipeline demo.",
    )
    parser.add_argument("--image", required=True,
                        help="Path to the input image.")
    parser.add_argument("--source_type", default="cctv",
                        choices=["cctv", "bodycam", "citizen_app"],
                        help="Source channel of the capture (default: cctv).")
    parser.add_argument("--camera_id", default="CAM_01",
                        help="Capturing device id (default: CAM_01).")
    parser.add_argument("--lat", type=float, default=12.9716,
                        help="Capture latitude (default: 12.9716).")
    parser.add_argument("--lon", type=float, default=77.5946,
                        help="Capture longitude (default: 77.5946).")
    parser.add_argument("--intersection", default=None,
                        help="Intersection / junction name (optional).")
    parser.add_argument("--db", default=None,
                        help="SQLite DB path (default: data/violations.db).")
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    try:
        run_pipeline(
            image_path=args.image,
            source_type=args.source_type,
            camera_id=args.camera_id,
            lat=args.lat,
            lon=args.lon,
            db_path=args.db,
            intersection_name=args.intersection,
        )
    except Exception as exc:  # noqa: BLE001 - top-level guard; never crash hard
        print(f"[run_demo] FATAL: pipeline crashed unexpectedly: {exc}")
        sys.exit(1)
