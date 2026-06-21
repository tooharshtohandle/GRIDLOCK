"""
violation_detector.py — YOLO11n vehicle/rider/object detection for Gridlock.

Loads a YOLO11n model (the fine-tuned helmet model if available, otherwise the
pretrained COCO model) and runs inference on a single image, returning a clean
list of detection dicts. Works transparently with both the fine-tuned helmet
model and the stock pretrained COCO model.

Public API
----------
resolve_model_path() -> str
    Resolve the best available YOLO weights path.
detect_violations(image_path, model_path=None, confidence_threshold=0.5) -> list[dict]
    Run inference and return detections as
    {class_name, confidence (float), bbox:[x1,y1,x2,y2] (ints), class_id}.

Runnable as both:
    python src/detection/violation_detector.py
    python -m src.detection.violation_detector
"""

import os
import sys
import pathlib

# Make the module importable both as a script and as a package module.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

# Must be set BEFORE ultralytics is imported anywhere.
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

from pathlib import Path

import cv2

# Project root: gridlock/ (this file is at gridlock/src/detection/...)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

# Preferred (fine-tuned helmet model) then fallback (pretrained COCO).
HELMET_MODEL_PATH = MODELS_DIR / "yolo11n_helmet.pt"
PRETRAINED_MODEL_PATH = MODELS_DIR / "pretrained" / "yolo11n.pt"

# Deployed-model preference, best (most honest) first.
#   yolo11n_helmet_clean.pt : the DEPLOYED model. Trained on a LEAK-FREE split
#       (3,723 train images that duplicated val/test were removed) and evaluated
#       on a de-duplicated held-out -> mAP50 0.835 / no-helmet R 0.745. BOTH train
#       and test are clean, so this number is fully defensible end-to-end. This is
#       the metric we report. (scripts/build_clean_dataset.py + build_clean_testset.py)
#   yolo11n_helmet_v2.pt    : earlier recall-tuned model trained WITH the leakage
#       (clean-eval 0.848/0.775 — inflated because training saw test duplicates).
#   yolo11n_helmet.pt       : original 20-epoch fine-tune.
#   yolo26n_helmet_v2.pt    : YOLO26n (smaller/faster edge alt, 5.2 GFLOPs); loses
#       to YOLO11n on the clean split even at identical config.
MODEL_PREFERENCE = [
    MODELS_DIR / "yolo11n_helmet_clean.pt",
    MODELS_DIR / "yolo11n_helmet_v2.pt",
    MODELS_DIR / "yolo11n_helmet.pt",
    MODELS_DIR / "yolo26n_helmet_v2.pt",
    MODELS_DIR / "yolo26n_helmet.pt",
]

# Simple in-process cache so repeated calls don't reload weights from disk.
_MODEL_CACHE = {}


def resolve_model_path():
    """Return the best available YOLO weights path as a string.

    Walks MODEL_PREFERENCE (best measured test-set quality first) and returns the
    first fine-tuned helmet model present; falls back to the pretrained COCO model
    (models/pretrained/yolo11n.pt) when none is available. Raises FileNotFoundError
    only if nothing exists.
    """
    for candidate in MODEL_PREFERENCE:
        if candidate.exists():
            print(f"[violation_detector] Using fine-tuned helmet model: {candidate}")
            return str(candidate)
    if PRETRAINED_MODEL_PATH.exists():
        print(
            f"[violation_detector] Helmet model not found; "
            f"falling back to pretrained COCO model: {PRETRAINED_MODEL_PATH}"
        )
        return str(PRETRAINED_MODEL_PATH)
    raise FileNotFoundError(
        f"No YOLO weights found. Expected one of:\n"
        f"  {HELMET_MODEL_PATH}\n  {PRETRAINED_MODEL_PATH}"
    )


def _load_model(model_path):
    """Load (and cache) a YOLO model from the given weights path."""
    model_path = str(model_path)
    if model_path in _MODEL_CACHE:
        return _MODEL_CACHE[model_path]
    # Import here so YOLO_CONFIG_DIR is guaranteed set first and importing this
    # module stays cheap when only resolve_model_path() is needed.
    from ultralytics import YOLO

    print(f"[violation_detector] Loading YOLO model: {model_path}")
    model = YOLO(model_path)
    _MODEL_CACHE[model_path] = model
    return model


def detect_violations(image_path, model_path=None, confidence_threshold=0.5):
    """Run YOLO inference on a single image and return detections.

    Parameters
    ----------
    image_path : str | pathlib.Path
        Path to the input image.
    model_path : str | None
        Explicit weights path. If None, resolve_model_path() is used.
    confidence_threshold : float
        Minimum confidence to keep a detection (passed to YOLO as `conf`).

    Returns
    -------
    list[dict]
        Each detection is {class_name, confidence (float),
        bbox:[x1,y1,x2,y2] (ints), class_id (int)}. Returns [] on any error
        (errors are printed, never raised) or when nothing is detected.
    """
    image_path = str(image_path)

    if not Path(image_path).exists():
        print(f"[violation_detector] ERROR: image not found: {image_path}")
        return []

    if model_path is None:
        try:
            model_path = resolve_model_path()
        except FileNotFoundError as exc:
            print(f"[violation_detector] ERROR: {exc}")
            return []

    try:
        model = _load_model(model_path)
    except Exception as exc:  # noqa: BLE001 - never crash silently
        print(f"[violation_detector] ERROR loading model: {exc}")
        return []

    try:
        results = model(image_path, conf=confidence_threshold, verbose=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[violation_detector] ERROR during inference: {exc}")
        return []

    detections = []
    try:
        result = results[0]
        names = result.names  # {class_id: class_name}
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            print(f"[violation_detector] No detections above conf={confidence_threshold}.")
            return []

        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                    "class_id": class_id,
                }
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[violation_detector] ERROR parsing results: {exc}")
        return detections

    print(f"[violation_detector] {len(detections)} detection(s) above conf={confidence_threshold}.")
    for d in detections:
        d.setdefault("source", "helmet_model")
    return detections


# COCO weights supply the person/vehicle/traffic-light classes the 4-class helmet
# model lacks — the prerequisite that unlocks 5 of the 6 missing violation types.
COCO_MODEL_PATH = PRETRAINED_MODEL_PATH
COCO_KEEP = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light"}


# Two-wheeler class aliases per source. The helmet model emits the generic
# "bike" box for a two-wheeler; the COCO model emits "motorcycle" (or sometimes
# "bicycle") for the SAME physical vehicle. These are the only cross-source pair
# we de-duplicate — a person/no-helmet/plate box that overlaps a bike is a
# legitimate distinct object and must be left alone.
_HELMET_TWOWHEELER = {"bike"}
_COCO_TWOWHEELER = {"motorcycle", "bicycle"}


def _bbox_iou(a, b):
    """Intersection-over-union of two [x1, y1, x2, y2] boxes (0.0 if disjoint)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _dedup_cross_source_twowheelers(dets, iou_threshold=0.5):
    """Drop duplicate two-wheeler boxes that the two models both produced.

    The helmet model's "bike" box and the COCO "motorcycle"/"bicycle" box for the
    SAME physical two-wheeler describe one vehicle but inflate counts (triple-
    riding, vehicle tallies) when both survive. When such a cross-source pair
    overlaps with IoU > `iou_threshold`, keep exactly one — preferring the COCO
    "motorcycle" box if present, otherwise the higher-confidence box — and drop
    the other. Surviving boxes keep their original `source` tag. ALL non two-
    wheeler detections (person, no-helmet, helmet, number-plate, cars, etc.) pass
    through untouched, even when co-located with a bike.

    Returns (kept_detections, num_removed).
    """
    def _is_helmet_tw(d):
        return d.get("source") == "helmet_model" and d["class_name"] in _HELMET_TWOWHEELER

    def _is_coco_tw(d):
        return d.get("source") == "coco_model" and d["class_name"] in _COCO_TWOWHEELER

    helmet_tw = [d for d in dets if _is_helmet_tw(d)]
    coco_tw = [d for d in dets if _is_coco_tw(d)]
    # Everything that is not a two-wheeler is never a dedup candidate.
    passthrough = [d for d in dets if not _is_helmet_tw(d) and not _is_coco_tw(d)]

    dropped = set()  # ids() of detection dicts we remove
    for hb in helmet_tw:
        if id(hb) in dropped:
            continue
        for cb in coco_tw:
            if id(cb) in dropped:
                continue
            if _bbox_iou(hb["bbox"], cb["bbox"]) <= iou_threshold:
                continue
            # Same physical two-wheeler seen by both models. Prefer the COCO
            # "motorcycle" box; otherwise keep whichever has higher confidence.
            if cb["class_name"] == "motorcycle":
                drop = hb
            elif hb["confidence"] >= cb["confidence"]:
                drop = cb
            else:
                drop = hb
            dropped.add(id(drop))
            if drop is hb:
                break  # this helmet box is gone; move to the next one

    kept = passthrough + [d for d in (helmet_tw + coco_tw) if id(d) not in dropped]
    return kept, len(dropped)


def _infer(model, image, conf, source):
    """Run one model on a path-or-ndarray and return tagged detection dicts."""
    out = []
    try:
        results = model(image, conf=conf, verbose=False)
        result = results[0]
        names = result.names
        boxes = result.boxes
        if boxes is None:
            return out
        for box in boxes:
            cid = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cname = names.get(cid, str(cid)) if isinstance(names, dict) else str(cid)
            out.append({
                "class_name": cname,
                "confidence": float(box.conf[0]),
                "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "class_id": cid,
                "source": source,
            })
    except Exception as exc:  # noqa: BLE001 - never crash the pipeline
        print(f"[violation_detector] {source} inference failed: {exc}")
    return out


def detect_unioned(image, confidence_threshold=0.25, helmet_model_path=None,
                   include_coco=True, coco_classes=COCO_KEEP):
    """Run BOTH the fine-tuned helmet model AND stock COCO YOLO, union the results.

    `image` may be a file path OR a BGR ndarray (so it works in both run_demo
    image mode and run_video frame mode). Each detection carries a `source`
    field ('helmet_model' | 'coco_model'). COCO detections are filtered to the
    traffic-relevant classes (person/vehicles/traffic light) so the helmet
    model's own bike/plate boxes are not duplicated by COCO noise.

    Returns list[{class_name, confidence, bbox, class_id, source}].
    """
    dets = []
    # Helmet model (the deployed fine-tuned detector).
    try:
        hp = helmet_model_path or resolve_model_path()
        dets += _infer(_load_model(hp), image, confidence_threshold, "helmet_model")
    except Exception as exc:  # noqa: BLE001
        print(f"[violation_detector] helmet model union step failed: {exc}")
    # COCO model (person + vehicles + traffic light).
    if include_coco and COCO_MODEL_PATH.exists():
        coco = _infer(_load_model(str(COCO_MODEL_PATH)), image, confidence_threshold, "coco_model")
        if coco_classes:
            coco = [d for d in coco if d["class_name"] in coco_classes]
        dets += coco
    elif include_coco:
        print(f"[violation_detector] COCO weights not found at {COCO_MODEL_PATH}; helmet-only union.")
    # Cross-source NMS: the helmet "bike" box and the COCO "motorcycle"/"bicycle"
    # box for the SAME two-wheeler are otherwise double-counted (inflating triple-
    # riding and vehicle tallies). Collapse each such overlapping pair to one box.
    dets, n_removed = _dedup_cross_source_twowheelers(dets)
    print(f"[violation_detector] cross-source NMS: removed {n_removed} duplicate "
          f"two-wheeler box(es).")
    print(f"[violation_detector] union: {sum(1 for d in dets if d['source']=='helmet_model')} helmet + "
          f"{sum(1 for d in dets if d['source']=='coco_model')} coco detections.")
    return dets


def draw_detections(image_path, detections, output_path):
    """Draw bounding boxes + labels onto the image and save it.

    Returns the output path on success, or None on failure.
    """
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[violation_detector] ERROR: could not read image for drawing: {image_path}")
            return None

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 200, 0), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ytop = max(0, y1 - th - 6)
            cv2.rectangle(image, (x1, ytop), (x1 + tw + 4, ytop + th + 6), (0, 200, 0), -1)
            cv2.putText(
                image,
                label,
                (x1 + 2, ytop + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)
        print(f"[violation_detector] Saved visualization -> {output_path}")
        return str(output_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[violation_detector] ERROR drawing detections: {exc}")
        return None


if __name__ == "__main__":
    # Self-test: detect on the sample traffic image and save a visualization.
    sample = PROJECT_ROOT / "data" / "samples" / "traffic_bus.jpg"
    out_path = PROJECT_ROOT / "data" / "samples" / "_out" / "violation_detector_demo.jpg"

    print("=" * 70)
    print("violation_detector self-test")
    print("=" * 70)
    print(f"Input image : {sample}")

    dets = detect_violations(sample, confidence_threshold=0.5)

    print("-" * 70)
    if not dets:
        print("No detections returned.")
    for i, d in enumerate(dets, 1):
        print(
            f"  [{i}] {d['class_name']:<15} conf={d['confidence']:.3f} "
            f"class_id={d['class_id']} bbox={d['bbox']}"
        )
    print("-" * 70)

    saved = draw_detections(sample, dets, out_path)

    base_ok = len(dets) > 0 and saved is not None and Path(out_path).exists()

    # ------------------------------------------------------------------
    # Adversarial regression: cross-source two-wheeler NMS (audit finding).
    # The SAME physical two-wheeler must NOT be double-counted as a helmet
    # "bike" box AND a COCO "motorcycle"/"bicycle" box.
    # ------------------------------------------------------------------
    print("=" * 70)
    print("regression: cross-source two-wheeler NMS")
    print("=" * 70)
    reg_ok = True

    # Case 1: helmet "bike" + COCO "motorcycle" at the SAME location (IoU~0.9)
    # plus an unrelated person -> exactly ONE two-wheeler survives (the COCO
    # motorcycle, by preference) and the person is untouched.
    bike = {"class_name": "bike", "confidence": 0.80,
            "bbox": [100, 100, 200, 260], "class_id": 0, "source": "helmet_model"}
    moto = {"class_name": "motorcycle", "confidence": 0.55,
            "bbox": [102, 98, 198, 262], "class_id": 3, "source": "coco_model"}
    person = {"class_name": "person", "confidence": 0.90,
              "bbox": [120, 60, 180, 200], "class_id": 0, "source": "coco_model"}
    assert _bbox_iou(bike["bbox"], moto["bbox"]) > 0.85, "fixture IoU too low"
    kept, removed = _dedup_cross_source_twowheelers([bike, moto, person])
    tw = [d for d in kept if d["class_name"] in (_HELMET_TWOWHEELER | _COCO_TWOWHEELER)]
    persons = [d for d in kept if d["class_name"] == "person"]
    case1 = (removed == 1 and len(tw) == 1 and tw[0]["class_name"] == "motorcycle"
             and len(persons) == 1 and persons[0] is person)
    print(f"  case1 (same-loc bike+motorcycle+person): removed={removed} "
          f"two_wheelers_left={len(tw)} ({tw[0]['class_name'] if tw else '-'}) "
          f"persons_left={len(persons)} -> {'OK' if case1 else 'FAIL'}")
    reg_ok &= case1

    # Case 1b: no COCO motorcycle, only a COCO "bicycle" overlapping the helmet
    # "bike" -> keep the higher-confidence box, still exactly one two-wheeler.
    bike2 = {"class_name": "bike", "confidence": 0.88,
             "bbox": [300, 300, 400, 460], "class_id": 0, "source": "helmet_model"}
    bicy = {"class_name": "bicycle", "confidence": 0.40,
            "bbox": [303, 298, 398, 462], "class_id": 1, "source": "coco_model"}
    kept_b, removed_b = _dedup_cross_source_twowheelers([bike2, bicy])
    case1b = (removed_b == 1 and len(kept_b) == 1
              and kept_b[0]["source"] == "helmet_model")
    print(f"  case1b (bike+bicycle, no motorcycle): removed={removed_b} "
          f"left={len(kept_b)} ({kept_b[0]['source'] if kept_b else '-'}) "
          f"-> {'OK' if case1b else 'FAIL'}")
    reg_ok &= case1b

    # Case 2: two WELL-SEPARATED two-wheelers -> both kept, nothing removed.
    far_bike = {"class_name": "bike", "confidence": 0.80,
                "bbox": [10, 10, 90, 120], "class_id": 0, "source": "helmet_model"}
    far_moto = {"class_name": "motorcycle", "confidence": 0.70,
                "bbox": [500, 500, 600, 640], "class_id": 3, "source": "coco_model"}
    kept2, removed2 = _dedup_cross_source_twowheelers([far_bike, far_moto])
    case2 = (removed2 == 0 and len(kept2) == 2)
    print(f"  case2 (well-separated pair): removed={removed2} kept={len(kept2)} "
          f"-> {'OK' if case2 else 'FAIL'}")
    reg_ok &= case2

    # Case 3 (negative-control): a no-helmet box overlapping a bike is a
    # legitimately co-located rider, NOT a duplicate -> never merged.
    nh = {"class_name": "no-helmet", "confidence": 0.91,
          "bbox": [105, 80, 195, 180], "class_id": 2, "source": "helmet_model"}
    kept3, removed3 = _dedup_cross_source_twowheelers([bike, nh])
    case3 = (removed3 == 0 and len(kept3) == 2)
    print(f"  case3 (bike+no-helmet co-located): removed={removed3} kept={len(kept3)} "
          f"-> {'OK' if case3 else 'FAIL'}")
    reg_ok &= case3

    # Case 4 (real image): the audit's actual false-positive image, where the
    # helmet "bike" and a COCO two-wheeler overlap. After the fix the union must
    # still return helmet + coco detections, but with NO surviving cross-source
    # two-wheeler duplicate (no helmet "bike" overlapping a COCO motorcycle/bicycle
    # above the IoU threshold).
    real_img = (PROJECT_ROOT / "data" / "helmet_dataset" / "test" / "images" /
                "33a3162c-55c5-4489-ac3b-19318a9a308d_out0045_jpg.rf."
                "8f911fc2278493e8936f5d5d8d77eddc.jpg")
    case4 = True
    if real_img.exists():
        union = detect_unioned(real_img, confidence_threshold=0.25)
        helmet_n = sum(1 for d in union if d["source"] == "helmet_model")
        coco_n = sum(1 for d in union if d["source"] == "coco_model")
        h_tw = [d for d in union
                if d.get("source") == "helmet_model" and d["class_name"] in _HELMET_TWOWHEELER]
        c_tw = [d for d in union
                if d.get("source") == "coco_model" and d["class_name"] in _COCO_TWOWHEELER]
        dup_left = any(_bbox_iou(h["bbox"], c["bbox"]) > 0.5 for h in h_tw for c in c_tw)
        case4 = (helmet_n > 0 and coco_n > 0 and not dup_left)
        print(f"  case4 (real image): helmet={helmet_n} coco={coco_n} "
              f"cross_source_tw_dup_left={dup_left} -> {'OK' if case4 else 'FAIL'}")
    else:
        print(f"  case4 (real image): SKIPPED — fixture not found at {real_img}")
    reg_ok &= case4

    ok = base_ok and reg_ok
    print("-" * 70)
    print(f"Self-test {'PASSED' if ok else 'FAILED'}: "
          f"{len(dets)} detection(s), visualization saved={saved is not None}, "
          f"regression={'PASS' if reg_ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
