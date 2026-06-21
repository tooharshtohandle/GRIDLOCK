"""
Detection-quality & confidence-calibration analysis (feeds dims 1 and 4).

Produces, for the fine-tuned model on the full test split (855 images):
  1. runs/helmet_eval_test/  — ultralytics val() output incl. confusion_matrix.png,
     PR curves and per-class P/R/mAP.
  2. benchmarks/results/detection_confidences.csv — one row per predicted box:
     image, class_name, conf, status (TP/FP)  + every missed GT as status=FN.
  3. benchmarks/results/calibration_summary.json — per-class precision/recall at a
     sweep of confidence thresholds (the real breakpoints for routing tiers) and
     TP/FP/FN counts.
  4. benchmarks/results/detection_failures.json — images with missed no-helmet GT
     (false negatives) and high-rate false-positive images, for targeted analysis.

Run: python scripts/analyze_detection.py
"""
import os
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.violation_detector import resolve_model_path as _resolve_model
MODEL = _resolve_model()  # the currently deployed model (best of v1/v2/yolo26)
DATA_YAML = ROOT / "data" / "helmet_dataset" / "data_normalized.yaml"
TEST_IMG = ROOT / "data" / "helmet_dataset" / "test" / "images"
TEST_LBL = ROOT / "data" / "helmet_dataset" / "test" / "labels"
RESULTS = ROOT / "benchmarks" / "results"
NAMES = ["bike", "helmet", "no-helmet", "number-plate"]


def _iou(a, b):
    """IoU of two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _load_gt(label_path, w, h):
    """Load YOLO-format GT boxes -> list of (class_id, [x1,y1,x2,y2])."""
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = int(float(p[0]))
        cx, cy, bw, bh = (float(p[1]) * w, float(p[2]) * h,
                          float(p[3]) * w, float(p[4]) * h)
        out.append((c, [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    import cv2

    model = YOLO(str(MODEL))

    # ---- 1. Official val on test split (confusion matrix + per-class) ---------
    print("[analyze] Running model.val() on the test split ...")
    metrics = model.val(data=str(DATA_YAML), split="test", device=0,
                        project=str(ROOT / "runs"), name="helmet_eval_test",
                        exist_ok=True, verbose=False, plots=True)
    print("  test mAP50:", round(float(metrics.box.map50), 4),
          "| mAP50-95:", round(float(metrics.box.map), 4))
    per_class = {}
    for i, name in enumerate(NAMES):
        try:
            per_class[name] = {
                "precision": round(float(metrics.box.p[i]), 4),
                "recall": round(float(metrics.box.r[i]), 4),
                "mAP50": round(float(metrics.box.ap50[i]), 4),
            }
        except Exception:
            pass
    print("  per-class:", json.dumps(per_class))

    # ---- 2. Custom TP/FP/FN pass for confidence calibration -------------------
    print("[analyze] Per-detection TP/FP/FN pass (conf>=0.05) ...")
    imgs = sorted(TEST_IMG.glob("*.jpg")) + sorted(TEST_IMG.glob("*.png"))
    rows = []  # (image, class_name, conf, status)
    fn_images = defaultdict(list)   # class_name -> [image stems with a missed GT]
    fp_images = []                  # (image, num_fp)

    for img_path in imgs:
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]
        gts = _load_gt(TEST_LBL / (img_path.stem + ".txt"), w, h)
        gt_used = [False] * len(gts)

        res = model(str(img_path), conf=0.05, iou=0.7, verbose=False)[0]
        n_fp = 0
        preds = []
        for b in res.boxes:
            cls = int(b.cls.item())
            conf = float(b.conf.item())
            xy = b.xyxy[0].tolist()
            preds.append((cls, conf, xy))
        # match high-conf-first
        for cls, conf, xy in sorted(preds, key=lambda x: -x[1]):
            best_j, best_iou = -1, 0.0
            for j, (gc, gb) in enumerate(gts):
                if gc == cls and not gt_used[j]:
                    iou = _iou(xy, gb)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
            if best_iou >= 0.5 and best_j >= 0:
                gt_used[best_j] = True
                status = "TP"
            else:
                status = "FP"
                n_fp += 1
            rows.append((img_path.name, NAMES[cls] if cls < len(NAMES) else str(cls),
                         round(conf, 4), status))
        # unmatched GT -> FN
        for j, (gc, gb) in enumerate(gts):
            if not gt_used[j]:
                cname = NAMES[gc] if gc < len(NAMES) else str(gc)
                rows.append((img_path.name, cname, 0.0, "FN"))
                fn_images[cname].append(img_path.stem)
        if n_fp >= 3:
            fp_images.append((img_path.name, n_fp))

    # write per-detection CSV
    import csv
    csv_path = RESULTS / "detection_confidences.csv"
    with open(csv_path, "w", newline="") as f:
        wri = csv.writer(f)
        wri.writerow(["image", "class_name", "conf", "status"])
        wri.writerows(rows)
    print(f"  wrote {len(rows)} rows -> {csv_path}")

    # ---- 3. Calibration: precision/recall vs confidence threshold -------------
    thresholds = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    calib = {}
    for name in NAMES:
        cls_rows = [r for r in rows if r[1] == name]
        tps = [r[2] for r in cls_rows if r[3] == "TP"]
        fps = [r[2] for r in cls_rows if r[3] == "FP"]
        n_fn = sum(1 for r in cls_rows if r[3] == "FN")
        total_gt = len([r for r in cls_rows if r[3] in ("TP", "FN")])
        sweep = {}
        for t in thresholds:
            tp = sum(1 for c in tps if c >= t)
            fp = sum(1 for c in fps if c >= t)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / total_gt if total_gt else 0.0
            sweep[str(t)] = {"precision": round(prec, 4), "recall": round(rec, 4),
                             "tp": tp, "fp": fp}
        calib[name] = {
            "n_gt": total_gt, "n_fn": n_fn,
            "tp_conf_mean": round(float(np.mean(tps)), 4) if tps else None,
            "tp_conf_p10": round(float(np.percentile(tps, 10)), 4) if tps else None,
            "fp_conf_mean": round(float(np.mean(fps)), 4) if fps else None,
            "fp_conf_p90": round(float(np.percentile(fps, 90)), 4) if fps else None,
            "sweep": sweep,
        }
    (RESULTS / "calibration_summary.json").write_text(json.dumps(
        {"per_class_val": per_class, "calibration": calib}, indent=2))

    # ---- 4. Failure cases -----------------------------------------------------
    failures = {
        "fn_counts": {k: len(v) for k, v in fn_images.items()},
        "no_helmet_fn_examples": fn_images.get("no-helmet", [])[:30],
        "number_plate_fn_examples": fn_images.get("number-plate", [])[:30],
        "high_fp_images": sorted(fp_images, key=lambda x: -x[1])[:30],
    }
    (RESULTS / "detection_failures.json").write_text(json.dumps(failures, indent=2))

    # ---- Console summary ------------------------------------------------------
    print("\n" + "=" * 70)
    print("CALIBRATION (precision @ conf threshold):")
    for name in NAMES:
        sw = calib[name]["sweep"]
        line = "  ".join(f"{t}:P{sw[t]['precision']:.2f}/R{sw[t]['recall']:.2f}"
                         for t in ["0.25", "0.5", "0.7", "0.9"])
        print(f"  {name:14s} GT={calib[name]['n_gt']:4d} FN={calib[name]['n_fn']:3d} | {line}")
    print("\nFalse-negative counts by class:", failures["fn_counts"])
    print("=" * 70)


if __name__ == "__main__":
    main()
