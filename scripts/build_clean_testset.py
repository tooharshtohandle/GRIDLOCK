"""
Build a LEAKAGE-FREE test split and report honest detection metrics.

Adversarial review found the Roboflow v3 export scatters re-encoded duplicate
frames across train/valid/test, so the standard test split overlaps the training
data and inflates mAP/recall. This script:

  1. Computes a 64-bit dHash for every train+valid image (the "seen" pool) and
     every test image.
  2. Flags a test image as LEAKED if its dHash is within `--hamming` (default 5)
     of any train/valid image (a near-duplicate the model may have memorised).
  3. Writes a clean split data/helmet_dataset_clean/test/{images,labels} (symlinks
     to the NON-leaked test images) + data_clean.yaml.
  4. Evaluates the deployed model (resolve_model_path) on BOTH the full and the
     clean test split and prints the honest, deflated numbers.

Run: python scripts/build_clean_testset.py
"""
import os
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DS = ROOT / "data" / "helmet_dataset"
CLEAN = ROOT / "data" / "helmet_dataset_clean"


def dhash(path, size=8):
    """64-bit difference hash; returns a numpy uint8 bit array, or None."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return diff.flatten()


def hashes_for(dirs):
    out = {}
    for d in dirs:
        if not d.exists():
            continue
        for p in list(d.glob("*.jpg")) + list(d.glob("*.png")):
            h = dhash(p)
            if h is not None:
                out[p] = h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamming", type=int, default=5,
                    help="max dHash hamming distance counted as a near-duplicate")
    args = ap.parse_args()

    print("Hashing train+valid (reference pool) ...")
    ref = hashes_for([DS / "train" / "images", DS / "valid" / "images"])
    ref_mat = np.array(list(ref.values()), dtype=bool)
    print(f"  reference images: {len(ref)}")

    print("Hashing test split ...")
    test = hashes_for([DS / "test" / "images"])
    print(f"  test images: {len(test)}")

    clean_imgs, leaked = [], 0
    for p, h in test.items():
        # hamming distance to every reference hash (vectorised)
        dists = np.count_nonzero(ref_mat ^ h, axis=1)
        if dists.min() <= args.hamming:
            leaked += 1
        else:
            clean_imgs.append(p)
    n = len(test)
    print(f"\nLEAKAGE: {leaked}/{n} ({100*leaked/n:.1f}%) test images have a "
          f"near-duplicate (hamming<={args.hamming}) in train/valid.")
    print(f"CLEAN test images (no leak): {len(clean_imgs)} ({100*len(clean_imgs)/n:.1f}%)")

    # Build clean split (symlinks)
    ci = CLEAN / "test" / "images"
    cl = CLEAN / "test" / "labels"
    for d in (ci, cl):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            old.unlink()
    for p in clean_imgs:
        (ci / p.name).symlink_to(p.resolve())
        lbl = DS / "test" / "labels" / (p.stem + ".txt")
        if lbl.exists():
            (cl / (p.stem + ".txt")).symlink_to(lbl.resolve())

    cfg = {
        "path": str(CLEAN),
        "train": str(DS / "train" / "images"),
        "val": str(DS / "valid" / "images"),
        "test": str(ci),
        "nc": 4,
        "names": ["bike", "helmet", "no-helmet", "number-plate"],
    }
    clean_yaml = CLEAN / "data_clean.yaml"
    clean_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote clean split -> {clean_yaml}")

    # Evaluate the deployed model on full vs clean test split
    from ultralytics import YOLO
    from src.detection.violation_detector import resolve_model_path
    mp = resolve_model_path()
    print(f"\nEvaluating deployed model on FULL vs CLEAN test split: {mp}")
    model = YOLO(mp)

    def evl(data_yaml, name):
        r = model.val(data=str(data_yaml), split="test", device=0,
                      project=str(ROOT / "runs"), name=name, exist_ok=True, verbose=False)
        nh = ["bike", "helmet", "no-helmet", "number-plate"].index("no-helmet")
        return float(r.box.map50), float(r.box.map), float(r.box.r[nh])

    full = evl(DS / "data_normalized.yaml", "eval_full")
    clean = evl(clean_yaml, "eval_clean")
    print("\n" + "=" * 64)
    print(f"{'split':10s} {'mAP50':>8s} {'mAP50-95':>10s} {'no-helmet R':>12s}")
    print("-" * 64)
    print(f"{'FULL':10s} {full[0]:8.4f} {full[1]:10.4f} {full[2]:12.4f}   (leakage-inflated)")
    print(f"{'CLEAN':10s} {clean[0]:8.4f} {clean[1]:10.4f} {clean[2]:12.4f}   (honest / leakage-free)")
    print("=" * 64)
    print(f"Inflation: mAP50 +{full[0]-clean[0]:.4f}, no-helmet R +{full[2]-clean[2]:.4f}")


if __name__ == "__main__":
    main()
