"""
Build a LEAK-FREE training set for an honest end-to-end retrain.

The Roboflow export scatters near-duplicate frames across train/val/test, so the
original model trained on images that also appear in the test split (inflating
metrics). This script removes from TRAIN any image that is a near-duplicate
(dHash hamming <= --hamming) of a val OR test image, so the retrained model can
never memorise an evaluation image. val/test are left untouched and become
genuine held-outs; we evaluate on the de-duplicated CLEAN test split
(data/helmet_dataset_clean, produced by build_clean_testset.py).

Outputs:
  data/helmet_dataset_cleantrain/train/{images,labels}  (symlinks to kept train imgs)
  data/helmet_dataset_cleantrain/data_cleantrain.yaml

Run: python scripts/build_clean_dataset.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data" / "helmet_dataset"
CLEAN_TEST = ROOT / "data" / "helmet_dataset_clean" / "test" / "images"
OUT = ROOT / "data" / "helmet_dataset_cleantrain"


def dhash(path, size=8):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def hashes(d):
    out = {}
    for p in list(d.glob("*.jpg")) + list(d.glob("*.png")):
        h = dhash(p)
        if h is not None:
            out[p] = h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamming", type=int, default=5)
    args = ap.parse_args()

    print("Hashing val + test (the eval pool train must not duplicate) ...")
    ref = hashes(DS / "valid" / "images")
    ref.update(hashes(DS / "test" / "images"))
    ref_mat = np.array(list(ref.values()), dtype=bool)
    print(f"  eval reference images: {len(ref)}")

    print("Hashing train + screening for leakage ...")
    kept, removed = [], 0
    train_imgs = list((DS / "train" / "images").glob("*.jpg")) + \
        list((DS / "train" / "images").glob("*.png"))
    for p in train_imgs:
        h = dhash(p)
        if h is None:
            continue
        if np.count_nonzero(ref_mat ^ h, axis=1).min() <= args.hamming:
            removed += 1
        else:
            kept.append(p)
    n = len(train_imgs)
    print(f"\nTRAIN leakage: removed {removed}/{n} ({100*removed/n:.1f}%) images "
          f"that duplicate a val/test image.")
    print(f"CLEAN train images: {len(kept)}")

    # Build symlinked clean-train split
    ci, cl = OUT / "train" / "images", OUT / "train" / "labels"
    for d in (ci, cl):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.iterdir():
            old.unlink()
    for p in kept:
        (ci / p.name).symlink_to(p.resolve())
        lbl = DS / "train" / "labels" / (p.stem + ".txt")
        if lbl.exists():
            (cl / (p.stem + ".txt")).symlink_to(lbl.resolve())

    # Evaluate on the de-duplicated clean test split if present, else the raw test.
    test_path = CLEAN_TEST if CLEAN_TEST.exists() else DS / "test" / "images"
    cfg = {
        "path": str(OUT),
        "train": str(ci),
        "val": str(DS / "valid" / "images"),
        "test": str(test_path),
        "nc": 4,
        "names": ["bike", "helmet", "no-helmet", "number-plate"],
    }
    yml = OUT / "data_cleantrain.yaml"
    yml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"\nWrote {yml}")
    print(f"  train -> {len(kept)} leak-free images")
    print(f"  test  -> {test_path}  (the honest held-out)")


if __name__ == "__main__":
    main()
