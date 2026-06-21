"""
Fine-tune YOLO11n on the helmet/number-plate dataset (Prompt 1.4).

Managed by the main orchestrator (not the build workflow) because it owns the GPU
and needs monitoring. Auto-discovers the dataset's data.yaml, normalizes the common
Roboflow path quirks, fine-tunes from the pretrained YOLO11n, copies the best weights
to models/yolo11n_helmet.pt, prints final metrics, and saves a few annotated
validation predictions.

Usage:
  python scripts/finetune_helmet.py                     # auto-discover + default epochs
  python scripts/finetune_helmet.py --epochs 20 --batch 32
  python scripts/finetune_helmet.py --data path/to/data.yaml --max-images 6000
"""
import os
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = ROOT / "models" / "pretrained" / "yolo11n.pt"
OUT_WEIGHTS = ROOT / "models" / "yolo11n_helmet.pt"


def discover_data_yaml(explicit: str | None) -> Path | None:
    """Find the dataset data.yaml, preferring an explicit path."""
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        print(f"  [warn] --data {explicit} not found, falling back to auto-discovery")
    candidates = [
        ROOT / "data" / "helmet_dataset" / "data.yaml",
    ]
    candidates += sorted((ROOT / "data" / "helmet_dataset").rglob("data.yaml"))
    candidates += sorted((ROOT / "data").rglob("data.yaml"))
    seen = set()
    for c in candidates:
        if c.exists() and c not in seen:
            seen.add(c)
            return c
    return None


def normalize_yaml(data_yaml: Path) -> Path:
    """
    Ensure the data.yaml resolves correctly: set an absolute `path` to the dataset
    root and point train/val/test at existing image dirs. Roboflow exports often use
    `../train/images` relative paths that break when run from the project root.
    Writes a normalized copy next to the original and returns it.
    """
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f) or {}

    ds_root = data_yaml.parent

    def resolve_split(key_val):
        if not key_val:
            return None
        # strip leading ../ and ./
        rel = str(key_val).replace("\\", "/")
        for cand in [
            ds_root / rel,
            ds_root / rel.lstrip("./").lstrip("../"),
            ds_root / Path(rel).name,
        ]:
            if cand.exists():
                return cand
        # common layouts
        for guess in [ds_root / "train" / "images", ds_root / "valid" / "images",
                      ds_root / "test" / "images", ds_root / "images"]:
            if guess.exists():
                return guess
        return None

    train = resolve_split(cfg.get("train")) or (ds_root / "train" / "images")
    val = resolve_split(cfg.get("val")) or resolve_split(cfg.get("valid")) or train
    test = resolve_split(cfg.get("test"))

    cfg["path"] = str(ds_root)
    cfg["train"] = str(train)
    cfg["val"] = str(val)
    if test:
        cfg["test"] = str(test)

    out = ds_root / "data_normalized.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    names = cfg.get("names")
    n_train = len(list(Path(train).glob("*"))) if Path(train).exists() else 0
    n_val = len(list(Path(val).glob("*"))) if Path(val).exists() else 0
    print(f"  dataset root : {ds_root}")
    print(f"  classes      : {names}")
    print(f"  train images : {n_train}   val images : {n_val}")
    print(f"  normalized yaml -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to data.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-images", type=int, default=0,
                    help="optional cap: subsample train set to this many images for speed (0 = use all)")
    ap.add_argument("--name", default="helmet_finetune")
    args = ap.parse_args()

    print("=" * 60)
    print("Gridlock — YOLO11n helmet fine-tune")
    print("=" * 60)

    data_yaml = discover_data_yaml(args.data)
    if data_yaml is None:
        print("ERROR: could not find a helmet data.yaml under data/. "
              "Has the dataset finished downloading?")
        return 1
    print(f"Using data.yaml: {data_yaml}")
    norm_yaml = normalize_yaml(data_yaml)

    if not PRETRAINED.exists():
        print(f"ERROR: pretrained weights missing at {PRETRAINED}")
        return 1

    from ultralytics import YOLO

    model = YOLO(str(PRETRAINED))
    print(f"\nTraining: epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} device={args.device}")
    results = model.train(
        data=str(norm_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        patience=10,
        verbose=True,
    )

    # Locate best.pt
    save_dir = Path(getattr(results, "save_dir", ROOT / "runs" / args.name))
    best = save_dir / "weights" / "best.pt"
    if best.exists():
        OUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, OUT_WEIGHTS)
        print(f"\nBest weights copied -> {OUT_WEIGHTS}")
    else:
        print(f"[warn] best.pt not found at {best}")

    # Final metrics
    try:
        metrics = model.val(data=str(norm_yaml), device=args.device)
        print("\nFINAL METRICS")
        print(f"  mAP50    : {metrics.box.map50:.4f}")
        print(f"  mAP50-95 : {metrics.box.map:.4f}")
        print(f"  precision: {metrics.box.mp:.4f}")
        print(f"  recall   : {metrics.box.mr:.4f}")
    except Exception as e:
        print(f"[warn] validation metrics failed: {e}")

    # Sample predictions on a few val images
    try:
        with open(norm_yaml) as f:
            cfg = yaml.safe_load(f)
        val_dir = Path(cfg["val"])
        imgs = sorted(val_dir.glob("*.jpg"))[:5] or sorted(val_dir.glob("*.png"))[:5]
        if imgs:
            pred_out = ROOT / "models" / "finetune_val_preds"
            pred_out.mkdir(parents=True, exist_ok=True)
            best_model = YOLO(str(OUT_WEIGHTS)) if OUT_WEIGHTS.exists() else model
            for img in imgs:
                r = best_model(str(img), verbose=False)[0]
                annotated = r.plot()
                import cv2
                cv2.imwrite(str(pred_out / f"pred_{img.name}"), annotated)
            print(f"\nSaved {len(imgs)} sample predictions -> {pred_out}")
    except Exception as e:
        print(f"[warn] sample predictions failed: {e}")

    print("\nFine-tune complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
