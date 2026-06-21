"""
dawn_benchmark.py — Twist 1 proof: condition-adaptive preprocessing benchmark.

This is the headline experiment for our first differentiator. It compares three
preprocessing pipelines on the SAME set of images, grouped by weather condition:

    Pipeline A (Raw)      : run YOLO directly on the original image.
    Pipeline B (Blanket)  : apply blanket CLAHE (clipLimit=2.0 on the LAB L
                            channel) to EVERY image, then run YOLO.
    Pipeline C (Adaptive) : classify_weather -> adaptive_enhance (CLAHE only when
                            the condition warrants it) -> run YOLO.

We do not have per-image ground-truth boxes, so we use three proxy metrics that
together tell the intended story:

    * total detections          (how much the detector "sees")
    * average detection confidence
    * detections per image

The expected narrative: blanket CLAHE helps on degraded conditions (fog / rain /
low-light) but can *hurt* on already-clear images (it amplifies noise / washes
out edges), whereas adaptive enhancement helps the degraded conditions without
hurting the clear ones — because it leaves clear images untouched.

Data discovery
--------------
1. REAL mode: if data/dawn/ contains images (either in condition subfolders
   fog/rain/snow/sandstorm, or flat at the top level), use them grouped by
   condition.
2. SYNTHETIC mode (fallback): take clean source images (a sample of
   data/helmet_dataset valid/train images if present, else data/samples/*.jpg),
   keep the originals as the "clear" condition, and synthesise "fog", "rain" and
   "lowlight" variants via src.preprocessing.synthetic_degrade.

Outputs (written to benchmarks/results/):
    dawn_benchmark.csv
    dawn_detections_by_condition.png
    dawn_confidence_by_condition.png

Runnable as both:
    python benchmarks/dawn_benchmark.py
    python -m benchmarks.dawn_benchmark
"""

import os
import sys
import pathlib
import shutil
import tempfile

# Make the module runnable both as a script and as a package module.
# benchmarks/ lives one level below the project root, so parents[1].
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# Must be set BEFORE ultralytics is imported (directly or transitively).
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless / no display
import matplotlib.pyplot as plt

from src.preprocessing.synthetic_degrade import add_fog, add_rain, add_low_light
from src.preprocessing.weather_classifier import classify_weather
from src.preprocessing.adaptive_enhance import enhance_image
from src.detection.violation_detector import detect_violations, resolve_model_path

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DAWN_DIR = DATA_DIR / "dawn"
HELMET_DIR = DATA_DIR / "helmet_dataset"
SAMPLES_DIR = DATA_DIR / "samples"
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Map DAWN-style folder names onto the condition labels we report on.
DAWN_FOLDER_TO_CONDITION = {
    "fog": "fog",
    "haze": "haze",
    "rain": "rain",
    "snow": "lowlight",
    "sandstorm": "fog",
    "clear": "clear",
    "clean": "clear",
    "sunny": "clear",
}

# Pipeline labels (kept stable for the CSV / charts).
PIPE_RAW = "A_Raw"
PIPE_BLANKET = "B_Blanket_CLAHE"
PIPE_ADAPTIVE = "C_Adaptive"
PIPELINES = [PIPE_RAW, PIPE_BLANKET, PIPE_ADAPTIVE]

# Lower the YOLO confidence floor so we can observe confidence *distribution*
# shifts between pipelines instead of clipping everything at 0.5.
DETECT_CONF_THRESHOLD = 0.25


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def _list_images(directory):
    """Return a sorted list of image Paths directly inside `directory`."""
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _read_bgr(path):
    """Read an image as a BGR uint8 ndarray, or None on failure."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return img


def blanket_clahe(image):
    """Apply blanket CLAHE (clipLimit=2.0) on the LAB L channel of every image.

    This is Pipeline B: a one-size-fits-all enhancement applied unconditionally,
    which is exactly the naive baseline our adaptive approach aims to beat.

    Args:
        image: BGR uint8 ndarray.

    Returns:
        Enhanced BGR uint8 ndarray.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Data discovery
# ---------------------------------------------------------------------------
def _discover_real_dawn(limit_per_condition):
    """Discover real DAWN images grouped by condition.

    Returns a dict {condition: list[Path]} or an empty dict if data/dawn/ has no
    usable images. Handles both condition subfolders and a flat layout.
    """
    if not DAWN_DIR.exists():
        return {}

    grouped = {}

    # Case 1: condition subfolders (fog/rain/snow/sandstorm/clear/...).
    for sub in sorted(p for p in DAWN_DIR.iterdir() if p.is_dir()):
        condition = DAWN_FOLDER_TO_CONDITION.get(sub.name.lower())
        if condition is None:
            # Unknown folder name: keep it under its own lowercased label.
            condition = sub.name.lower()
        imgs = _list_images(sub)
        # Some DAWN mirrors nest images one level deeper (e.g. .../fog/images/).
        if not imgs:
            for nested in sorted(p for p in sub.iterdir() if p.is_dir()):
                imgs.extend(_list_images(nested))
        if imgs:
            grouped.setdefault(condition, []).extend(imgs)

    # Case 2: flat images directly in data/dawn/ (no condition known -> "dawn").
    if not grouped:
        flat = _list_images(DAWN_DIR)
        if flat:
            grouped["dawn"] = flat

    # Cap per condition for speed.
    for condition in grouped:
        grouped[condition] = grouped[condition][:limit_per_condition]

    # Drop empties.
    return {c: imgs for c, imgs in grouped.items() if imgs}


def _pick_clean_sources(limit):
    """Pick clean source image Paths for synthetic degradation.

    Prefers a sample of helmet_dataset valid/train images; falls back to
    data/samples/*.jpg.
    """
    candidates = []

    for split in ("valid", "train", "test"):
        img_dir = HELMET_DIR / split / "images"
        imgs = _list_images(img_dir)
        if imgs:
            candidates.extend(imgs)
        if len(candidates) >= limit:
            break

    if candidates:
        # Deterministic, evenly spaced sample across the available pool so we do
        # not just grab a near-identical run of frames.
        if len(candidates) > limit:
            step = max(1, len(candidates) // limit)
            candidates = candidates[::step][:limit]
        return candidates

    # Fallback: the bundled sample images.
    return _list_images(SAMPLES_DIR)[:limit]


def _build_synthetic_dataset(limit_per_condition, work_dir):
    """Build a synthetic condition->list[Path] dataset.

    Originals are the "clear" condition; fog/rain/lowlight variants are
    generated with synthetic_degrade and written into `work_dir` so every
    downstream consumer (YOLO especially) gets a real file path.

    Returns dict {condition: list[Path]}.
    """
    sources = _pick_clean_sources(limit_per_condition)
    grouped = {"clear": [], "fog": [], "rain": [], "lowlight": []}

    degraders = {
        "fog": lambda im: add_fog(im, intensity=0.55),
        "rain": lambda im: add_rain(im, intensity=0.55),
        "lowlight": lambda im: add_low_light(im, gamma=2.5),
    }

    for idx, src in enumerate(sources):
        img = _read_bgr(src)
        if img is None:
            print(f"  [skip] could not read {src}")
            continue

        # "clear" uses the original file directly.
        grouped["clear"].append(src)

        stem = f"{idx:03d}_{src.stem}"
        for cond, fn in degraders.items():
            try:
                degraded = fn(img)
            except Exception as exc:  # never crash silently
                print(f"  [warn] {cond} degrade failed on {src.name}: {exc}")
                continue
            out_path = work_dir / f"{stem}_{cond}.jpg"
            if cv2.imwrite(str(out_path), degraded):
                grouped[cond].append(out_path)
            else:
                print(f"  [warn] could not write {out_path}")

    return {c: imgs for c, imgs in grouped.items() if imgs}


def discover_dataset(limit_per_condition, work_dir):
    """Return (mode, dataset) where dataset is {condition: list[Path]}.

    mode is "REAL" when real DAWN images are found, else "SYNTHETIC".
    """
    real = _discover_real_dawn(limit_per_condition)
    if real:
        print(f"[dawn_benchmark] Data mode: REAL (data/dawn/) — "
              f"conditions: {', '.join(sorted(real))}")
        return "REAL", real

    print("[dawn_benchmark] Data mode: SYNTHETIC "
          "(no images in data/dawn/; degrading clean sources).")
    synthetic = _build_synthetic_dataset(limit_per_condition, work_dir)
    return "SYNTHETIC", synthetic


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
def _detect_on_path(image_path, model_path):
    """Run the detector on a path and return its detection list (never raises)."""
    try:
        return detect_violations(
            image_path,
            model_path=model_path,
            confidence_threshold=DETECT_CONF_THRESHOLD,
        )
    except Exception as exc:  # never crash silently
        print(f"  [warn] detection failed on {image_path}: {exc}")
        return []


def _detect_on_array(image_bgr, model_path, work_dir, tag):
    """Persist a processed ndarray to a temp file, then run the detector on it.

    YOLO / detect_violations require a real file path, so processed pipelines
    (blanket / adaptive) round-trip through disk.
    """
    tmp_path = work_dir / f"_proc_{tag}.jpg"
    if not cv2.imwrite(str(tmp_path), image_bgr):
        print(f"  [warn] could not write processed image {tmp_path}")
        return []
    return _detect_on_path(tmp_path, model_path)


def run_pipeline_a(image_path, model_path, work_dir, tag):
    """Pipeline A (Raw): YOLO on the original image."""
    return _detect_on_path(image_path, model_path)


def run_pipeline_b(image_path, model_path, work_dir, tag):
    """Pipeline B (Blanket): blanket CLAHE on every image, then YOLO."""
    img = _read_bgr(image_path)
    if img is None:
        return []
    enhanced = blanket_clahe(img)
    return _detect_on_array(enhanced, model_path, work_dir, f"blanket_{tag}")


def run_pipeline_c(image_path, model_path, work_dir, tag):
    """Pipeline C (Adaptive): classify_weather -> adaptive_enhance -> YOLO."""
    try:
        condition = classify_weather(image_path)["condition"]
    except Exception as exc:  # never crash silently
        print(f"  [warn] classify_weather failed on {image_path}: {exc}")
        condition = None
    enhanced, _method = enhance_image(image_path, condition=condition)
    return _detect_on_array(enhanced, model_path, work_dir, f"adaptive_{tag}")


PIPELINE_FUNCS = {
    PIPE_RAW: run_pipeline_a,
    PIPE_BLANKET: run_pipeline_b,
    PIPE_ADAPTIVE: run_pipeline_c,
}


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------
def _aggregate(detections_per_image):
    """Aggregate a list of per-image detection lists into proxy metrics.

    Returns (total_detections, avg_confidence, detections_per_image_mean,
    num_images).
    """
    num_images = len(detections_per_image)
    total = 0
    conf_sum = 0.0
    for dets in detections_per_image:
        total += len(dets)
        conf_sum += sum(d.get("confidence", 0.0) for d in dets)
    avg_conf = (conf_sum / total) if total else 0.0
    per_image = (total / num_images) if num_images else 0.0
    return total, avg_conf, per_image, num_images


def run_benchmark(dataset, model_path, work_dir):
    """Run all three pipelines across every (condition, image).

    Returns a pandas DataFrame with one row per (condition, pipeline).
    """
    rows = []
    for condition in sorted(dataset):
        images = dataset[condition]
        print(f"\n[dawn_benchmark] Condition '{condition}': {len(images)} image(s)")
        for pipe in PIPELINES:
            func = PIPELINE_FUNCS[pipe]
            per_image_dets = []
            for i, img_path in enumerate(images):
                tag = f"{condition}_{i}"
                dets = func(img_path, model_path, work_dir, tag)
                per_image_dets.append(dets)
            total, avg_conf, per_image, n = _aggregate(per_image_dets)
            print(f"  {pipe:18s} -> {total:4d} dets | "
                  f"avg_conf={avg_conf:.3f} | per_image={per_image:.2f} "
                  f"({n} imgs)")
            rows.append({
                "condition": condition,
                "pipeline": pipe,
                "num_images": n,
                "total_detections": total,
                "avg_confidence": round(avg_conf, 4),
                "detections_per_image": round(per_image, 4),
            })

    return pd.DataFrame(rows, columns=[
        "condition", "pipeline", "num_images",
        "total_detections", "avg_confidence", "detections_per_image",
    ])


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _grouped_bar(df, value_col, title, ylabel, out_path):
    """Render a grouped bar chart (condition on x, one bar per pipeline)."""
    conditions = sorted(df["condition"].unique())
    pipelines = [p for p in PIPELINES if p in set(df["pipeline"])]

    x = np.arange(len(conditions))
    n_pipe = max(1, len(pipelines))
    width = 0.8 / n_pipe

    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(conditions)), 5))
    for j, pipe in enumerate(pipelines):
        vals = []
        for cond in conditions:
            sub = df[(df["condition"] == cond) & (df["pipeline"] == pipe)]
            vals.append(float(sub[value_col].iloc[0]) if not sub.empty else 0.0)
        offset = (j - (n_pipe - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=pipe)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_xlabel("Condition")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Pipeline")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[dawn_benchmark] Saved chart: {out_path}")


def save_charts(df):
    """Save the two grouped bar charts (detections + confidence)."""
    _grouped_bar(
        df,
        "detections_per_image",
        "Detections per image by condition x pipeline",
        "Detections per image",
        RESULTS_DIR / "dawn_detections_by_condition.png",
    )
    _grouped_bar(
        df,
        "avg_confidence",
        "Average detection confidence by condition x pipeline",
        "Avg detection confidence",
        RESULTS_DIR / "dawn_confidence_by_condition.png",
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main(limit_per_condition=15, model_path=None):
    """Run the full DAWN preprocessing benchmark.

    Args:
        limit_per_condition: cap on images per condition (keeps runs fast).
        model_path: explicit YOLO weights to use. When None, resolve_model_path()
            is used (prefers the fine-tuned helmet model). For the preprocessing
            benchmark we typically pass the pretrained COCO model explicitly,
            because it detects the general traffic objects (cars/people/buses)
            present in DAWN street scenes — giving a measurable signal — whereas
            the 4-class helmet model finds little in generic weather scenes.

    Returns:
        The results pandas DataFrame.
    """
    print("=" * 70)
    print("Gridlock — DAWN preprocessing benchmark (Twist 1)")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if model_path is None:
            model_path = resolve_model_path()
        print(f"[dawn_benchmark] Detector weights: {model_path}")
    except Exception as exc:
        print(f"[dawn_benchmark] FATAL: could not resolve a YOLO model: {exc}")
        raise

    work_dir = Path(tempfile.mkdtemp(prefix="dawn_bench_"))
    print(f"[dawn_benchmark] Scratch dir: {work_dir}")

    try:
        mode, dataset = discover_dataset(limit_per_condition, work_dir)
        if not dataset:
            raise RuntimeError(
                "No images discovered for the benchmark (no DAWN data and no "
                "clean source images in helmet_dataset or data/samples)."
            )

        total_imgs = sum(len(v) for v in dataset.values())
        print(f"[dawn_benchmark] {total_imgs} image(s) across "
              f"{len(dataset)} condition(s) [{mode} mode].")

        df = run_benchmark(dataset, model_path, work_dir)

        # Persist CSV.
        csv_path = RESULTS_DIR / "dawn_benchmark.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n[dawn_benchmark] Saved results CSV: {csv_path}")

        # Charts.
        try:
            save_charts(df)
        except Exception as exc:  # charts are nice-to-have, never fatal
            print(f"[dawn_benchmark] WARNING: chart rendering failed: {exc}")

        print("\n" + "=" * 70)
        print(f"RESULTS SUMMARY ({mode} mode):")
        print("=" * 70)
        with pd.option_context("display.max_rows", None,
                               "display.width", 120):
            print(df.to_string(index=False))
        print("=" * 70)

        return df
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    # Self-test: small per-condition cap so it runs quickly on whatever data is
    # available (synthetic fallback from data/samples works even before the real
    # datasets land).
    main(limit_per_condition=4)
