"""
generate_charts.py — Publication-quality charts for the Gridlock submission deck.

This module turns two data sources into clean, judge-ready PNGs:

  1. The DAWN preprocessing benchmark CSV (benchmarks/results/dawn_benchmark.csv,
     produced by benchmarks/dawn_benchmark.py) — proof of Twist 1
     (condition-adaptive preprocessing).
  2. The live violations database (data/violations.db, populated by the demo
     pipeline) — proof of Twists 3 & 4 (confidence-tiered routing + analytics).

Charts produced (each skipped gracefully if its data source is missing):

    chart1_detections_by_condition.png  — grouped bar: detections/image by
                                           condition x pipeline (Raw/Blanket/Adaptive)
    chart2_confidence_by_condition.png  — grouped bar: avg confidence by
                                           condition x pipeline
    chart3_weather_confusion.png        — confusion-matrix heatmap of weather
                                           classification (ONLY if ground-truth
                                           is available; else skipped with a note)
    chart4_routing_tier_pie.png         — pie: routing-tier distribution (DB)
    chart5_violations_by_type.png       — bar: violations by type (DB)

Style: clean and professional — no gridlines, readable fonts, consistent palette,
value labels on bars, 300 DPI. Every chart is wrapped so a missing/empty input
prints a note and is skipped rather than crashing the run.

Runnable as both:
    python benchmarks/generate_charts.py
    python -m benchmarks.generate_charts
"""

import os
import sys
import pathlib

# Make the module runnable both as a script and as a package module.
# benchmarks/ lives one level below the project root, so parents[1].
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# Defensive: keep ultralytics config writes off the read-only home if any
# transitive import ever pulls it in. Harmless when ultralytics is unused.
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless / no display
import matplotlib.pyplot as plt

from src.analytics.db_manager import (
    DEFAULT_DB,
    get_stats,
    query_violations,
    execute_raw,
)

# --------------------------------------------------------------------------- #
# Paths / constants                                                           #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
DAWN_CSV = RESULTS_DIR / "dawn_benchmark.csv"
CHARTS_DIR = PROJECT_ROOT / "submission" / "charts"

# Stable ordering + friendly display labels for the three benchmark pipelines.
PIPELINE_ORDER = ["A_Raw", "B_Blanket_CLAHE", "C_Adaptive"]
PIPELINE_LABELS = {
    "A_Raw": "Raw",
    "B_Blanket_CLAHE": "Blanket CLAHE",
    "C_Adaptive": "Adaptive (ours)",
}

# Friendly, capitalised condition labels for the x-axis.
CONDITION_LABELS = {
    "clear": "Clear",
    "fog": "Haze/Fog",
    "rain": "Rain",
    "lowlight": "Low-light",
    "snow": "Snow",
    "dawn": "DAWN",
}

# A calm, professional palette (colour-blind friendly-ish blues/greens/orange).
PIPELINE_COLORS = {
    "A_Raw": "#9aa3ad",          # neutral grey  — the do-nothing baseline
    "B_Blanket_CLAHE": "#4c78a8",  # blue        — naive blanket approach
    "C_Adaptive": "#2ca02c",     # green         — our adaptive approach (hero)
}

TIER_COLORS = {
    "auto_challan": "#2ca02c",   # green  — high confidence, automated
    "human_review": "#f0a202",   # amber  — needs a human
    "analytics_only": "#9aa3ad", # grey   — low confidence, stats only
}

TYPE_COLORS = {
    "helmet": "#4c78a8",
    "triple_riding": "#e45756",
    "red_light": "#f0a202",
}

# Recognised weather labels for the optional confusion matrix.
WEATHER_LABELS = ["Clear", "Haze/Fog", "Rain/Low-light"]


# --------------------------------------------------------------------------- #
# Global matplotlib styling                                                   #
# --------------------------------------------------------------------------- #
def _apply_house_style():
    """Apply a clean, professional matplotlib style (no gridlines)."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 12,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 1.0,
        "axes.grid": False,            # explicitly: no gridlines
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


def _ensure_charts_dir():
    """Create the submission/charts/ output directory if needed."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    return CHARTS_DIR


def _pretty_condition(cond):
    """Map a raw condition key to a friendly display label."""
    return CONDITION_LABELS.get(str(cond).lower(), str(cond).capitalize())


def _pretty_type(vtype):
    """Map a raw violation_type to a friendly Title-Case label."""
    return str(vtype).replace("_", " ").title()


# --------------------------------------------------------------------------- #
# Data loading                                                                #
# --------------------------------------------------------------------------- #
def load_dawn_results():
    """Load the DAWN benchmark CSV into a DataFrame, or return None.

    Returns None (with a printed note) when the CSV is missing, unreadable or
    empty so callers can skip the benchmark charts gracefully.
    """
    if not DAWN_CSV.exists():
        print(f"[charts] NOTE: {DAWN_CSV} not found — skipping benchmark charts.")
        return None
    try:
        df = pd.read_csv(DAWN_CSV)
    except Exception as exc:  # never crash silently
        print(f"[charts] NOTE: could not read {DAWN_CSV} ({exc}) — skipping.")
        return None
    if df.empty:
        print(f"[charts] NOTE: {DAWN_CSV} is empty — skipping benchmark charts.")
        return None
    required = {"condition", "pipeline"}
    if not required.issubset(df.columns):
        print(f"[charts] NOTE: {DAWN_CSV} missing columns {required - set(df.columns)} "
              "— skipping benchmark charts.")
        return None
    return df


# --------------------------------------------------------------------------- #
# Grouped-bar helper (benchmark charts 1 & 2)                                  #
# --------------------------------------------------------------------------- #
def _grouped_bar(df, value_col, title, ylabel, out_path, value_fmt="%.2f"):
    """Render a grouped bar chart (condition on x, one bar per pipeline).

    Returns the output Path on success, or None if the value column is absent
    or no data could be plotted.
    """
    if value_col not in df.columns:
        print(f"[charts] NOTE: column '{value_col}' absent — skipping {out_path.name}.")
        return None

    conditions = sorted(df["condition"].unique())
    present_pipes = set(df["pipeline"].unique())
    pipelines = [p for p in PIPELINE_ORDER if p in present_pipes]
    # Include any unexpected pipeline labels too, so nothing is silently dropped.
    pipelines += [p for p in sorted(present_pipes) if p not in PIPELINE_ORDER]

    if not conditions or not pipelines:
        print(f"[charts] NOTE: no condition/pipeline data — skipping {out_path.name}.")
        return None

    x = np.arange(len(conditions))
    n_pipe = max(1, len(pipelines))
    width = 0.8 / n_pipe

    fig, ax = plt.subplots(figsize=(max(7.5, 1.9 * len(conditions)), 5.2))

    for j, pipe in enumerate(pipelines):
        vals = []
        for cond in conditions:
            sub = df[(df["condition"] == cond) & (df["pipeline"] == pipe)]
            vals.append(float(sub[value_col].iloc[0]) if not sub.empty else 0.0)
        offset = (j - (n_pipe - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=PIPELINE_LABELS.get(pipe, pipe),
            color=PIPELINE_COLORS.get(pipe, None),
            edgecolor="white",
            linewidth=0.6,
        )
        ax.bar_label(bars, fmt=value_fmt, fontsize=9, padding=2, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([_pretty_condition(c) for c in conditions])
    ax.set_xlabel("Weather condition")
    ax.set_ylabel(ylabel)
    # Pad the title up so it clears the horizontal legend placed above the axes.
    ax.set_title(title, pad=38)
    ax.margins(y=0.22)  # headroom for the value labels + legend
    # Place the legend above the axes (below the title) so it never collides
    # with tall bars/labels nor the title.
    ax.legend(
        title="Pipeline",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=n_pipe,
        fontsize=10,
        title_fontsize=10,
        columnspacing=1.4,
        handletextpad=0.5,
    )
    ax.tick_params(length=0)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[charts] Saved: {out_path}")
    return out_path


def chart_detections_by_condition(df):
    """Chart 1: grouped bar of detections-per-image by condition x pipeline."""
    value_col = "detections_per_image" if "detections_per_image" in df.columns \
        else "total_detections"
    ylabel = ("Detections per image"
              if value_col == "detections_per_image" else "Total detections")
    return _grouped_bar(
        df,
        value_col,
        "Detection count by weather condition and pipeline",
        ylabel,
        CHARTS_DIR / "chart1_detections_by_condition.png",
        value_fmt="%.2f",
    )


def chart_confidence_by_condition(df):
    """Chart 2: grouped bar of average confidence by condition x pipeline."""
    return _grouped_bar(
        df,
        "avg_confidence",
        "Average detection confidence by weather condition and pipeline",
        "Average detection confidence",
        CHARTS_DIR / "chart2_confidence_by_condition.png",
        value_fmt="%.3f",
    )


# --------------------------------------------------------------------------- #
# Optional confusion-matrix heatmap (chart 3)                                  #
# --------------------------------------------------------------------------- #
def _find_weather_truth_csv():
    """Locate a weather-classification ground-truth CSV, if one exists.

    Looks for a CSV in benchmarks/results/ that carries both a true and a
    predicted weather-label column. Returns (DataFrame, true_col, pred_col) or
    None. We support a few reasonable column-name spellings so the chart "just
    works" if such a file is ever produced upstream.
    """
    candidates = [
        RESULTS_DIR / "weather_classification.csv",
        RESULTS_DIR / "weather_confusion.csv",
        RESULTS_DIR / "weather_accuracy.csv",
    ]
    true_names = {"true", "true_label", "ground_truth", "gt",
                  "actual", "label", "y_true"}
    pred_names = {"pred", "predicted", "prediction", "pred_label",
                  "classified", "y_pred", "condition"}

    for path in candidates:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:  # never crash silently
            print(f"[charts] NOTE: could not read {path} ({exc}).")
            continue
        cols = {c.lower(): c for c in df.columns}
        true_col = next((cols[n] for n in true_names if n in cols), None)
        pred_col = next((cols[n] for n in pred_names if n in cols), None)
        if true_col and pred_col and true_col != pred_col:
            print(f"[charts] Found weather ground-truth: {path.name} "
                  f"(true='{true_col}', pred='{pred_col}')")
            return df, true_col, pred_col
    return None


def chart_weather_confusion():
    """Chart 3 (optional): weather-classification confusion-matrix heatmap.

    Only rendered if a ground-truth CSV is found; otherwise prints a note and
    returns None (this chart is explicitly optional per the spec).
    """
    found = _find_weather_truth_csv()
    if found is None:
        print("[charts] NOTE: no weather ground-truth CSV found — "
              "skipping confusion-matrix heatmap (optional).")
        return None

    df, true_col, pred_col = found
    try:
        from sklearn.metrics import confusion_matrix, accuracy_score
    except Exception as exc:
        print(f"[charts] NOTE: scikit-learn unavailable ({exc}) — skipping heatmap.")
        return None

    y_true = df[true_col].astype(str)
    y_pred = df[pred_col].astype(str)

    # Use the union of labels actually present, ordered by our canonical list.
    present = set(y_true) | set(y_pred)
    labels = [lbl for lbl in WEATHER_LABELS if lbl in present]
    labels += sorted(l for l in present if l not in WEATHER_LABELS)
    if not labels:
        print("[charts] NOTE: no weather labels present — skipping heatmap.")
        return None

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = accuracy_score(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(1.4 * len(labels) + 2.5, 1.4 * len(labels) + 2))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted condition")
    ax.set_ylabel("True condition")
    ax.set_title(f"Weather classification confusion matrix (acc={acc:.1%})")
    ax.tick_params(length=0)

    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "#222222",
                    fontsize=12)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Image count")
    fig.tight_layout()
    out_path = CHARTS_DIR / "chart3_weather_confusion.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[charts] Saved: {out_path}")
    return out_path


# --------------------------------------------------------------------------- #
# Database-driven charts (4 & 5)                                               #
# --------------------------------------------------------------------------- #
def _load_db_stats(db_path):
    """Return get_stats() for db_path, or None on failure / missing DB."""
    if not Path(db_path).exists():
        print(f"[charts] NOTE: database {db_path} not found — skipping DB charts.")
        return None
    try:
        stats = get_stats(db_path)
    except Exception as exc:  # never crash silently
        print(f"[charts] NOTE: get_stats failed ({exc}) — skipping DB charts.")
        return None
    if not stats or stats.get("total", 0) == 0:
        print("[charts] NOTE: violations DB is empty — skipping DB charts.")
        return None
    return stats


def chart_routing_tier_pie(stats):
    """Chart 4: pie chart of routing-tier distribution from the DB."""
    by_tier = (stats or {}).get("by_tier", {})
    by_tier = {k: v for k, v in by_tier.items() if k and v}
    if not by_tier:
        print("[charts] NOTE: no routing_tier data — skipping routing pie.")
        return None

    # Stable, sensible ordering: auto -> review -> analytics, then any extras.
    order = ["auto_challan", "human_review", "analytics_only"]
    labels = [t for t in order if t in by_tier]
    labels += [t for t in by_tier if t not in order]
    sizes = [by_tier[t] for t in labels]
    colors = [TIER_COLORS.get(t, "#bbbbbb") for t in labels]
    display = [t.replace("_", " ").title() for t in labels]

    # Explode the highest-trust slice (auto_challan) a touch for emphasis.
    explode = [0.06 if t == "auto_challan" else 0.0 for t in labels]

    fig, ax = plt.subplots(figsize=(7.5, 6))

    def _autopct(pct):
        count = int(round(pct / 100.0 * sum(sizes)))
        return f"{pct:.0f}%\n({count})"

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=display,
        colors=colors,
        explode=explode,
        autopct=_autopct,
        startangle=90,
        counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 12},
        pctdistance=0.72,
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontweight("bold")
        at.set_fontsize(11)

    ax.set_title(f"Confidence-tiered routing distribution (n={sum(sizes)})")
    ax.axis("equal")
    fig.tight_layout()
    out_path = CHARTS_DIR / "chart4_routing_tier_pie.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[charts] Saved: {out_path}")
    return out_path


def chart_violations_by_type(stats):
    """Chart 5: bar chart of violation counts by type from the DB."""
    by_type = (stats or {}).get("by_type", {})
    by_type = {k: v for k, v in by_type.items() if k and v}
    if not by_type:
        print("[charts] NOTE: no violation_type data — skipping type bar chart.")
        return None

    # Sort by count descending for an immediately readable ranking.
    items = sorted(by_type.items(), key=lambda kv: kv[1], reverse=True)
    types = [k for k, _ in items]
    counts = [v for _, v in items]
    colors = [TYPE_COLORS.get(t, "#4c78a8") for t in types]
    display = [_pretty_type(t) for t in types]

    fig, ax = plt.subplots(figsize=(max(6.5, 1.7 * len(types)), 5.2))
    bars = ax.bar(display, counts, color=colors, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%d", fontsize=11, padding=3, color="#333333",
                 fontweight="bold")

    ax.set_xlabel("Violation type")
    ax.set_ylabel("Number of violations")
    ax.set_title(f"Violations by type (n={sum(counts)})")
    ax.margins(y=0.18)
    ax.tick_params(length=0)

    fig.tight_layout()
    out_path = CHARTS_DIR / "chart5_violations_by_type.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[charts] Saved: {out_path}")
    return out_path


# --------------------------------------------------------------------------- #
# Orchestration                                                               #
# --------------------------------------------------------------------------- #
def generate_all_charts(db_path=DEFAULT_DB):
    """Generate every chart possible from the current CSV + DB.

    Each chart is independently guarded: a missing/empty source is skipped with
    a printed note. Returns the list of Paths that were actually written.
    """
    print("=" * 70)
    print("Gridlock — generating submission charts")
    print("=" * 70)

    _apply_house_style()
    _ensure_charts_dir()
    print(f"[charts] Output directory: {CHARTS_DIR}")

    written = []

    # --- Benchmark charts (CSV-driven) -------------------------------------
    dawn_df = load_dawn_results()
    if dawn_df is not None:
        for fn in (chart_detections_by_condition, chart_confidence_by_condition):
            try:
                out = fn(dawn_df)
                if out:
                    written.append(out)
            except Exception as exc:  # never crash silently
                print(f"[charts] WARNING: {fn.__name__} failed: {exc}")

    # --- Optional confusion matrix -----------------------------------------
    try:
        out = chart_weather_confusion()
        if out:
            written.append(out)
    except Exception as exc:  # never crash silently
        print(f"[charts] WARNING: chart_weather_confusion failed: {exc}")

    # --- DB-driven charts ---------------------------------------------------
    stats = _load_db_stats(db_path)
    if stats is not None:
        for fn in (chart_routing_tier_pie, chart_violations_by_type):
            try:
                out = fn(stats)
                if out:
                    written.append(out)
            except Exception as exc:  # never crash silently
                print(f"[charts] WARNING: {fn.__name__} failed: {exc}")

    print("-" * 70)
    if written:
        print(f"[charts] Done — wrote {len(written)} chart(s):")
        for p in written:
            print(f"          - {p}")
    else:
        print("[charts] Done — no charts written (no usable data sources found).")
    print("=" * 70)
    return written


# --------------------------------------------------------------------------- #
# Self-test                                                                   #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Self-test: render every chart we can from the CURRENT results CSV + DB.
    # The benchmark already ran (wave 3) and the demo populated the DB, so this
    # should produce several PNGs. It is robust to any single source missing.
    written = generate_all_charts(DEFAULT_DB)

    # Soft assertion: the task requires >= 1 PNG. We have a CSV and/or a DB, so
    # at least one chart should land. If genuinely nothing could be produced we
    # surface it loudly rather than passing silently.
    png_files = sorted(CHARTS_DIR.glob("*.png")) if CHARTS_DIR.exists() else []
    print(f"[charts] submission/charts/ now contains {len(png_files)} PNG(s).")
    assert len(png_files) >= 1, (
        "generate_charts produced no PNGs — expected at least one from the "
        "DAWN CSV or the violations DB."
    )
    print("[charts] Self-test passed: at least one chart written.")
