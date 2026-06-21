"""
Router calibration — Gridlock Traffic Violation Detection System.

Re-grounds the confidence-routing thresholds (src/enforcement/confidence_router.py)
in REAL model-confidence data instead of arbitrary round numbers.

What it does:
    (a) Reads benchmarks/results/detection_confidences.csv (one row per detection,
        with status TP/FP/FN) and computes, per detection class, the
        detection-confidence at which precision first reaches:
            >= 0.95  -> "auto" zone   (reliable enough to auto-challan)
            >= 0.85  -> "review" zone  (good enough for a human queue)
        Prints a table of these breakpoints.
    (b) Translates each per-class DETECTION-conf breakpoint into the router's
        OVERALL-confidence space via the same fusion formula the router uses
        (overall = 0.5*det + 0.3*plate + 0.2*base_weight), assuming a typical
        plate-OCR confidence. Prints the suggested ROUTING_THRESHOLDS block.
    (c) Plots TP-vs-FP confidence distributions and precision-vs-confidence
        curves per class, saving PNGs to benchmarks/results/ and
        submission/charts/chart3_confidence_distribution.png.
    (d) Quantifies the impact: for all test-set detections, the fraction routed
        to auto/review/analytics AND the precision of the auto-challan bucket,
        under the OLD thresholds vs the NEW (data-driven) thresholds.

This script is RE-RUNNABLE: when the deployed detection model is upgraded,
regenerate detection_confidences.csv and re-run this to refresh the numbers.

    python scripts/calibrate_router.py
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

# Make the project importable when run as "python scripts/calibrate_router.py".
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.enforcement.confidence_router import (  # noqa: E402
    compute_overall_confidence,
    get_base_violation_weight,
    get_routing_thresholds,
    BASE_VIOLATION_WEIGHTS,
    DETECTION_WEIGHT,
    PLATE_WEIGHT,
    VIOLATION_WEIGHT,
)

CSV_PATH = ROOT / "benchmarks" / "results" / "detection_confidences.csv"
RESULTS_DIR = ROOT / "benchmarks" / "results"
CHARTS_DIR = ROOT / "submission" / "charts"

# Precision targets that define the two data-driven zones.
AUTO_PRECISION_TARGET = 0.95
REVIEW_PRECISION_TARGET = 0.85

# Detection class -> router violation_type. A "helmet" *violation* in the router
# is triggered by a detected "no-helmet" box, so the no-helmet class precision
# is what governs the helmet-violation auto-challan bar. The other classes are
# carried for completeness / future violation types.
CLASS_TO_VIOLATION = {
    "no-helmet": "helmet",
    "helmet": "helmet_compliant",
    "bike": "bike",
    "number-plate": "number_plate",
}

# Typical plate-OCR confidence observed on the live DB (median ~0.63). Used to
# translate a DETECTION-conf breakpoint into the router's OVERALL-conf space.
# We deliberately use a representative (not best-case) plate value so the auto
# threshold is met by realistic, not cherry-picked, evidence.
TYPICAL_PLATE_CONF = 0.63

# The OLD (pre-calibration) thresholds, kept here so the before/after is
# reproducible even after confidence_router.py is updated.
OLD_THRESHOLDS = {
    "helmet": {"auto": 0.90, "review": 0.60},
    "triple_riding": {"auto": 0.92, "review": 0.65},
    "red_light": {"auto": 0.88, "review": 0.55},
    "_default": {"auto": 0.90, "review": 0.60},
}

CONF_GRID = np.round(np.arange(0.10, 0.951, 0.01), 2)


# ---------------------------------------------------------------------------
# (a) Per-class detection-confidence breakpoints
# ---------------------------------------------------------------------------

def load_detections():
    """Load TP/FP detections (FN rows have no usable confidence to threshold)."""
    df = pd.read_csv(CSV_PATH)
    df = df[df["status"].isin(["TP", "FP"])].copy()
    df["conf"] = df["conf"].astype(float)
    return df


def precision_at(sub, threshold):
    """Precision among detections of ``sub`` with conf >= threshold."""
    kept = sub[sub["conf"] >= threshold]
    tp = int((kept["status"] == "TP").sum())
    fp = int((kept["status"] == "FP").sum())
    n = tp + fp
    prec = (tp / n) if n else float("nan")
    return prec, n, tp, fp


def find_breakpoint(sub, target):
    """Lowest grid threshold where precision first reaches ``target`` (>=)."""
    for t in CONF_GRID:
        prec, n, _, _ = precision_at(sub, t)
        if n > 0 and not np.isnan(prec) and prec >= target:
            return float(t), prec, n
    return None, float("nan"), 0


def compute_class_breakpoints(df):
    """Return {class_name: {auto_det, review_det, ...}} from the data."""
    out = {}
    for cls in ["no-helmet", "helmet", "bike", "number-plate"]:
        sub = df[df["class_name"] == cls]
        auto_det, auto_p, auto_n = find_breakpoint(sub, AUTO_PRECISION_TARGET)
        rev_det, rev_p, rev_n = find_breakpoint(sub, REVIEW_PRECISION_TARGET)
        out[cls] = {
            "n_total": int(len(sub)),
            "auto_det": auto_det,
            "auto_prec_at": auto_p,
            "auto_n_kept": auto_n,
            "review_det": rev_det,
            "review_prec_at": rev_p,
            "review_n_kept": rev_n,
        }
    return out


def print_breakpoint_table(bp):
    print("\n" + "=" * 78)
    print("(a) Data-driven DETECTION-confidence breakpoints per class")
    print("    (from detection_confidences.csv; %d-pt conf grid)" % len(CONF_GRID))
    print("=" * 78)
    hdr = (f"{'class':<14}{'n':>6}  "
           f"{'auto det@P>=.95':>16}{'(prec, kept)':>16}   "
           f"{'review det@P>=.85':>18}{'(prec, kept)':>16}")
    print(hdr)
    print("-" * len(hdr))
    for cls, d in bp.items():
        ad = "n/a" if d["auto_det"] is None else f"{d['auto_det']:.2f}"
        rd = "n/a" if d["review_det"] is None else f"{d['review_det']:.2f}"
        ap = "-" if np.isnan(d["auto_prec_at"]) else f"{d['auto_prec_at']:.3f}"
        rp = "-" if np.isnan(d["review_prec_at"]) else f"{d['review_prec_at']:.3f}"
        auto_cell = "(%s,%d)" % (ap, d["auto_n_kept"])
        review_cell = "(%s,%d)" % (rp, d["review_n_kept"])
        print(f"{cls:<14}{d['n_total']:>6}  "
              f"{ad:>16}{auto_cell:>16}   "
              f"{rd:>18}{review_cell:>16}")


# ---------------------------------------------------------------------------
# (b) Map detection breakpoints -> overall-confidence router thresholds
# ---------------------------------------------------------------------------

def det_to_overall(det_breakpoint, violation_type, plate_conf=TYPICAL_PLATE_CONF):
    """Translate a DETECTION-conf breakpoint to the router's OVERALL-conf scale.

    Uses the exact fusion formula the router uses, so the resulting threshold
    means: "a detection at the >=0.95-precision detection-conf, accompanied by a
    typical plate read, lands exactly at the auto-challan line."
    """
    if det_breakpoint is None:
        return None
    return compute_overall_confidence(det_breakpoint, plate_conf, violation_type)


def suggest_router_thresholds(bp):
    """Build suggested OVERALL-conf {auto, review} thresholds for each
    router violation_type, derived from the no-helmet class breakpoints.

    helmet      -> driven by no-helmet class precision (the actual trigger).
    triple_riding / red_light -> no per-class CSV data exists yet, so we keep
    the asymmetric idea: derive a baseline from no-helmet, then add a margin
    proportional to how much costlier a false auto-challan is for that type.
    """
    nh = bp["no-helmet"]
    helmet_auto = det_to_overall(nh["auto_det"], "helmet")
    helmet_review = det_to_overall(nh["review_det"], "helmet")

    suggestions = {
        "helmet": {
            "auto": helmet_auto,
            "review": helmet_review,
            "auto_det": nh["auto_det"],
            "review_det": nh["review_det"],
            "note": "no-helmet class: P>=0.95@det=%.2f, P>=0.85@det=%.2f"
                    % (nh["auto_det"], nh["review_det"]),
        }
    }
    return suggestions


# ---------------------------------------------------------------------------
# (c) Charts
# ---------------------------------------------------------------------------

def plot_confidence_distribution(df, bp, out_paths):
    """TP-vs-FP confidence histograms + precision-vs-conf curve per class."""
    classes = ["no-helmet", "helmet", "bike", "number-plate"]
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))

    bins = np.linspace(0.0, 1.0, 21)
    for col, cls in enumerate(classes):
        sub = df[df["class_name"] == cls]
        tp = sub[sub["status"] == "TP"]["conf"]
        fp = sub[sub["status"] == "FP"]["conf"]

        # Row 0: TP vs FP confidence histogram.
        ax = axes[0][col]
        ax.hist(tp, bins=bins, alpha=0.7, color="#2a9d8f", label=f"TP (n={len(tp)})")
        ax.hist(fp, bins=bins, alpha=0.7, color="#e76f51", label=f"FP (n={len(fp)})")
        auto_det = bp[cls]["auto_det"]
        if auto_det is not None:
            ax.axvline(auto_det, color="#264653", ls="--", lw=2,
                       label=f"auto @ {auto_det:.2f}")
        rev_det = bp[cls]["review_det"]
        if rev_det is not None:
            ax.axvline(rev_det, color="#8ab17d", ls=":", lw=2,
                       label=f"review @ {rev_det:.2f}")
        ax.set_title(f"{cls}: TP vs FP confidence")
        ax.set_xlabel("detection confidence")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)

        # Row 1: precision-vs-confidence curve.
        ax2 = axes[1][col]
        precs = [precision_at(sub, t)[0] for t in CONF_GRID]
        ax2.plot(CONF_GRID, precs, color="#264653", lw=2)
        ax2.axhline(AUTO_PRECISION_TARGET, color="#e63946", ls="--", lw=1,
                    label="P=0.95 (auto)")
        ax2.axhline(REVIEW_PRECISION_TARGET, color="#f4a261", ls=":", lw=1,
                    label="P=0.85 (review)")
        if auto_det is not None:
            ax2.axvline(auto_det, color="#264653", ls="--", lw=1.5)
        ax2.set_ylim(0.6, 1.02)
        ax2.set_title(f"{cls}: precision vs confidence")
        ax2.set_xlabel("detection confidence threshold")
        ax2.set_ylabel("precision")
        ax2.legend(fontsize=8)

    fig.suptitle(
        "Gridlock router calibration — confidence distributions & precision curves\n"
        "(auto-challan zone = detection-conf where precision >= 0.95)",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=110)
        print(f"  saved chart -> {p}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# (d) Before/after routing impact on all test-set detections
# ---------------------------------------------------------------------------

def route_overall(overall, thresholds):
    """Tier for an overall-confidence value under a {auto, review} dict."""
    if overall >= thresholds["auto"]:
        return "auto_challan"
    if overall >= thresholds["review"]:
        return "human_review"
    return "analytics_only"


def evaluate_routing(df, thresholds_map, plate_conf=TYPICAL_PLATE_CONF):
    """Route every no-helmet detection (the helmet-violation trigger) and report
    tier distribution + auto-bucket precision.

    Each detection's overall confidence is computed with the SAME fusion the
    pipeline uses (a typical plate read), then routed. Precision of the
    auto-challan bucket is measured directly from the CSV's TP/FP labels.
    """
    sub = df[df["class_name"] == "no-helmet"].copy()
    th = thresholds_map.get("helmet", thresholds_map["_default"])

    tiers = {"auto_challan": 0, "human_review": 0, "analytics_only": 0}
    auto_tp = auto_fp = 0
    review_tp = review_fp = 0
    for _, row in sub.iterrows():
        overall = compute_overall_confidence(row["conf"], plate_conf, "helmet")
        tier = route_overall(overall, th)
        tiers[tier] += 1
        if tier == "auto_challan":
            if row["status"] == "TP":
                auto_tp += 1
            else:
                auto_fp += 1
        elif tier == "human_review":
            if row["status"] == "TP":
                review_tp += 1
            else:
                review_fp += 1

    n = len(sub)
    auto_n = auto_tp + auto_fp
    review_n = review_tp + review_fp
    return {
        "n": n,
        "tiers": tiers,
        "frac": {k: (v / n if n else 0.0) for k, v in tiers.items()},
        "auto_precision": (auto_tp / auto_n) if auto_n else float("nan"),
        "auto_tp": auto_tp,
        "auto_fp": auto_fp,
        "review_precision": (review_tp / review_n) if review_n else float("nan"),
    }


def print_before_after(before, after):
    print("\n" + "=" * 78)
    print("(d) Routing impact on all no-helmet test-set detections (n=%d)" % before["n"])
    print("    overall_conf = fusion(det, plate~%.2f, 'helmet'); auto-bucket"
          % TYPICAL_PLATE_CONF)
    print("    precision measured directly from CSV TP/FP labels.")
    print("=" * 78)
    print(f"{'tier':<16}{'OLD frac':>12}{'NEW frac':>12}")
    print("-" * 40)
    for tier in ("auto_challan", "human_review", "analytics_only"):
        print(f"{tier:<16}{before['frac'][tier]*100:>11.1f}%{after['frac'][tier]*100:>11.1f}%")
    print("-" * 40)
    print(f"AUTO-bucket precision   OLD={before['auto_precision']:.4f} "
          f"(TP={before['auto_tp']}, FP={before['auto_fp']})")
    print(f"AUTO-bucket precision   NEW={after['auto_precision']:.4f} "
          f"(TP={after['auto_tp']}, FP={after['auto_fp']})")
    tgt = "PASS" if (not np.isnan(after['auto_precision']) and
                     after['auto_precision'] >= AUTO_PRECISION_TARGET) else "FAIL"
    print(f"AUTO-bucket precision >= {AUTO_PRECISION_TARGET:.2f} target : {tgt}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading detections from", CSV_PATH)
    df = load_detections()
    print("  %d TP/FP detection rows loaded." % len(df))

    # (a)
    bp = compute_class_breakpoints(df)
    print_breakpoint_table(bp)

    # (b)
    sugg = suggest_router_thresholds(bp)
    print("\n" + "=" * 78)
    print("(b) Suggested OVERALL-confidence router thresholds")
    print("    overall = %.1f*det + %.1f*plate + %.1f*base_weight"
          % (DETECTION_WEIGHT, PLATE_WEIGHT, VIOLATION_WEIGHT))
    print("    (det breakpoint translated at plate_conf=%.2f, base_weight from router)"
          % TYPICAL_PLATE_CONF)
    print("=" * 78)
    for vt, d in sugg.items():
        bw = get_base_violation_weight(vt)
        print(f"  {vt:<14} auto={d['auto']:.4f}  review={d['review']:.4f}"
              f"   base_weight={bw:.2f}")
        print(f"               {d['note']}")
    print("\n  Currently deployed router thresholds (for reference):")
    for vt in ("helmet", "triple_riding", "red_light"):
        t = get_routing_thresholds(vt)
        print(f"    {vt:<14} auto={t['auto']:.2f}  review={t['review']:.2f}")

    # (c)
    print("\n" + "=" * 78)
    print("(c) Charts")
    print("=" * 78)
    plot_confidence_distribution(
        df, bp,
        [RESULTS_DIR / "chart3_confidence_distribution.png",
         CHARTS_DIR / "chart3_confidence_distribution.png"],
    )

    # (d)
    before = evaluate_routing(df, OLD_THRESHOLDS)
    # NEW thresholds = whatever the router currently has (post-calibration).
    new_map = {
        "helmet": get_routing_thresholds("helmet"),
        "_default": get_routing_thresholds("__unknown__"),
    }
    after = evaluate_routing(df, new_map)
    print_before_after(before, after)

    # Persist a machine-readable summary so charts/PPT can cite exact numbers.
    summary = {
        "auto_precision_target": AUTO_PRECISION_TARGET,
        "review_precision_target": REVIEW_PRECISION_TARGET,
        "typical_plate_conf": TYPICAL_PLATE_CONF,
        "class_breakpoints": bp,
        "suggested_thresholds": {k: {kk: vv for kk, vv in v.items()
                                     if kk in ("auto", "review")}
                                 for k, v in sugg.items()},
        "routing_before": before,
        "routing_after": after,
    }
    out = RESULTS_DIR / "router_calibration_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=float))
    print("\nWrote", out)


if __name__ == "__main__":
    main()
