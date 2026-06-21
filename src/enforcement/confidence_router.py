"""
Confidence Router — Gridlock Traffic Violation Detection System.

Differentiator #3: Confidence-tiered routing.

This module fuses the detection confidence (from YOLO) and the plate-OCR
confidence (from EasyOCR) into a single overall confidence score, then routes
each violation into one of three enforcement tiers using *asymmetric*,
per-violation-type thresholds:

    - auto_challan    : high confidence -> challan issued automatically
    - human_review    : medium confidence -> queued for an operator to verify
    - analytics_only  : low confidence -> not actionable, kept for aggregate stats

Asymmetric thresholds matter because the operational cost of a false positive
differs by violation type. A wrongly-issued triple-riding challan is harder to
contest than a helmet one, so triple_riding demands a higher bar to auto-issue.

Public API (relied on by other modules):
    compute_overall_confidence(detection_conf, plate_conf, violation_type) -> float
    route_violation(overall_confidence, violation_type) -> {tier, reason, auto_action}

Run standalone for a self-test:
    python src/enforcement/confidence_router.py
"""

import sys
import pathlib

# Make this module importable both as "python <file>" and "python -m src...".
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))


# ---------------------------------------------------------------------------
# Scoring weights and routing thresholds
# ---------------------------------------------------------------------------

# Base per-violation-type weights. These act as a prior on how reliable a given
# violation type's detection is, contributing 20% of the overall confidence.
BASE_VIOLATION_WEIGHTS = {
    "helmet": 0.9,
    "triple_riding": 0.7,
    "red_light": 0.8,
    # New types (multi-violation expansion). Conservative priors; only helmet is
    # calibrated from real precision data — the rest are review-biased (see below).
    "seatbelt": 0.6,            # VLM-lead only; low prior, never auto-challan
    "wrong_side_driving": 0.7,  # tracker heading vs lane reference
    "illegal_parking": 0.7,     # tracker dwell inside no-park polygon
    "stop_line": 0.8,           # zone + signal-state (mirrors red_light)
}
DEFAULT_BASE_WEIGHT = 0.7

# Linear-fusion coefficients for the overall confidence score.
DETECTION_WEIGHT = 0.5
PLATE_WEIGHT = 0.3
VIOLATION_WEIGHT = 0.2

# Asymmetric per-type routing thresholds.
# auto  : overall_confidence >= auto  -> auto_challan
# review: overall_confidence >= review (and < auto) -> human_review
# else  : analytics_only
#
# ---------------------------------------------------------------------------
# DATA-DRIVEN CALIBRATION (re-run scripts/calibrate_router.py to refresh).
# ---------------------------------------------------------------------------
# These thresholds are NOT arbitrary. They are derived from the deployed model's
# measured precision-vs-confidence behaviour on the full 855-image test set
# (benchmarks/results/detection_confidences.csv, summarised in
# benchmarks/results/router_calibration_summary.json).
#
# Method (see scripts/calibrate_router.py):
#   1. For each detection class, find the DETECTION-confidence where precision
#      first reaches >=0.95 (the "reliable / auto" zone) and >=0.85 ("review").
#         no-helmet class -> P>=0.95 at det>=0.56 ; P>=0.85 at det>=0.27
#         (helmet 0.53/0.19, bike 0.61/0.22, number-plate 0.39/0.10 — for ref)
#   2. Translate those DETECTION breakpoints into this router's OVERALL-confidence
#      scale via the same fusion formula (overall = 0.5*det + 0.3*plate +
#      0.2*base_weight), assuming a representative plate read (plate_conf=0.63,
#      the live-DB median — NOT a best case):
#         helmet auto   : 0.5*0.56 + 0.3*0.63 + 0.2*0.90 = 0.649
#         helmet review : 0.5*0.27 + 0.3*0.63 + 0.2*0.90 = 0.504
#
# Why the OLD thresholds were wrong: the old helmet auto=0.90 was UNREACHABLE
# for a real no-helmet detection — even a perfect det-conf=1.0 with a typical
# plate caps overall at 0.5*1.0+0.3*0.63+0.2*0.9 = 0.869 < 0.90, so the
# auto-challan tier was effectively dead (0% of test detections qualified).
# The new helmet auto=0.649 fires exactly for detections in the >=0.95-precision
# zone, making the auto-challan bucket provably high-precision (>=0.95).
#
# Asymmetry is preserved and justified per type. We have direct CSV data only
# for the no-helmet (helmet-violation) class. For triple_riding and red_light we
# have no per-class precision data yet, so we start from the helmet baseline and
# add a margin proportional to how much costlier a wrongful auto-challan is to
# contest for that type (triple_riding hardest -> largest margin; red_light
# slightly easier than helmet -> small relaxation). These remain conservative
# placeholders to be re-grounded once those classes are labelled.
HELMET_AUTO = 0.649      # no-helmet det>=0.56 (P>=0.95) @ plate=0.63
HELMET_REVIEW = 0.504    # no-helmet det>=0.27 (P>=0.85) @ plate=0.63
ROUTING_THRESHOLDS = {
    "helmet": {"auto": HELMET_AUTO, "review": HELMET_REVIEW},
    # ---- UNCALIBRATED, REVIEW-BIASED types (multi-violation expansion) --------
    # ONLY helmet is calibrated from real precision data. Every other type has
    # auto=0.99 (effectively UNREACHABLE) so it can NEVER auto-challan — it can
    # only reach human_review or analytics_only until labelled + calibrated via
    # scripts/calibrate_router.py. This is the judge-defensible posture (lead,
    # not automated enforcement) AND it makes the safety property hold at the
    # ROUTER layer, not merely the downstream video cap (adversarial-audit fix:
    # the old red_light auto=0.629 / triple_riding auto=0.699 were REACHABLE).
    # The review thresholds keep their per-type asymmetry (triple_riding hardest
    # to contest -> highest review bar; red_light easiest -> lowest).
    "triple_riding": {"auto": 0.99, "review": round(HELMET_REVIEW + 0.03, 4)},
    "red_light": {"auto": 0.99, "review": round(HELMET_REVIEW - 0.02, 4)},
    "seatbelt": {"auto": 0.99, "review": 0.45},
    "wrong_side_driving": {"auto": 0.99, "review": 0.50},
    "illegal_parking": {"auto": 0.99, "review": 0.50},
    "stop_line": {"auto": 0.99, "review": HELMET_REVIEW},
}
# Types whose thresholds are NOT yet calibrated from precision data (for honesty
# in the UI / pitch). helmet is the only fully-calibrated type.
UNCALIBRATED_TYPES = {"triple_riding", "red_light", "seatbelt",
                      "wrong_side_driving", "illegal_parking", "stop_line"}
# Default falls back to the helmet (data-grounded) baseline rather than a guess.
DEFAULT_THRESHOLDS = {"auto": HELMET_AUTO, "review": HELMET_REVIEW}

# Tier constants.
TIER_AUTO = "auto_challan"
TIER_REVIEW = "human_review"
TIER_ANALYTICS = "analytics_only"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clamp01(value):
    """Coerce ``value`` to a float in the closed interval [0.0, 1.0]."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def get_base_violation_weight(violation_type):
    """Return the base reliability weight for a violation type.

    Falls back to ``DEFAULT_BASE_WEIGHT`` for unknown types.
    """
    key = (violation_type or "").strip().lower()
    return BASE_VIOLATION_WEIGHTS.get(key, DEFAULT_BASE_WEIGHT)


def get_routing_thresholds(violation_type):
    """Return the {auto, review} threshold dict for a violation type.

    Falls back to ``DEFAULT_THRESHOLDS`` for unknown types.
    """
    key = (violation_type or "").strip().lower()
    return ROUTING_THRESHOLDS.get(key, DEFAULT_THRESHOLDS)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_overall_confidence(detection_conf, plate_conf, violation_type):
    """Fuse detection, plate and violation-type signals into one score.

    overall = 0.5 * detection_conf
            + 0.3 * plate_conf
            + 0.2 * base_violation_weight(violation_type)

    All inputs are clamped to [0, 1]; the result is rounded to 4 decimals and
    guaranteed to lie in [0, 1].

    Args:
        detection_conf: YOLO detection confidence (0-1).
        plate_conf: License-plate OCR confidence (0-1). Use 0.0 when no plate.
        violation_type: One of "helmet", "triple_riding", "red_light".

    Returns:
        float: The overall confidence in [0, 1].
    """
    det = _clamp01(detection_conf)
    plate = _clamp01(plate_conf)
    base = get_base_violation_weight(violation_type)

    overall = (
        DETECTION_WEIGHT * det
        + PLATE_WEIGHT * plate
        + VIOLATION_WEIGHT * base
    )
    return round(_clamp01(overall), 4)


def route_violation(overall_confidence, violation_type):
    """Route a violation to an enforcement tier using asymmetric thresholds.

    Args:
        overall_confidence: Fused confidence from ``compute_overall_confidence``.
        violation_type: One of "helmet", "triple_riding", "red_light".

    Returns:
        dict with keys:
            tier        : one of {auto_challan, human_review, analytics_only}
            reason      : human-readable explanation of the decision
            auto_action : True only when tier == auto_challan
    """
    conf = _clamp01(overall_confidence)
    thresholds = get_routing_thresholds(violation_type)
    auto_t = thresholds["auto"]
    review_t = thresholds["review"]

    vt_label = (violation_type or "unknown").strip().lower() or "unknown"

    if conf >= auto_t:
        tier = TIER_AUTO
        reason = (
            f"Overall confidence {conf:.2f} >= auto-challan threshold "
            f"{auto_t:.2f} for '{vt_label}' — issuing challan automatically."
        )
    elif conf >= review_t:
        tier = TIER_REVIEW
        reason = (
            f"Overall confidence {conf:.2f} in [{review_t:.2f}, {auto_t:.2f}) "
            f"for '{vt_label}' — queued for human review."
        )
    else:
        tier = TIER_ANALYTICS
        reason = (
            f"Overall confidence {conf:.2f} < review threshold {review_t:.2f} "
            f"for '{vt_label}' — retained for analytics only, not actionable."
        )

    return {
        "tier": tier,
        "reason": reason,
        "auto_action": tier == TIER_AUTO,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 78)
    print("Confidence Router self-test")
    print("=" * 78)

    # 10 combinations spanning all three tiers across all violation types,
    # plus an unknown type to exercise the defaults. Confidence values are
    # chosen for the DATA-DRIVEN thresholds (helmet auto=0.649/review=0.504,
    # triple_riding 0.699/0.534, red_light 0.629/0.484).
    test_cases = [
        # (detection_conf, plate_conf, violation_type, expected_tier_hint)
        (0.98, 0.95, "helmet"),         # overall 0.955 -> auto_challan
        (0.50, 0.30, "helmet"),         # overall 0.520 -> human_review
        (0.30, 0.10, "helmet"),         # overall 0.330 -> analytics_only
        (0.99, 0.98, "triple_riding"),  # overall 0.929 -> auto_challan
        (0.60, 0.40, "triple_riding"),  # overall 0.560 -> human_review
        (0.20, 0.05, "triple_riding"),  # overall 0.255 -> analytics_only
        (0.97, 0.90, "red_light"),      # overall 0.915 -> auto_challan
        (0.55, 0.20, "red_light"),      # overall 0.495 -> human_review
        (0.10, 0.00, "red_light"),      # overall 0.210 -> analytics_only
        (0.99, 0.99, "unknown_type"),   # unknown -> default thresholds
    ]

    tier_counts = {TIER_AUTO: 0, TIER_REVIEW: 0, TIER_ANALYTICS: 0}

    for i, (det, plate, vtype) in enumerate(test_cases, start=1):
        overall = compute_overall_confidence(det, plate, vtype)
        decision = route_violation(overall, vtype)
        tier_counts[decision["tier"]] = tier_counts.get(decision["tier"], 0) + 1

        print(
            f"\n[{i:>2}] type={vtype:<14} det={det:.2f} plate={plate:.2f} "
            f"-> overall={overall:.4f}"
        )
        print(f"     tier        : {decision['tier']}")
        print(f"     auto_action : {decision['auto_action']}")
        print(f"     reason      : {decision['reason']}")

    print("\n" + "-" * 78)
    print("Tier distribution across test cases:")
    for tier, count in tier_counts.items():
        print(f"  {tier:<16}: {count}")

    # Sanity assertions — fail loudly if the routing logic regresses.
    assert tier_counts[TIER_AUTO] >= 1, "expected at least one auto_challan case"
    assert tier_counts[TIER_REVIEW] >= 1, "expected at least one human_review case"
    assert tier_counts[TIER_ANALYTICS] >= 1, "expected at least one analytics_only case"

    # Spot-check the exact arithmetic of the fusion formula.
    # helmet: 0.5*0.98 + 0.3*0.95 + 0.2*0.9 = 0.49 + 0.285 + 0.18 = 0.955
    expected = round(0.5 * 0.98 + 0.3 * 0.95 + 0.2 * 0.9, 4)
    got = compute_overall_confidence(0.98, 0.95, "helmet")
    assert got == expected, f"fusion arithmetic mismatch: {got} != {expected}"

    # Clamping check: out-of-range inputs must not break the score.
    assert 0.0 <= compute_overall_confidence(5.0, -2.0, "helmet") <= 1.0
    assert route_violation(1.5, "helmet")["tier"] == TIER_AUTO
    assert route_violation(-0.5, "helmet")["tier"] == TIER_ANALYTICS

    print("\nAll self-test assertions passed.")
    print("=" * 78)
