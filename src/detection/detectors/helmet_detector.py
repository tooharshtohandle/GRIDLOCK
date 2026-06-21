"""
helmet_detector.py — Mechanism A (dedicated YOLO, single frame).

The helmet model already emits a `no-helmet` class per rider head. This detector
is the thinnest possible adapter: every `no-helmet` box from the helmet model is
a helmet violation whose `evidence_strength` IS the detector's own confidence
(Mechanism A: dedicated-YOLO confidence flows straight into the router 'det'
slot). Compliant `helmet` boxes are explicitly NOT violations.

When a plate-lookup callable is available we attach the nearest `number-plate`
box's OCR result to each violation so the evidence is challan-ready.

Self-registers at import (see __init__.py, which already lists this module).
"""
from __future__ import annotations

import pathlib
import sys
from typing import Optional

# Make the module importable both as a script and as a package module.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from src.detection.registry import FrameContext, ViolationCandidate  # noqa: E402


def _normalize(name: str) -> str:
    """Lower-case + strip, collapse separators so 'No Helmet'/'no_helmet' match."""
    return (name or "").strip().lower().replace("_", "-").replace(" ", "-")


def _is_no_helmet(det: dict) -> bool:
    """True for a 'no-helmet' class (any separator) from the helmet model."""
    if (det.get("source") or "helmet_model") != "helmet_model":
        return False
    n = _normalize(det.get("class_name", ""))
    if n == "no-helmet":
        return True
    # tolerate alternate spellings like 'no-helmet'/'nohelmet'/'helmet-no'
    return ("no" in n) and ("helmet" in n)


def _is_plain_helmet(det: dict) -> bool:
    """True for a compliant 'helmet' class (NOT 'no-helmet'). Never a violation."""
    n = _normalize(det.get("class_name", ""))
    return n == "helmet"


def _bbox_center(bbox) -> Optional[tuple]:
    try:
        x1, y1, x2, y2 = bbox
        return ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)
    except Exception:
        return None


def _nearest_plate_bbox(rider_bbox, detections) -> Optional[list]:
    """Return the bbox of the 'number-plate' detection nearest the rider box.

    Distance is between box centers; ties broken by first occurrence. Returns
    None if there are no plate detections.
    """
    rc = _bbox_center(rider_bbox)
    if rc is None:
        return None
    best_bbox = None
    best_d2 = None
    for det in detections or []:
        if _normalize(det.get("class_name", "")) != "number-plate":
            continue
        pbbox = det.get("bbox")
        pc = _bbox_center(pbbox)
        if pc is None:
            continue
        d2 = (pc[0] - rc[0]) ** 2 + (pc[1] - rc[1]) ** 2
        if best_d2 is None or d2 < best_d2:
            best_d2 = d2
            best_bbox = pbbox
    return best_bbox


class HelmetDetector:
    """Single-frame no-helmet violation detector (Mechanism A)."""

    violation_type = "helmet"
    mechanism = "A"
    requires_video = False

    def detect(self, ctx: FrameContext) -> list[ViolationCandidate]:
        candidates: list[ViolationCandidate] = []
        try:
            detections = ctx.detections or []
            for det in detections:
                if not _is_no_helmet(det):
                    continue
                bbox = det.get("bbox")
                try:
                    strength = float(det.get("confidence", 0.0))
                except Exception:
                    strength = 0.0

                cand = ViolationCandidate(
                    violation_type="helmet",
                    evidence_strength=strength,
                    bbox=bbox,
                    mechanism="A",
                    vlm_lead_only=False,
                    note="no-helmet rider (dedicated YOLO)",
                )
                if ctx.frame is not None and bbox is not None:
                    cand.evidence_frames = [(ctx.frame, "no_helmet")]
                elif ctx.image_path:
                    cand.evidence_frames = [(ctx.image_path, "no_helmet")]

                # Attach nearest plate OCR if a lookup is available.
                if ctx.plate_lookup is not None:
                    try:
                        plate_bbox = _nearest_plate_bbox(bbox, detections)
                        if plate_bbox is not None:
                            text, conf, source, valid = ctx.plate_lookup(plate_bbox)
                            cand.plate_text = text
                            cand.plate_confidence = float(conf or 0.0)
                            cand.plate_source = source
                            cand.plate_valid = bool(valid)
                            cand.extra["plate_bbox"] = plate_bbox
                    except Exception as exc:  # noqa: BLE001
                        cand.note += f" (plate lookup failed: {exc})"

                candidates.append(cand)
        except Exception as exc:  # noqa: BLE001 - never raise out of detect()
            print(f"[helmet_detector] detect failed: {exc}")
        return candidates


# Self-register into the global registry.
from src.detection.registry import register  # noqa: E402

register(HelmetDetector())


# --------------------------------------------------------------------------- #
# Self-test (python src/detection/detectors/helmet_detector.py -> "PASS")
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    det = HelmetDetector()
    assert det.violation_type == "helmet"
    assert det.mechanism == "A"
    assert det.requires_video is False

    # (a) POSITIVE: one no-helmet det conf 0.82 + a plate -> exactly 1 candidate.
    plate_calls = {"n": 0}

    def fake_plate_lookup(bbox):
        plate_calls["n"] += 1
        return ("KA01AB1234", 0.91, "easyocr", True)

    pos_ctx = FrameContext(
        detections=[
            {"class_name": "no-helmet", "confidence": 0.82,
             "bbox": [100, 50, 160, 110], "class_id": 2, "source": "helmet_model"},
            {"class_name": "number-plate", "confidence": 0.77,
             "bbox": [110, 180, 150, 210], "class_id": 3, "source": "helmet_model"},
            {"class_name": "bike", "confidence": 0.88,
             "bbox": [90, 40, 170, 260], "class_id": 0, "source": "helmet_model"},
        ],
        timestamp="2026-06-20T10:00:00",
        plate_lookup=fake_plate_lookup,
    )
    out = det.detect(pos_ctx)
    assert len(out) == 1, f"expected 1 helmet candidate, got {len(out)}"
    c = out[0].clamp()
    assert c.violation_type == "helmet", c.violation_type
    assert abs(c.evidence_strength - 0.82) < 1e-6, c.evidence_strength
    assert 0.0 <= c.evidence_strength <= 1.0
    assert c.vlm_lead_only is False
    assert c.cannot_tell is False
    assert c.mechanism == "A"
    assert c.bbox == [100, 50, 160, 110], c.bbox
    # plate attached from nearest number-plate box
    assert plate_calls["n"] == 1, plate_calls
    assert c.plate_text == "KA01AB1234", c.plate_text
    assert abs(c.plate_confidence - 0.91) < 1e-6
    assert c.plate_source == "easyocr"
    assert c.plate_valid is True

    # POSITIVE-2: two no-helmet riders -> exactly 2 candidates, no plate_lookup.
    multi_ctx = FrameContext(
        detections=[
            {"class_name": "No_Helmet", "confidence": 0.71,
             "bbox": [10, 10, 40, 40], "class_id": 2, "source": "helmet_model"},
            {"class_name": "no-helmet", "confidence": 0.66,
             "bbox": [300, 10, 340, 40], "class_id": 2, "source": "helmet_model"},
        ],
        timestamp="2026-06-20T10:00:01",
    )
    multi = det.detect(multi_ctx)
    assert len(multi) == 2, f"expected 2 candidates, got {len(multi)}"
    assert all(mc.violation_type == "helmet" for mc in multi)
    assert all(mc.plate_text is None for mc in multi)  # no lookup -> no plate

    # (b) NEGATIVE: only a compliant 'helmet' det -> 0 candidates.
    neg_ctx = FrameContext(
        detections=[
            {"class_name": "helmet", "confidence": 0.95,
             "bbox": [100, 50, 160, 110], "class_id": 1, "source": "helmet_model"},
            {"class_name": "bike", "confidence": 0.90,
             "bbox": [90, 40, 170, 260], "class_id": 0, "source": "helmet_model"},
            {"class_name": "number-plate", "confidence": 0.80,
             "bbox": [110, 180, 150, 210], "class_id": 3, "source": "helmet_model"},
        ],
        timestamp="2026-06-20T10:00:02",
        plate_lookup=fake_plate_lookup,
    )
    assert det.detect(neg_ctx) == [], "compliant helmet must not produce a violation"

    # NEGATIVE-2: empty context -> 0 candidates.
    assert det.detect(FrameContext(detections=[], timestamp="2026-06-20T10:00:03")) == []

    # Guard: a 'no-helmet' from a non-helmet source must be ignored.
    wrong_src = FrameContext(
        detections=[{"class_name": "no-helmet", "confidence": 0.99,
                     "bbox": [0, 0, 5, 5], "class_id": 2, "source": "coco_model"}],
        timestamp="2026-06-20T10:00:04",
    )
    assert det.detect(wrong_src) == [], "no-helmet must come from helmet_model"

    print("PASS")
