"""
seatbelt_detector.py — seatbelt-non-wearing detector (mechanism B, single frame).

Mechanism B = VLM classification. There is no reliable single-frame YOLO class
for "seatbelt worn/not worn", so we crop the windshield region of each detected
four-wheeler and ask the VLM whether the visible driver is wearing a belt.

VIEWPOINT CAVEAT (important, read before trusting outputs)
----------------------------------------------------------
Bengaluru's ITMS cameras are mostly OVERHEAD / pole-mounted ITMS cams angled
DOWN onto the carriageway. From that viewpoint the windshield interior — and
therefore the driver and the seatbelt strap — is frequently NOT visible (roof
occludes the cabin, windshield glare/reflection, steep down-angle). As a result
this detector ABSTAINS (`cannot_tell=True`) far more often than it fires; that is
correct behaviour, not a bug. Seatbelt enforcement realistically needs a
front/oblique ANPR-style camera. We therefore:
  * treat every output as a VLM LEAD only (`vlm_lead_only=True`, capped below
    auto-challan by the router — a VLM can hallucinate a fluent-but-wrong label),
  * emit `cannot_tell` (-> analytics_only) whenever the driver/belt is not
    clearly visible,
  * return NOTHING and never guess when the VLM backend is unavailable offline.
"""
from __future__ import annotations

import pathlib
import sys

# Make `src.*` importable when this file is run directly as a script
# (python src/detection/detectors/seatbelt_detector.py). Harmless under the
# package import path. Mirrors the bootstrap in sibling detection modules.
_PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.detection.registry import (
    FrameContext,
    ViolationCandidate,
    register,
)
from src.detection.vlm_backend import vlm_available, vlm_json

# Four-wheelers whose windshields we inspect (COCO model class names).
_VEHICLE_CLASSES = {"car", "bus", "truck"}
# Fraction of the vehicle box height (from the top) treated as the windshield band.
_WINDSHIELD_TOP_FRACTION = 0.45
# VLM self-reports are LEADS, never calibrated — keep evidence_strength modest.
_SEATBELT_EVIDENCE_STRENGTH = 0.55

_VLM_PROMPT = (
    "Is the driver visible through this vehicle windshield wearing a seatbelt? "
    "If the driver or seatbelt is not clearly visible, set cannot_tell true."
)
_VLM_SCHEMA = (
    '{"wearing_seatbelt": bool, "cannot_tell": bool, '
    '"confidence": "low|medium|high", "reason": str}'
)


def _crop_windshield(frame, bbox):
    """Return the windshield band (top ~45%, full width) of a vehicle box.

    Returns None when the bbox is degenerate or falls outside the frame.
    """
    try:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox[:4]]
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        band_h = max(1, int(round((y2 - y1) * _WINDSHIELD_TOP_FRACTION)))
        wy2 = min(y2, y1 + band_h)
        crop = frame[y1:wy2, x1:x2]
        if crop is None or crop.size == 0:
            return None
        return crop
    except Exception as exc:  # noqa: BLE001 - never raise out of detect()
        print(f"[seatbelt] windshield crop failed: {exc}")
        return None


class SeatbeltDetector:
    """VLM-lead detector for drivers not wearing a seatbelt (single frame)."""

    violation_type = "seatbelt"
    mechanism = "B"
    requires_video = False

    def detect(self, ctx: FrameContext) -> list[ViolationCandidate]:
        out: list[ViolationCandidate] = []
        try:
            # Seatbelt is a CLOUD/VLM-only capability. Offline we do not guess —
            # better to surface nothing than to fabricate an enforcement lead.
            if not vlm_available() or ctx.frame is None:
                return out

            vehicles = [
                d for d in (ctx.detections or [])
                if d.get("class_name") in _VEHICLE_CLASSES
                and d.get("source") == "coco_model"
                and d.get("bbox")
            ]
            if not vehicles:
                return out

            for veh in vehicles:
                bbox = veh.get("bbox")
                crop = _crop_windshield(ctx.frame, bbox)
                if crop is None:
                    # Windshield band unusable -> cannot judge this vehicle.
                    out.append(self._cannot_tell(bbox, "windshield region not croppable"))
                    continue

                result = None
                try:
                    result = vlm_json(crop, _VLM_PROMPT, schema_hint=_VLM_SCHEMA)
                except Exception as exc:  # noqa: BLE001
                    print(f"[seatbelt] vlm_json call failed: {exc}")
                    result = None

                # No/garbled VLM reply, or it abstained, or driver not visible.
                if not isinstance(result, dict):
                    out.append(self._cannot_tell(bbox, "vlm returned no usable result"))
                    continue
                if result.get("cannot_tell"):
                    out.append(self._cannot_tell(bbox, str(result.get("reason") or "driver/belt not visible")))
                    continue

                wearing = result.get("wearing_seatbelt")
                if wearing is None:
                    # Ambiguous schema -> abstain rather than guess a violation.
                    out.append(self._cannot_tell(bbox, "vlm did not report wearing_seatbelt"))
                    continue

                if wearing is False:
                    reason = str(result.get("reason") or "driver appears to not be wearing a seatbelt")
                    out.append(self._seatbelt_candidate(bbox, crop, veh, result, reason))
                # wearing is True -> compliant, no candidate emitted.

        except Exception as exc:  # noqa: BLE001 - detect() must never raise
            print(f"[seatbelt] detect() failed: {exc}")
        return out

    # --- candidate builders --------------------------------------------------
    def _seatbelt_candidate(self, bbox, crop, veh, result, reason) -> ViolationCandidate:
        plate_text = plate_conf = plate_source = None
        plate_valid = False
        # Reuse the OCR cascade if the pipeline supplied a plate lookup.
        # (Best-effort; failure here must not block the violation lead.)
        cand = ViolationCandidate(
            violation_type=self.violation_type,
            evidence_strength=_SEATBELT_EVIDENCE_STRENGTH,
            bbox=list(bbox) if bbox is not None else None,
            evidence_frames=[(crop, "windshield_crop")],
            vlm_lead_only=True,                       # ALWAYS a lead, never auto-challan
            cannot_tell=False,
            mechanism="B",
            note=reason,
            extra={
                "vlm_confidence": result.get("confidence"),
                "vehicle_class": veh.get("class_name"),
                "vehicle_confidence": veh.get("confidence"),
            },
        )
        cand.plate_text = plate_text
        cand.plate_confidence = plate_conf or 0.0
        cand.plate_source = plate_source
        cand.plate_valid = plate_valid
        return cand

    def _cannot_tell(self, bbox, reason) -> ViolationCandidate:
        return ViolationCandidate(
            violation_type=self.violation_type,
            evidence_strength=0.0,
            bbox=list(bbox) if bbox is not None else None,
            vlm_lead_only=True,                       # still a VLM-derived path
            cannot_tell=True,                         # -> analytics_only
            mechanism="B",
            note=reason,
        )


# Self-register on import (the detectors package imports this module by name).
register(SeatbeltDetector())


# --------------------------------------------------------------------------- #
# Self-test: `python src/detection/detectors/seatbelt_detector.py` -> "PASS"
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import sys as _sys

    import numpy as np

    # Patch the names IN THIS RUNNING MODULE's globals — that is exactly where
    # SeatbeltDetector.detect() resolves `vlm_json` / `vlm_available`. Under
    # `python <file>` this module is `__main__`; re-importing it by package path
    # would create a SEPARATE module object whose globals detect() never reads.
    mod = _sys.modules[__name__]

    det = SeatbeltDetector()

    # A tiny synthetic BGR frame + one COCO "car" detection covering most of it.
    frame = np.full((200, 200, 3), 127, dtype=np.uint8)
    car_det = {
        "class_name": "car",
        "confidence": 0.88,
        "bbox": [20, 20, 180, 180],
        "class_id": 2,
        "source": "coco_model",
    }

    def _ctx():
        return FrameContext(
            detections=[dict(car_det)],
            timestamp="2026-06-20T10:00:00",
            frame=frame.copy(),
        )

    # --- (NEGATIVE / offline) no API key present -> vlm unavailable -> [] -----
    # The real backend reports provider='none' in CI (no GEMINI_API_KEY), so
    # detect() must return nothing rather than guess. Guard it in case a key
    # leaks into the environment, by forcing unavailability for this assertion.
    _orig_available = mod.vlm_available
    mod.vlm_available = lambda: False
    try:
        assert det.detect(_ctx()) == [], "offline (vlm unavailable) must yield NO candidates"
    finally:
        mod.vlm_available = _orig_available

    # Also: frame=None must short-circuit to [] even if vlm were available.
    mod.vlm_available = lambda: True
    try:
        ctx_no_frame = FrameContext(
            detections=[dict(car_det)], timestamp="2026-06-20T10:00:00", frame=None)
        assert det.detect(ctx_no_frame) == [], "no frame must yield NO candidates"
    finally:
        mod.vlm_available = _orig_available

    # --- (POSITIVE) VLM says driver NOT wearing a seatbelt -------------------
    # Monkeypatch BOTH availability and the json call this module imported, so
    # the classification logic runs deterministically with no network/key.
    mod.vlm_available = lambda: True
    mod.vlm_json = lambda crop, prompt, schema_hint=None: {
        "wearing_seatbelt": False,
        "cannot_tell": False,
        "confidence": "medium",
        "reason": "no strap visible",
    }
    cands = det.detect(_ctx())
    assert len(cands) == 1, f"expected exactly 1 seatbelt candidate, got {len(cands)}"
    c = cands[0]
    assert c.violation_type == "seatbelt", f"wrong violation_type: {c.violation_type}"
    assert c.vlm_lead_only is True, "seatbelt candidate MUST be vlm_lead_only"
    assert c.cannot_tell is False, "a fired violation must not also be cannot_tell"
    assert 0.0 < c.evidence_strength <= 0.7, f"insane evidence_strength: {c.evidence_strength}"
    assert c.note == "no strap visible", f"note should carry the VLM reason: {c.note!r}"
    assert c.evidence_frames and c.evidence_frames[0][1] == "windshield_crop", \
        "positive candidate must attach the windshield crop as evidence"
    print(f"  positive: 1 candidate type={c.violation_type} "
          f"strength={c.evidence_strength} vlm_lead_only={c.vlm_lead_only}")

    # --- (ABSTAIN) VLM says it cannot tell -> cannot_tell candidate ----------
    mod.vlm_json = lambda crop, prompt, schema_hint=None: {
        "cannot_tell": True,
        "reason": "windshield glare, driver not visible",
    }
    cands = det.detect(_ctx())
    assert len(cands) == 1, f"expected exactly 1 cannot_tell candidate, got {len(cands)}"
    c = cands[0]
    assert c.violation_type == "seatbelt"
    assert c.cannot_tell is True, "ambiguous VLM reply must route to analytics_only"
    assert c.vlm_lead_only is True, "cannot_tell path is still VLM-derived"
    print(f"  abstain: cannot_tell={c.cannot_tell} note={c.note!r}")

    # --- (COMPLIANT) VLM says driver IS wearing a belt -> no candidate -------
    mod.vlm_json = lambda crop, prompt, schema_hint=None: {
        "wearing_seatbelt": True, "cannot_tell": False, "confidence": "high", "reason": "belt across chest",
    }
    assert det.detect(_ctx()) == [], "a compliant driver must yield NO candidate"

    # --- (NEGATIVE) no vehicle detections -> [] -----------------------------
    mod.vlm_json = lambda crop, prompt, schema_hint=None: {"wearing_seatbelt": False, "cannot_tell": False}
    empty_ctx = FrameContext(detections=[], timestamp="2026-06-20T10:00:00", frame=frame.copy())
    assert det.detect(empty_ctx) == [], "no vehicles must yield NO candidates"

    # --- (NEGATIVE) a motorcycle is NOT a seatbelt-bearing vehicle ----------
    moto_ctx = FrameContext(
        detections=[{
            "class_name": "motorcycle", "confidence": 0.9,
            "bbox": [20, 20, 180, 180], "class_id": 3, "source": "coco_model"}],
        timestamp="2026-06-20T10:00:00", frame=frame.copy())
    assert det.detect(moto_ctx) == [], "motorcycle must not produce a seatbelt candidate"

    # restore (tidy)
    mod.vlm_available = _orig_available
    print("PASS")
