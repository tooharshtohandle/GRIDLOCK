"""
triple_riding_detector.py — Mechanism B (VLM-lead) detector for triple riding.

Triple riding (3+ persons on a two-wheeler) is hard to settle from boxes alone:
overlapping person detections on/around a motorcycle are noisy, and a pillion +
a leaning pedestrian look identical to a 3-up load. So this detector treats the
count as a LEAD, never auto-challan evidence:

    PRIMARY  : if a VLM is available and we have a frame, crop the (expanded)
               two-wheeler box and ask the VLM to count riders. Its self-report
               is capped downstream (vlm_lead_only=True). cannot_tell -> abstain.
    FALLBACK : no VLM / no frame -> assign each PERSON box to AT MOST ONE bike
               (nearest by IoU / centre distance) and only if it is actually ON
               that bike (IoU>0 or bottom-centre inside the bike box). A bike with
               3+ uniquely-assigned riders -> candidate, still vlm_lead_only=True.
               A shared crowd cannot be double-counted across bikes, oversized
               'bike' boxes (> 50% frame) are ignored, and the count is capped.

Both paths emit ViolationCandidate(violation_type="triple_riding",
vlm_lead_only=True). We NEVER fabricate: if we cannot judge we emit
cannot_tell=True (routes to analytics_only) or simply nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

# Allow `python src/detection/detectors/triple_riding_detector.py` to import the
# `src.*` package by putting the project root on sys.path when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# VLM backend is imported at module level so the self-test can monkeypatch the
# module-global `vlm_json` / `vlm_available` names directly.
try:
    from src.detection.vlm_backend import vlm_available, vlm_json
except Exception as _exc:  # noqa: BLE001 - degrade to geometric-only if backend missing
    print(f"[triple_riding] vlm_backend unavailable, geometric-only: {_exc}")

    def vlm_available() -> bool:  # type: ignore
        return False

    def vlm_json(*_a, **_k):  # type: ignore
        return None

from src.detection.registry import FrameContext, ViolationCandidate

_BIKE_CLASSES = {"bike", "motorcycle"}
_PERSON_CLASSES = {"person"}


# --------------------------------------------------------------------------- #
# Geometry helpers (single-responsibility, no external deps)
# --------------------------------------------------------------------------- #
def _box_center(box) -> tuple:
    x1, y1, x2, y2 = box[:4]
    return ((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0)


def _iou(a, b) -> float:
    """Intersection-over-union of two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _expand_box(box, scale: float, frame_shape: Optional[tuple] = None) -> list:
    """Return box expanded about its centre by `scale` (1.5 => +50%), clamped to frame."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    hw = (x2 - x1) * scale / 2.0
    hh = (y2 - y1) * scale / 2.0
    nx1, ny1, nx2, ny2 = cx - hw, cy - hh, cx + hw, cy + hh
    if frame_shape is not None:
        h, w = frame_shape[0], frame_shape[1]
        nx1, nx2 = max(0.0, nx1), min(float(w), nx2)
        ny1, ny2 = max(0.0, ny1), min(float(h), ny2)
    return [int(nx1), int(ny1), int(nx2), int(ny2)]


def _point_in_box(px, py, box) -> bool:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return (x1 <= px <= x2) and (y1 <= py <= y2)


def _person_on_bike(person_box, bike_box) -> bool:
    """A person counts as ON the bike only if it ACTUALLY overlaps the bike box
    (IoU>0) OR its bottom-centre (where a rider's seat contact would be) falls
    inside the bike box. A mere proximity gate (e.g. a 1.5x-expanded box) is NOT
    enough — that swept up nearby pedestrians and caused false positives."""
    if _iou(person_box, bike_box) > 0.0:
        return True
    # Bottom-centre of the person: x mid, y at the box bottom (feet/seat line).
    x1, _y1, x2, y2 = [float(v) for v in person_box[:4]]
    bcx, bcy = (x1 + x2) / 2.0, y2
    return _point_in_box(bcx, bcy, bike_box)


def _bike_overlap_score(person_box, bike_box) -> float:
    """How strongly a person is associated with a bike, for nearest-bike
    assignment. IoU when boxes overlap; otherwise the negative centre-to-centre
    distance (so 'closest' still wins among on-bike candidates). 0.0 means 'not
    on this bike at all' and must be filtered by `_person_on_bike` first."""
    iou = _iou(person_box, bike_box)
    if iou > 0.0:
        return iou
    pcx, pcy = _box_center(person_box)
    bcx, bcy = _box_center(bike_box)
    dist = ((pcx - bcx) ** 2 + (pcy - bcy) ** 2) ** 0.5
    return -dist


def assign_persons_to_bikes(bike_boxes, person_boxes, *, max_count: int = 6) -> dict:
    """Assign each PERSON to AT MOST ONE bike — the one it is most strongly
    associated with (highest IoU, else nearest centre) AMONG bikes it is actually
    ON (`_person_on_bike`). Returns {bike_index: rider_count}, each count capped
    at `max_count`. A person never contributes to more than one bike, so a shared
    crowd cannot be double/triple-counted."""
    counts = {i: 0 for i in range(len(bike_boxes))}
    for pb in person_boxes:
        best_idx, best_score = None, None
        for i, bb in enumerate(bike_boxes):
            if not _person_on_bike(pb, bb):
                continue
            score = _bike_overlap_score(pb, bb)
            if best_score is None or score > best_score:
                best_idx, best_score = i, score
        if best_idx is not None:
            counts[best_idx] += 1
    return {i: min(c, max_count) for i, c in counts.items()}


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class TripleRidingDetector:
    """Mechanism B: VLM-lead rider counting (geometric fallback). Single frame."""

    violation_type = "triple_riding"
    mechanism = "B"
    requires_video = False

    # Crop is expanded a little so the VLM sees full bodies, not just the seat.
    _CROP_SCALE = 1.4
    _VLM_PROMPT = "Count the number of people riding this two-wheeler/motorcycle."
    _VLM_SCHEMA = '{"count": int, "confidence": "low|medium|high", "cannot_tell": bool}'

    # A real two-wheeler box never covers most of the frame. Anything larger than
    # this fraction of the frame area is almost certainly a bad/oversized box that
    # would swallow the whole scene (and every pedestrian in it) — ignore it.
    _MAX_BIKE_FRAME_FRAC = 0.5
    # Cap the geometric rider count at a sane maximum (no 'count=12' leads).
    _MAX_GEOMETRIC_RIDERS = 6

    # --- helpers ----------------------------------------------------------- #
    def _bike_boxes(self, detections) -> list:
        out = []
        for d in detections or []:
            try:
                if str(d.get("class_name", "")).lower() in _BIKE_CLASSES:
                    out.append(d)
            except Exception:  # noqa: BLE001
                continue
        return out

    def _person_boxes(self, detections) -> list:
        out = []
        for d in detections or []:
            try:
                if str(d.get("class_name", "")).lower() in _PERSON_CLASSES:
                    out.append(d.get("bbox"))
            except Exception:  # noqa: BLE001
                continue
        return [b for b in out if b]

    def _frame_area(self, ctx) -> Optional[float]:
        """Pixel area of the frame, if known (from ctx.frame). None otherwise."""
        try:
            if ctx.frame is not None and getattr(ctx.frame, "shape", None):
                h, w = ctx.frame.shape[0], ctx.frame.shape[1]
                if h > 0 and w > 0:
                    return float(h) * float(w)
        except Exception:  # noqa: BLE001
            pass
        return None

    def _bike_too_large(self, bike_box, frame_area: Optional[float]) -> bool:
        """True if the bike box covers > _MAX_BIKE_FRAME_FRAC of the frame — an
        absurd 'bike' that would swallow the whole scene. Only enforced when the
        frame area is known."""
        if frame_area is None or frame_area <= 0:
            return False
        try:
            x1, y1, x2, y2 = [float(v) for v in bike_box[:4]]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            return area > self._MAX_BIKE_FRAME_FRAC * frame_area
        except Exception:  # noqa: BLE001
            return False

    def _crop(self, frame, bike_box):
        """Crop the expanded bike box from the frame; None if degenerate."""
        try:
            x1, y1, x2, y2 = _expand_box(bike_box, self._CROP_SCALE, frame.shape)
            if x2 <= x1 or y2 <= y1:
                return None
            crop = frame[y1:y2, x1:x2]
            return crop if getattr(crop, "size", 0) > 0 else None
        except Exception as exc:  # noqa: BLE001
            print(f"[triple_riding] crop failed: {exc}")
            return None

    def _plate_for(self, ctx, bike_box):
        """Best-effort plate via the OCR cascade; never raises."""
        try:
            if ctx.plate_lookup is None:
                return (None, 0.0, None, False)
            res = ctx.plate_lookup(bike_box)
            if not res:
                return (None, 0.0, None, False)
            text, conf, source, is_valid = res
            return (text, float(conf or 0.0), source, bool(is_valid))
        except Exception as exc:  # noqa: BLE001
            print(f"[triple_riding] plate lookup failed: {exc}")
            return (None, 0.0, None, False)

    def _candidate(self, ctx, bike_box, *, evidence_strength, count,
                   cannot_tell=False, source, note):
        plate_text, plate_conf, plate_src, plate_valid = self._plate_for(ctx, bike_box)
        frames = []
        if ctx.frame is not None:
            crop = self._crop(ctx.frame, bike_box)
            if crop is not None:
                frames.append((crop, "triple_riding_crop"))
        elif ctx.image_path:
            frames.append((ctx.image_path, "triple_riding_source"))
        return ViolationCandidate(
            violation_type=self.violation_type,
            evidence_strength=float(evidence_strength),
            bbox=list(bike_box),
            plate_text=plate_text,
            plate_confidence=plate_conf,
            plate_source=plate_src,
            plate_valid=plate_valid,
            evidence_frames=frames,
            vlm_lead_only=True,                 # ALWAYS — VLM/geometric count is a lead
            cannot_tell=cannot_tell,
            mechanism=self.mechanism,
            note=note,
            extra={"rider_count": count, "decision_source": source},
        )

    # --- main -------------------------------------------------------------- #
    def detect(self, ctx: FrameContext) -> list:
        candidates: list = []
        try:
            bikes = self._bike_boxes(ctx.detections)
            if not bikes:
                return candidates
            frame_area = self._frame_area(ctx)
            # Drop absurdly large 'bike' boxes that would swallow the whole scene.
            bikes = [b for b in bikes
                     if b.get("bbox") and not self._bike_too_large(b.get("bbox"), frame_area)]
            if not bikes:
                return candidates

            use_vlm = False
            try:
                use_vlm = bool(vlm_available()) and ctx.frame is not None
            except Exception as exc:  # noqa: BLE001
                print(f"[triple_riding] vlm_available check failed: {exc}")
                use_vlm = False

            if use_vlm:
                # PRIMARY path unchanged: VLM judges each (cropped) bike on its own.
                for bike in bikes:
                    bike_box = bike.get("bbox")
                    cand = self._detect_vlm(ctx, bike_box)
                    if cand is not None:
                        candidates.append(cand)
            else:
                # FALLBACK: assign each person to AT MOST ONE bike, then emit a
                # candidate per bike with >=3 assigned riders. Shared pedestrians
                # in a crowd cannot be double/triple-counted across bikes.
                person_boxes = self._person_boxes(ctx.detections)
                bike_boxes = [b.get("bbox") for b in bikes]
                counts = assign_persons_to_bikes(
                    bike_boxes, person_boxes, max_count=self._MAX_GEOMETRIC_RIDERS)
                for i, bike in enumerate(bikes):
                    cand = self._detect_geometric(ctx, bike.get("bbox"), counts.get(i, 0))
                    if cand is not None:
                        candidates.append(cand)
        except Exception as exc:  # noqa: BLE001 - never raise out of detect()
            print(f"[triple_riding] detect failed: {exc}")
        return candidates

    # --- PRIMARY: VLM ------------------------------------------------------ #
    def _detect_vlm(self, ctx, bike_box):
        crop = self._crop(ctx.frame, bike_box)
        if crop is None:
            return None
        try:
            result = vlm_json(crop, self._VLM_PROMPT, schema_hint=self._VLM_SCHEMA)
        except Exception as exc:  # noqa: BLE001
            print(f"[triple_riding] vlm_json failed: {exc}")
            result = None

        if not isinstance(result, dict):
            # VLM available but gave nothing usable -> abstain, don't fabricate.
            return self._candidate(
                ctx, bike_box, evidence_strength=0.0, count=None,
                cannot_tell=True, source="vlm_unparsable",
                note="VLM returned no parsable count; cannot tell")

        if result.get("cannot_tell"):
            return self._candidate(
                ctx, bike_box, evidence_strength=0.0, count=result.get("count"),
                cannot_tell=True, source="vlm",
                note="VLM could not determine rider count")

        try:
            count = int(result.get("count"))
        except (TypeError, ValueError):
            return self._candidate(
                ctx, bike_box, evidence_strength=0.0, count=None,
                cannot_tell=True, source="vlm_no_count",
                note="VLM omitted a numeric count; cannot tell")

        if count >= 3:
            conf = str(result.get("confidence", "")).lower()
            # ~0.6 lead; nudge a touch by the VLM's own self-rated confidence.
            strength = {"high": 0.65, "medium": 0.60, "low": 0.55}.get(conf, 0.6)
            return self._candidate(
                ctx, bike_box, evidence_strength=strength, count=count,
                source="vlm",
                note=f"VLM counted {count} riders (conf={conf or 'n/a'})")
        # <3 riders -> no violation (and not an abstention).
        return None

    # --- FALLBACK: geometric ---------------------------------------------- #
    def _detect_geometric(self, ctx, bike_box, count):
        """Emit a lead if `count` (persons assigned to THIS bike only) is >=3."""
        if not bike_box:
            return None
        if count >= 3:
            # 3 exactly is the borderline case (occlusion-prone) -> weaker lead.
            strength = 0.55 if count == 3 else 0.65
            return self._candidate(
                ctx, bike_box, evidence_strength=strength, count=count,
                source="geometric",
                note=f"{count} person boxes on two-wheeler")
        return None


# --- self-register ------------------------------------------------------- #
from src.detection.registry import register  # noqa: E402

register(TripleRidingDetector())


# --------------------------------------------------------------------------- #
# Self-test: runnable as `python src/detection/detectors/triple_riding_detector.py`
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import numpy as np

    from src.detection.registry import FrameContext as FC

    def _det(class_name, bbox, source="coco_model", conf=0.9):
        return {"class_name": class_name, "confidence": conf, "bbox": bbox,
                "class_id": 0, "source": source}

    # ---- (a) POSITIVE geometric: 1 bike + 3 persons overlapping ---------- #
    bike = _det("motorcycle", [100, 100, 200, 260], source="coco_model")
    p1 = _det("person", [110, 60, 160, 180])    # overlaps bike
    p2 = _det("person", [140, 70, 190, 200])    # overlaps bike
    p3 = _det("person", [120, 50, 175, 190])    # overlaps bike
    ctx_pos = FC(detections=[bike, p1, p2, p3], timestamp="2026-06-20T10:00:00")
    det = TripleRidingDetector()
    out_pos = det.detect(ctx_pos)
    assert len(out_pos) == 1, f"expected 1 candidate, got {len(out_pos)}"
    c = out_pos[0]
    assert c.violation_type == "triple_riding", c.violation_type
    assert c.vlm_lead_only is True, "must be lead-only (never auto-challan)"
    assert c.cannot_tell is False
    assert 0.0 < c.evidence_strength <= 1.0, c.evidence_strength
    assert abs(c.evidence_strength - 0.55) < 1e-6, c.evidence_strength  # exactly 3 -> 0.55
    assert c.extra.get("rider_count") == 3, c.extra
    print("  [a] geometric positive (3 riders) ->", c.evidence_strength, "PASS")

    # 4 riders -> stronger 0.65
    p4 = _det("person", [150, 80, 200, 210])
    ctx_four = FC(detections=[bike, p1, p2, p3, p4], timestamp="2026-06-20T10:00:00")
    out_four = det.detect(ctx_four)
    assert len(out_four) == 1 and abs(out_four[0].evidence_strength - 0.65) < 1e-6, \
        out_four
    print("  [a'] geometric positive (4 riders) -> 0.65 PASS")

    # ---- (b) NEGATIVE geometric: 1 bike + 1 person ---------------------- #
    ctx_neg = FC(detections=[bike, p1], timestamp="2026-06-20T10:00:00")
    out_neg = det.detect(ctx_neg)
    assert len(out_neg) == 0, f"expected 0 candidates, got {len(out_neg)}"
    print("  [b] geometric negative (1 rider) -> 0 candidates PASS")

    # No bikes at all -> nothing.
    assert det.detect(FC(detections=[p1, p2], timestamp="t")) == []
    print("  [b'] no two-wheeler -> 0 candidates PASS")

    # ---- VLM path: monkeypatch vlm_available + vlm_json ------------------ #
    # `det.detect` resolves vlm_available/vlm_json as globals of THIS running
    # module. Under `python <file>.py` that module is __main__, so patch here
    # (importing the package path would patch a *different* module object).
    import sys as _sys
    mod = _sys.modules[__name__]

    tiny_frame = np.zeros((300, 300, 3), dtype="uint8")
    mod.vlm_available = lambda: True  # force VLM branch

    # (c) VLM says count>=3 -> exactly one triple_riding candidate.
    mod.vlm_json = lambda *a, **k: {"count": 4, "confidence": "high",
                                    "cannot_tell": False}
    ctx_vlm = FC(detections=[bike], timestamp="t", frame=tiny_frame)
    out_vlm = det.detect(ctx_vlm)
    assert len(out_vlm) == 1, out_vlm
    cv = out_vlm[0]
    assert cv.violation_type == "triple_riding" and cv.vlm_lead_only is True
    assert cv.cannot_tell is False and cv.extra.get("rider_count") == 4
    assert abs(cv.evidence_strength - 0.65) < 1e-6, cv.evidence_strength  # high conf
    assert cv.extra.get("decision_source") == "vlm"
    print("  [c] VLM positive (count=4, high) -> 0.65 PASS")

    # (c') VLM count below 3 -> no candidate (and not an abstention).
    mod.vlm_json = lambda *a, **k: {"count": 2, "confidence": "high",
                                    "cannot_tell": False}
    assert det.detect(FC(detections=[bike], timestamp="t", frame=tiny_frame)) == []
    print("  [c'] VLM count=2 -> 0 candidates PASS")

    # (d) VLM cannot_tell -> a cannot_tell candidate (analytics_only).
    mod.vlm_json = lambda *a, **k: {"count": None, "confidence": "low",
                                    "cannot_tell": True}
    out_ct = det.detect(FC(detections=[bike], timestamp="t", frame=tiny_frame))
    assert len(out_ct) == 1 and out_ct[0].cannot_tell is True, out_ct
    assert out_ct[0].vlm_lead_only is True and out_ct[0].evidence_strength == 0.0
    print("  [d] VLM cannot_tell -> cannot_tell candidate PASS")

    # (e) VLM returns garbage (None) -> abstain, never fabricate.
    mod.vlm_json = lambda *a, **k: None
    out_g = det.detect(FC(detections=[bike], timestamp="t", frame=tiny_frame))
    assert len(out_g) == 1 and out_g[0].cannot_tell is True, out_g
    print("  [e] VLM unparsable -> cannot_tell candidate PASS")

    # ===================================================================== #
    # ADVERSARIAL REGRESSION (audit false-positive: crowd double-counting)   #
    # The geometric fallback used a generous 1.5x box gate and counted every  #
    # nearby person PER bike independently, so a crowd of pedestrians near    #
    # several bikes was double/triple-counted -> multiple false candidates    #
    # (reproduced: 3 motorcycles + 5 pedestrians -> 3 candidates, 5/4/5).    #
    # Force the GEOMETRIC path (no VLM, no frame) for these.                  #
    # ===================================================================== #
    mod.vlm_available = lambda: False

    # (g) 3 distinct bikes + 5 pedestrians standing AROUND/BELOW them (beside,
    #     not stacked on a seat). NONE is genuinely triple-riding -> 0 candidates.
    #     These exact coords reproduce the audit's over-count: the OLD 1.5x-gate
    #     fallback swept this crowd into MULTIPLE bikes (per-bike counts ~4/5/0,
    #     i.e. >=2 false candidates) even though NO pedestrian overlaps any bike.
    g_b1 = _det("motorcycle", [200, 100, 240, 160])
    g_b2 = _det("motorcycle", [250, 100, 290, 160])
    g_b3 = _det("motorcycle", [300, 100, 340, 160])
    g_peds = [
        _det("person", [235, 162, 255, 178]),   # below the bikes, none overlapping
        _det("person", [238, 162, 258, 178]),
        _det("person", [241, 162, 261, 178]),
        _det("person", [236, 162, 256, 178]),
        _det("person", [240, 162, 260, 178]),
    ]
    g_bikes = [g_b1, g_b2, g_b3]
    # Sanity: this crowd really is OFF every bike (the audit FP came from a gate,
    # not from real riders) — so the fixed on-bike rule must reject all of them.
    assert not any(_person_on_bike(p["bbox"], b["bbox"])
                   for b in g_bikes for p in g_peds), "regression setup: crowd must be OFF bikes"
    out_g_crowd = det.detect(FC(detections=g_bikes + g_peds, timestamp="t"))
    assert len(out_g_crowd) == 0, \
        f"crowd-around-bikes must NOT fire; got {len(out_g_crowd)} " \
        f"counts={[c.extra.get('rider_count') for c in out_g_crowd]}"
    print("  [g] 3 bikes + 5 pedestrians AROUND them -> 0 candidates PASS")

    # (h) ONE bike with 3 persons whose boxes overlap/stack ON it -> exactly 1.
    h_bike = _det("motorcycle", [100, 100, 200, 260])
    h_p1 = _det("person", [110, 80, 160, 200])   # overlaps bike (rider)
    h_p2 = _det("person", [130, 70, 180, 210])   # overlaps bike (pillion)
    h_p3 = _det("person", [120, 90, 175, 220])   # overlaps bike (third)
    out_h = det.detect(FC(detections=[h_bike, h_p1, h_p2, h_p3], timestamp="t"))
    assert len(out_h) == 1, f"one stacked bike must fire exactly 1; got {len(out_h)}"
    assert out_h[0].extra.get("rider_count") == 3, out_h[0].extra
    print("  [h] 1 bike + 3 stacked riders -> exactly 1 candidate PASS")

    # (i) Two ADJACENT bikes + 3 pedestrians in the gap between them. The shared
    #     pedestrians must each go to AT MOST ONE bike, so neither bike reaches 3
    #     by double-counting -> 0 candidates (no real triple-riding).
    i_b1 = _det("motorcycle", [100, 200, 180, 360])
    i_b2 = _det("motorcycle", [200, 200, 280, 360])
    i_peds = [
        _det("person", [170, 190, 210, 340]),   # straddles the gap / both bikes
        _det("person", [185, 190, 225, 340]),   # in the gap
        _det("person", [195, 190, 235, 340]),   # in the gap / nearer b2
    ]
    out_i = det.detect(FC(detections=[i_b1, i_b2] + i_peds, timestamp="t"))
    i_counts = [c.extra.get("rider_count") for c in out_i]
    assert len(out_i) == 0, \
        f"shared pedestrians must not be triple-counted; got {len(out_i)} counts={i_counts}"
    # Belt-and-braces: assignment gives each person to exactly one bike (sum<=3).
    _assigned = assign_persons_to_bikes(
        [i_b1["bbox"], i_b2["bbox"]],
        [p["bbox"] for p in i_peds])
    assert sum(_assigned.values()) <= 3, _assigned
    print("  [i] 2 adjacent bikes + 3 shared pedestrians -> not double-counted PASS")

    # (j) Oversized 'bike' box covering the whole frame must be ignored even
    #     with several persons inside it (frame area known via ctx.frame).
    j_big = _det("motorcycle", [0, 0, 300, 300])   # 100% of a 300x300 frame
    j_peds = [_det("person", [10, 10, 60, 120]),
              _det("person", [70, 10, 120, 120]),
              _det("person", [130, 10, 180, 120])]
    # Force geometric even though a frame is present.
    out_j = det.detect(FC(detections=[j_big] + j_peds, timestamp="t", frame=tiny_frame))
    assert len(out_j) == 0, f"oversized bike box must be ignored; got {len(out_j)}"
    print("  [j] oversized bike box (>50% frame) -> ignored, 0 candidates PASS")

    # Re-enable VLM-off baseline cleanliness for any later additions.
    mod.vlm_available = lambda: False

    # registry wiring
    from src.detection.registry import REGISTRY
    assert REGISTRY.get("triple_riding").__class__ is TripleRidingDetector
    print("  [f] registered in REGISTRY PASS")

    print("PASS")
