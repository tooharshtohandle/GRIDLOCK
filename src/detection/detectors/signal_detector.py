"""
signal_detector.py — red_light + stop_line via zone + signal-state (mechanism D).

TWO temporal detectors live here, both self-registering:

    RedLightDetector  (violation_type="red_light")  — a tracked vehicle crosses a
                       configured stop-line while the signal is RED.
    StopLineDetector  (violation_type="stop_line")  — a tracked vehicle fails to
                       stop and crosses the stop-line on RED (distinct evidence
                       record; we keep the two violation TYPES separate so the
                       router/DB treat them independently).

Both are mechanism "D": evidence_strength = crossing-event x signal-confidence.

Signal-state handling (identical for both, by design):
    signal_state == "red"            -> emit the violation candidate.
    signal_state in (None,"unknown") -> emit a `cannot_tell` candidate (we saw the
                                        crossing but CANNOT prove the light was red
                                        -> router sends it to analytics_only, never
                                        an auto-challan).
    signal_state in ("green","amber")-> no violation (lawful / ambiguous-but-legal).

A crossing is detected per track from the last two centroids:
    prev = centroid_history[-2], curr = centroid_history[-1]
    crossed = segments_intersect(prev, curr, seg[0], seg[1])   for any stop line.

These are LEADS only in the sense that they need a real tracker upstream; the
crossing itself is a hard geometric event, so vlm_lead_only stays False.
"""
from __future__ import annotations

# Allow `python src/detection/detectors/signal_detector.py` from the project root
# (direct execution puts the file's dir on sys.path, not the project root).
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.detection.registry import FrameContext, ViolationCandidate
from src.detection.camera_config import (
    segments_intersect,
    heading_degrees,
    angle_diff_deg,
)

# Minimum motion-segment length (px) below which a line straddle is treated as
# sub-pixel jitter, NOT a crossing. The effective floor is the larger of this
# constant and half the vehicle's box diagonal (a big box jittering must move
# proportionally more before we believe it actually drove through the line).
_MIN_CROSS_DISPLACEMENT_PX = 12.0

# Crossing motion must be roughly aligned with the stop line's approach axis.
# We compare the motion heading against the configured approach_heading_deg AND
# its reverse (the approach is an AXIS: a horizontal line is crossed by motion
# going up OR down, both perpendicular-to-line = INTO the intersection). Motion
# running *parallel* to the line (a vehicle wobbling sideways or driving along
# the line) sits ~90deg off that axis and is rejected.
_MAX_APPROACH_AXIS_DIFF_DEG = 90.0


def _box_diagonal(box):
    """Diagonal length (px) of an [x1,y1,x2,y2] box, or 0.0 if unusable."""
    try:
        x1, y1, x2, y2 = box[0], box[1], box[2], box[3]
        dx = float(x2) - float(x1)
        dy = float(y2) - float(y1)
        return (dx * dx + dy * dy) ** 0.5
    except Exception:  # noqa: BLE001 - malformed box -> no diagonal contribution
        return 0.0


def _segment_length(prev, curr):
    """Euclidean length of the prev->curr motion segment, or 0.0 on bad input."""
    try:
        dx = float(curr[0]) - float(prev[0])
        dy = float(curr[1]) - float(prev[1])
        return (dx * dx + dy * dy) ** 0.5
    except Exception:  # noqa: BLE001
        return 0.0


def _approach_axis_ok(prev, curr, line):
    """True iff the prev->curr motion is roughly INTO the intersection for this
    stop line.

    A line MAY declare an "approach_heading_deg" (the nominal direction of
    approaching traffic). If present, the crossing motion heading must be within
    ~90deg of that approach AXIS (the heading or its 180deg reverse) — this
    accepts genuine perpendicular crossings (up OR down through a horizontal
    line) while rejecting motion that runs *parallel* to the line. If the line
    declares no approach heading, we cannot direction-filter and allow it (the
    displacement gate still guards against jitter).
    """
    try:
        approach = line.get("approach_heading_deg")
    except Exception:  # noqa: BLE001
        approach = None
    if approach is None:
        return True
    motion = heading_degrees(prev, curr)
    if motion is None:
        # Sub-threshold displacement -> not real motion -> not a crossing.
        return False
    try:
        approach = float(approach)
    except (TypeError, ValueError):
        return True
    # Distance to the approach axis = min distance to the heading or its reverse.
    diff_fwd = angle_diff_deg(motion, approach)
    diff_rev = angle_diff_deg(motion, approach + 180.0)
    axis_diff = min(diff_fwd, diff_rev)
    return axis_diff < _MAX_APPROACH_AXIS_DIFF_DEG


# --------------------------------------------------------------------------- #
# Shared line-crossing helper
# --------------------------------------------------------------------------- #
def _crossed_stop_line(track, stop_lines):
    """Return (crossed_bool, line_name) for the FIRST stop line this track's last
    motion segment genuinely crosses, else (False, None).

    track must carry a `centroid_history` of >=2 points; we use the last two
    (prev -> curr). Each stop line is {"name", "segment": [[x1,y1],[x2,y2]],
    "approach_heading_deg"?: float}.

    A geometric straddle of the line is NOT sufficient — a vehicle correctly
    STOPPED at the line whose box jitters a couple of pixels across it must NOT
    be flagged as running it. We additionally require:
      (1) the motion segment length >= max(_MIN_CROSS_DISPLACEMENT_PX,
          0.5 * box_diagonal) — sub-pixel / jitter straddles are rejected; AND
      (2) the motion heading roughly matches the line's approach axis (within
          ~90deg), so the vehicle is moving INTO the intersection rather than
          wobbling in place or moving parallel to the line.
    Defensive throughout: malformed tracks/lines are skipped, never raised.
    """
    try:
        history = track.get("centroid_history") or []
        if len(history) < 2:
            return False, None
        prev = history[-2]
        curr = history[-1]
        # (1) minimum displacement floor: a real crossing must move enough that
        # it cannot be explained by box jitter at a parked vehicle.
        seg_len = _segment_length(prev, curr)
        min_disp = max(_MIN_CROSS_DISPLACEMENT_PX,
                       0.5 * _box_diagonal(track.get("box")))
        if seg_len < min_disp:
            return False, None
        for line in (stop_lines or []):
            try:
                seg = line.get("segment")
                if not seg or len(seg) < 2:
                    continue
                if not segments_intersect(prev, curr, seg[0], seg[1]):
                    continue
                # (2) direction gate: motion must be INTO the intersection.
                if not _approach_axis_ok(prev, curr, line):
                    continue
                return True, line.get("name")
            except Exception:  # noqa: BLE001 - one bad line must not abort the rest
                continue
    except Exception:  # noqa: BLE001 - never raise out of a detector helper
        return False, None
    return False, None


def _iter_crossing_tracks(ctx: FrameContext):
    """Yield (track_id, track, line_name) for every track that crossed a stop line.

    Returns nothing (empty generator) when tracks or stop-line geometry are
    missing — both detectors then emit zero candidates, which is correct.
    """
    tracks = ctx.tracks or {}
    cfg = ctx.camera_config
    stop_lines = getattr(cfg, "stop_lines", None) if cfg is not None else None
    if not tracks or not stop_lines:
        return
    for track_id, track in tracks.items():
        if not isinstance(track, dict):
            continue
        crossed, line_name = _crossed_stop_line(track, stop_lines)
        if crossed:
            yield track_id, track, line_name


def _resolve_plate(ctx: FrameContext, bbox):
    """Best-effort plate lookup via the OCR cascade. Returns a 4-tuple of
    (text, conf, source, valid); all-empty on absence/failure."""
    lookup = ctx.plate_lookup
    if lookup is None or bbox is None:
        return None, 0.0, None, False
    try:
        text, conf, source, valid = lookup(bbox)
        return text, float(conf or 0.0), source, bool(valid)
    except Exception:  # noqa: BLE001 - plates are optional enrichment, never fatal
        return None, 0.0, None, False


# --------------------------------------------------------------------------- #
# RedLightDetector — crossing on RED
# --------------------------------------------------------------------------- #
class RedLightDetector:
    """A tracked vehicle crosses the stop line while the light is red."""
    violation_type = "red_light"
    mechanism = "D"
    requires_video = True

    # crossing event x signal confidence (RED from HSV is demo-grade -> ~0.8).
    EVIDENCE_STRENGTH = 0.8

    def detect(self, ctx: FrameContext) -> list[ViolationCandidate]:
        out: list[ViolationCandidate] = []
        try:
            state = ctx.signal_state
            for track_id, track, line_name in _iter_crossing_tracks(ctx):
                bbox = track.get("box")
                ptext, pconf, psource, pvalid = _resolve_plate(ctx, bbox)
                base = dict(
                    bbox=bbox,
                    track_id=track_id,
                    plate_text=ptext,
                    plate_confidence=pconf,
                    plate_source=psource,
                    plate_valid=pvalid,
                    vlm_lead_only=False,
                    mechanism=self.mechanism,
                )
                if state == "red":
                    out.append(ViolationCandidate(
                        violation_type=self.violation_type,
                        evidence_strength=self.EVIDENCE_STRENGTH,
                        cannot_tell=False,
                        note=f"crossed stop line '{line_name}' on RED",
                        extra={"signal_state": "red", "stop_line": line_name},
                        **base,
                    ))
                elif state in (None, "unknown"):
                    # Saw the crossing, but cannot prove the light was red.
                    out.append(ViolationCandidate(
                        violation_type=self.violation_type,
                        evidence_strength=0.0,
                        cannot_tell=True,
                        note=f"crossed stop line '{line_name}' but signal "
                             f"state is {state!r} — cannot prove RED",
                        extra={"signal_state": state, "stop_line": line_name},
                        **base,
                    ))
                # else green/amber -> lawful / not provable as red -> no candidate
        except Exception as exc:  # noqa: BLE001 - never raise out of detect()
            print(f"[signal_detector] RedLightDetector failed: {exc}")
        return out


# --------------------------------------------------------------------------- #
# StopLineDetector — failure to stop at the line on RED (distinct type)
# --------------------------------------------------------------------------- #
class StopLineDetector:
    """A vehicle that crosses the stop line on RED failed to halt at it."""
    violation_type = "stop_line"
    mechanism = "D"
    requires_video = True

    EVIDENCE_STRENGTH = 0.75

    def detect(self, ctx: FrameContext) -> list[ViolationCandidate]:
        out: list[ViolationCandidate] = []
        try:
            state = ctx.signal_state
            for track_id, track, line_name in _iter_crossing_tracks(ctx):
                bbox = track.get("box")
                ptext, pconf, psource, pvalid = _resolve_plate(ctx, bbox)
                base = dict(
                    bbox=bbox,
                    track_id=track_id,
                    plate_text=ptext,
                    plate_confidence=pconf,
                    plate_source=psource,
                    plate_valid=pvalid,
                    vlm_lead_only=False,
                    mechanism=self.mechanism,
                )
                if state == "red":
                    out.append(ViolationCandidate(
                        violation_type=self.violation_type,
                        evidence_strength=self.EVIDENCE_STRENGTH,
                        cannot_tell=False,
                        note=f"failed to stop — crossed line '{line_name}' on RED",
                        extra={"signal_state": "red", "stop_line": line_name},
                        **base,
                    ))
                elif state in (None, "unknown"):
                    out.append(ViolationCandidate(
                        violation_type=self.violation_type,
                        evidence_strength=0.0,
                        cannot_tell=True,
                        note=f"crossed stop line '{line_name}' but signal "
                             f"state is {state!r} — cannot prove RED",
                        extra={"signal_state": state, "stop_line": line_name},
                        **base,
                    ))
                # else green/amber -> no violation
        except Exception as exc:  # noqa: BLE001 - never raise out of detect()
            print(f"[signal_detector] StopLineDetector failed: {exc}")
        return out


# --------------------------------------------------------------------------- #
# Self-registration
# --------------------------------------------------------------------------- #
from src.detection.registry import register  # noqa: E402

register(RedLightDetector())
register(StopLineDetector())


# --------------------------------------------------------------------------- #
# Self-test — runnable as `python src/detection/detectors/signal_detector.py`
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from src.detection.camera_config import load_camera_config, write_sample_config

    write_sample_config()  # ensures CAM_DEMO_01 exists with one stop_line segment
    cfg = load_camera_config("CAM_DEMO_01")
    assert cfg is not None and cfg.stop_lines, "sample config must have a stop_line"
    seg = cfg.stop_lines[0]["segment"]
    assert seg == [[450, 360], [1150, 360]], f"unexpected sample segment: {seg}"

    red_det = RedLightDetector()
    stop_det = StopLineDetector()

    def _ctx(history, signal_state):
        """Build a one-track FrameContext with a given centroid_history."""
        track = {
            "track_id": 7,
            "box": [760, 280, 840, 440],
            "centroid": history[-1],
            "centroid_history": history,
            "type": "car",
            "hits": len(history),
            "first_seen": 0,
            "last_seen": len(history),
        }
        return FrameContext(
            detections=[],
            timestamp="2026-06-20T10:00:00",
            tracks={7: track},
            camera_config=cfg,
            signal_state=signal_state,
        )

    # Crossing track: (800,300) -> (800,420) straddles the line y=360.
    crossing = [(800, 300), (800, 420)]
    # Non-crossing track: stays well above the line.
    non_crossing = [(800, 100), (800, 200)]

    # ---- (a) POSITIVE: crossing on RED -------------------------------------- #
    ctx_red = _ctx(crossing, "red")
    red_cands = red_det.detect(ctx_red)
    stop_cands = stop_det.detect(ctx_red)

    assert len(red_cands) == 1, f"expected 1 red_light, got {len(red_cands)}"
    rc = red_cands[0]
    assert rc.violation_type == "red_light", rc.violation_type
    assert rc.cannot_tell is False
    assert rc.vlm_lead_only is False
    assert 0.7 <= rc.evidence_strength <= 0.9, rc.evidence_strength
    assert rc.track_id == 7
    assert rc.bbox == [760, 280, 840, 440]
    assert rc.extra.get("signal_state") == "red"
    assert rc.mechanism == "D"

    assert len(stop_cands) == 1, f"expected 1 stop_line, got {len(stop_cands)}"
    sc = stop_cands[0]
    assert sc.violation_type == "stop_line", sc.violation_type
    assert sc.cannot_tell is False
    assert sc.vlm_lead_only is False
    assert 0.7 <= sc.evidence_strength <= 0.8, sc.evidence_strength
    # stop_line must NOT masquerade as red_light
    assert sc.violation_type != "red_light"

    # ---- GREEN: lawful -> no candidates from either ------------------------- #
    ctx_green = _ctx(crossing, "green")
    assert red_det.detect(ctx_green) == [], "green must yield no red_light"
    assert stop_det.detect(ctx_green) == [], "green must yield no stop_line"

    # ---- AMBER: also no candidates ------------------------------------------ #
    ctx_amber = _ctx(crossing, "amber")
    assert red_det.detect(ctx_amber) == [], "amber must yield no red_light"
    assert stop_det.detect(ctx_amber) == [], "amber must yield no stop_line"

    # ---- UNKNOWN / None: cannot_tell (analytics_only) ----------------------- #
    for unknown_state in ("unknown", None):
        ctx_unk = _ctx(crossing, unknown_state)
        ru = red_det.detect(ctx_unk)
        su = stop_det.detect(ctx_unk)
        assert len(ru) == 1 and ru[0].cannot_tell is True, \
            f"{unknown_state!r} red_light must be cannot_tell"
        assert ru[0].violation_type == "red_light"
        assert ru[0].evidence_strength == 0.0
        assert len(su) == 1 and su[0].cannot_tell is True, \
            f"{unknown_state!r} stop_line must be cannot_tell"
        assert su[0].violation_type == "stop_line"

    # ---- (b) NEGATIVE: no crossing -> no candidates in ANY signal state ----- #
    for st in ("red", "green", "amber", "unknown", None):
        ctx_nc = _ctx(non_crossing, st)
        assert red_det.detect(ctx_nc) == [], \
            f"non-crossing must yield no red_light (signal={st!r})"
        assert stop_det.detect(ctx_nc) == [], \
            f"non-crossing must yield no stop_line (signal={st!r})"

    # ---- Missing geometry / tracks -> graceful zero ------------------------- #
    empty = FrameContext(detections=[], timestamp="2026-06-20T10:00:00",
                         tracks=None, camera_config=None, signal_state="red")
    assert red_det.detect(empty) == [] and stop_det.detect(empty) == [], \
        "missing tracks/config must yield no candidates"

    # ---- Single-point history (cannot test crossing) -> zero ---------------- #
    ctx_one = _ctx([(800, 420)], "red")
    assert red_det.detect(ctx_one) == [] and stop_det.detect(ctx_one) == [], \
        "history of length 1 must yield no candidates"

    # ===================================================================== #
    # ADVERSARIAL REGRESSION (audit-found FALSE POSITIVE)
    # A vehicle correctly STOPPED at the line, whose box jitters ~2px across
    # the line on RED, was previously flagged as running it at full evidence
    # strength. It must NOT fire now: the sub-pixel straddle fails the minimum
    # displacement gate (and would also fail nothing else needs to). The REAL
    # crossing in the SAME approach direction must still fire on RED.
    # ===================================================================== #

    # (a) JITTER: centroid creeps (800,359) -> (800,361), straddling y=360 by
    #     2px while parked on RED. Geometrically it "intersects" the line, but
    #     it is NOT a crossing -> NO red_light AND NO stop_line.
    jitter = [(800, 359), (800, 361)]
    # sanity: this DOES geometrically straddle the configured line at y=360.
    assert segments_intersect(jitter[0], jitter[1], seg[0], seg[1]), \
        "regression precondition: jitter must geometrically straddle the line"
    ctx_jitter = _ctx(jitter, "red")
    assert red_det.detect(ctx_jitter) == [], \
        "FALSE POSITIVE: 2px jitter across line on RED must NOT be red_light"
    assert stop_det.detect(ctx_jitter) == [], \
        "FALSE POSITIVE: 2px jitter across line on RED must NOT be stop_line"

    # (b) REAL crossing matching the approach direction on RED -> 1 + 1.
    #     (800,300)->(800,420): 120px of travel through the line, perpendicular
    #     to it (the approach axis) -> a genuine red-light + stop-line run.
    ctx_real_red = _ctx(crossing, "red")
    real_red = red_det.detect(ctx_real_red)
    real_stop = stop_det.detect(ctx_real_red)
    assert len(real_red) == 1, \
        f"real crossing on RED must yield 1 red_light, got {len(real_red)}"
    assert real_red[0].cannot_tell is False
    assert len(real_stop) == 1, \
        f"real crossing on RED must yield 1 stop_line, got {len(real_stop)}"
    assert real_stop[0].cannot_tell is False
    assert real_red[0].violation_type == "red_light"
    assert real_stop[0].violation_type == "stop_line"

    # (c) The SAME real crossing on GREEN -> none; on UNKNOWN -> cannot_tell.
    ctx_real_green = _ctx(crossing, "green")
    assert red_det.detect(ctx_real_green) == [], \
        "real crossing on GREEN must yield no red_light"
    assert stop_det.detect(ctx_real_green) == [], \
        "real crossing on GREEN must yield no stop_line"
    ctx_real_unk = _ctx(crossing, "unknown")
    ru2 = red_det.detect(ctx_real_unk)
    su2 = stop_det.detect(ctx_real_unk)
    assert len(ru2) == 1 and ru2[0].cannot_tell is True, \
        "real crossing on UNKNOWN must be a cannot_tell red_light"
    assert len(su2) == 1 and su2[0].cannot_tell is True, \
        "real crossing on UNKNOWN must be a cannot_tell stop_line"

    # (d) DIRECTION GUARD: a vehicle crossing the line while moving in the WRONG
    #     direction relative to its approach axis (e.g. backing up / moving away
    #     such that the heading is ~90deg off the approach axis) must NOT fire.
    #     Use a vertical stop line whose approach axis is North-South, with a
    #     vehicle driving EAST across it (perpendicular to the approach axis =
    #     parallel to the line) -> rejected even though displacement is large.
    vert_line = [{"name": "test_vert", "segment": [[800, 100], [800, 600]],
                  "approach_heading_deg": 90}]  # approach axis = North-South
    parallel_track = {
        "track_id": 9,
        "box": [760, 280, 840, 440],
        "centroid": (900, 360),
        # 200px straight EAST (heading 0): perpendicular to the NS approach axis
        # -> parallel to the vertical line -> must NOT count as a crossing.
        "centroid_history": [(700, 360), (900, 360)],
        "type": "car",
    }
    assert segments_intersect(parallel_track["centroid_history"][0],
                              parallel_track["centroid_history"][1],
                              vert_line[0]["segment"][0],
                              vert_line[0]["segment"][1]), \
        "regression precondition: parallel track must geometrically straddle line"
    par_crossed, _ = _crossed_stop_line(parallel_track, vert_line)
    assert par_crossed is False, \
        "FALSE POSITIVE: motion parallel to the line must NOT count as a crossing"

    print("PASS")
