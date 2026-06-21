"""
wrongway_detector.py — wrong_side_driving via track heading vs lane reference.

Mechanism C (tracking logic, video-only). For each tracked vehicle we estimate
the recent direction of motion (heading) from its centroid history, find which
configured lane zone it sits in, and compare the heading against that lane's
allowed reference heading. If the track is moving roughly OPPOSITE the allowed
direction it is driving on the wrong side.

This is a LOGIC-derived lead (no detection model behind it), so evidence_strength
is capped at 0.7 — strong enough for the human-review queue, never auto-challan on
its own. We never fabricate: no tracks, no lane config, or negligible motion -> no
candidate.
"""
from __future__ import annotations

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from src.detection.registry import FrameContext, ViolationCandidate
from src.detection.camera_config import (
    point_in_polygon,
    heading_degrees,
    angle_diff_deg,
)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


class WrongWayDetector:
    """Detect vehicles moving against the configured lane direction."""

    violation_type = "wrong_side_driving"
    mechanism = "C"
    requires_video = True

    # Only VEHICLE tracks can drive the wrong way. Pedestrians ("person") and
    # cyclists on foot are NEVER wrong-side-driving offenders, so their tracks
    # (and any non-vehicle class) are skipped outright.
    VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "bike"}

    # Need at least this many centroids to estimate a stable, consistent heading.
    MIN_HISTORY = 5
    # Number of trailing centroids to span when estimating heading.
    HEADING_WINDOW = 5
    # Minimum real travel over the heading window (px). Below this the "motion"
    # is camera pan / box jitter, not a vehicle traversing the scene.
    MIN_DISPLACEMENT_PX = 30.0
    # Displacement must also clear this fraction of the box diagonal so a big,
    # close vehicle needs proportionally more travel than tracker noise.
    MIN_DISPLACEMENT_DIAG_FRAC = 1.0
    # Sub-headings sampled across the window must agree within this many degrees;
    # an erratic/jittering path is not a confident wrong-way heading.
    HEADING_CONSISTENCY_DEG = 45.0
    # Logic-derived lead -> capped evidence strength.
    STRENGTH_CAP = 0.7

    def detect(self, ctx: FrameContext) -> list[ViolationCandidate]:
        out: list[ViolationCandidate] = []
        try:
            tracks = getattr(ctx, "tracks", None)
            cfg = getattr(ctx, "camera_config", None)
            lanes = getattr(cfg, "lane_directions", None) if cfg is not None else None
            if not tracks or not lanes:
                return out

            for track in tracks.values():
                try:
                    cand = self._eval_track(track, lanes)
                except Exception as exc:  # noqa: BLE001 — one track must not break the rest
                    print(f"[wrongway_detector] track eval failed: {exc}")
                    cand = None
                if cand is not None:
                    out.append(cand)
        except Exception as exc:  # noqa: BLE001 — never raise out of detect()
            print(f"[wrongway_detector] detect failed: {exc}")
        return out

    def _eval_track(self, track, lanes) -> ViolationCandidate | None:
        # (1) VEHICLE-ONLY: pedestrians ("person") and any non-vehicle class can
        # never be wrong-side-DRIVING. Skip them before any heading math.
        track_type = str(track.get("type") or "").lower()
        if track_type not in self.VEHICLE_CLASSES:
            return None

        history = track.get("centroid_history") or []
        n = len(history)
        # (3a) Need enough centroids to judge a consistent heading (not 2-3 noisy
        # points). MIN_HISTORY is >= 5 so a short pan can't masquerade as travel.
        if n < self.MIN_HISTORY:
            return None

        # Trailing window of the centroid history.
        span = min(self.HEADING_WINDOW, n)
        window = history[-span:]
        p_first, p_last = window[0], window[-1]

        # (2) MIN-SPEED GATE: require real first->last displacement over the
        # window. Below max(MIN_DISPLACEMENT_PX, box-diagonal) the apparent
        # motion is camera pan / box jitter, not a vehicle traversing the lane.
        disp = self._distance(p_first, p_last)
        min_disp = max(
            self.MIN_DISPLACEMENT_PX,
            self.MIN_DISPLACEMENT_DIAG_FRAC * self._box_diag(track.get("box")),
        )
        if disp < min_disp:
            return None

        # Heading from the window endpoints.
        heading = heading_degrees(p_first, p_last)
        if heading is None:
            # Negligible motion (stationary / jitter) — cannot judge direction.
            return None

        # (3b) HEADING CONSISTENCY: sample sub-headings across the window and
        # require they agree (an erratic path is not a confident wrong-way run).
        if not self._heading_is_consistent(window, heading):
            return None

        centroid = track.get("centroid")
        if centroid is None:
            return None

        # Find the lane zone the track currently occupies.
        lane = self._lane_for_point(centroid, lanes)
        if lane is None:
            return None

        try:
            expected = float(lane.get("heading_deg"))
            tol = float(lane.get("tolerance_deg", 0.0))
        except (TypeError, ValueError):
            return None

        diff = angle_diff_deg(heading, expected)
        opposing_threshold = 180.0 - tol
        if diff <= opposing_threshold:
            # Moving with traffic (within tolerance) — not a violation.
            return None

        # How far past the "opposing" threshold the motion is, normalized by the
        # tolerance band, then capped to the lead ceiling.
        margin = (diff - opposing_threshold) / max(tol, 1.0)
        strength = _clamp01(margin) * self.STRENGTH_CAP

        return ViolationCandidate(
            violation_type=self.violation_type,
            evidence_strength=strength,
            bbox=track.get("box"),
            track_id=track.get("track_id"),
            vlm_lead_only=False,
            mechanism=self.mechanism,
            note=(
                f"track moving {heading:.0f}deg vs lane '{lane.get('name')}' "
                f"expected {expected:.0f}deg (diff {diff:.0f}deg, tol {tol:.0f})"
            ),
            extra={
                "heading": heading,
                "lane": lane.get("name"),
                "expected": expected,
            },
        )

    @staticmethod
    def _lane_for_point(centroid, lanes):
        for lane in lanes:
            zone = lane.get("zone") if isinstance(lane, dict) else None
            if zone and point_in_polygon(centroid, zone):
                return lane
        return None

    @staticmethod
    def _distance(a, b) -> float:
        """Euclidean distance between two (x, y) points (0.0 on bad input)."""
        try:
            dx = float(b[0]) - float(a[0])
            dy = float(b[1]) - float(a[1])
            return (dx * dx + dy * dy) ** 0.5
        except (TypeError, ValueError, IndexError):
            return 0.0

    @staticmethod
    def _box_diag(box) -> float:
        """Diagonal length of an [x1,y1,x2,y2] box (0.0 on bad input)."""
        try:
            x1, y1, x2, y2 = (float(v) for v in box[:4])
            return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        except (TypeError, ValueError, IndexError):
            return 0.0

    def _heading_is_consistent(self, window, overall_heading) -> bool:
        """True if sub-headings sampled across the window agree with the overall.

        We split the window into a few consecutive sub-segments, compute each
        segment's heading, and require every (computable) sub-heading to be
        within HEADING_CONSISTENCY_DEG of the overall window heading. Segments
        too short to yield a heading (negligible motion) are ignored. If no
        sub-heading is computable we fall back to trusting the overall heading.
        """
        n = len(window)
        if n < 3:
            return True  # too short to cross-check; the endpoint heading stands.
        # 2-3 sub-segments spanning the window.
        n_seg = 3 if n >= 4 else 2
        bounds = [round(i * (n - 1) / n_seg) for i in range(n_seg + 1)]
        any_checked = False
        for i in range(n_seg):
            lo, hi = bounds[i], bounds[i + 1]
            if hi <= lo:
                continue
            sub = heading_degrees(window[lo], window[hi])
            if sub is None:
                continue
            any_checked = True
            if angle_diff_deg(sub, overall_heading) > self.HEADING_CONSISTENCY_DEG:
                return False
        # All computable sub-headings agreed (or none were computable).
        return True


# Self-register with the pipeline.
from src.detection.registry import register  # noqa: E402

register(WrongWayDetector())


# --------------------------------------------------------------------------- #
# Self-test — runnable as `python src/detection/detectors/wrongway_detector.py`
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    from src.detection.camera_config import load_camera_config, write_sample_config

    write_sample_config("CAM_DEMO_01")
    cfg = load_camera_config("CAM_DEMO_01")
    assert cfg is not None and cfg.lane_directions, "sample config missing lanes"

    det = WrongWayDetector()
    assert det.violation_type == "wrong_side_driving"
    assert det.mechanism == "C"
    assert det.requires_video is True

    # The "northbound_right" lane: heading_deg=90 (up), tol=55, zone = right half.
    # x = 900 sits in the right half (width 1280 -> mid 640).

    def make_ctx(tracks):
        return FrameContext(
            detections=[],
            timestamp="2026-06-20T10:00:00",
            tracks=tracks,
            camera_config=cfg,
            fps=15.0,
        )

    # ---- POSITIVE: moving DOWNWARD on screen (heading ~270) against expected 90.
    # Screen y grows downward; (900,150)->(900,400) is downward => heading ~270.
    # 6 centroids (>= MIN_HISTORY) travelling 250px (>> min displacement) with a
    # perfectly consistent heading.
    pos_track = {
        "track_id": 7,
        "box": [860, 350, 940, 450],
        "centroid": (900, 400),
        "centroid_history": [(900, 150), (900, 200), (900, 250),
                             (900, 300), (900, 350), (900, 400)],
        "type": "car",
        "hits": 6,
        "first_seen": "2026-06-20T10:00:00",
        "last_seen": "2026-06-20T10:00:05",
    }
    cands = det.detect(make_ctx({7: pos_track}))
    assert len(cands) == 1, f"expected exactly 1 candidate, got {len(cands)}"
    c = cands[0].clamp()
    assert c.violation_type == "wrong_side_driving"
    assert c.track_id == 7
    assert c.bbox == [860, 350, 940, 450]
    assert c.vlm_lead_only is False
    assert c.cannot_tell is False
    # diff between 270 and 90 is 180 (fully opposing) -> margin maxed -> 0.7 cap.
    assert 0.0 < c.evidence_strength <= 0.7, f"strength {c.evidence_strength}"
    assert abs(c.evidence_strength - 0.7) < 1e-6, f"strength {c.evidence_strength}"
    assert c.extra["lane"] == "northbound_right"
    assert abs(c.extra["expected"] - 90.0) < 1e-6
    assert 269.0 <= c.extra["heading"] <= 271.0, f"heading {c.extra['heading']}"
    print("  positive: 1 wrong_side_driving candidate, strength=%.3f, heading=%.0f"
          % (c.evidence_strength, c.extra["heading"]))

    # ---- NEGATIVE A: moving UPWARD on screen (heading ~90) WITH traffic -> none.
    with_traffic = {
        "track_id": 8,
        "box": [860, 150, 940, 250],
        "centroid": (900, 200),
        "centroid_history": [(900, 450), (900, 400), (900, 350),
                             (900, 300), (900, 250), (900, 200)],
        "type": "car",
        "hits": 6,
        "first_seen": "2026-06-20T10:00:00",
        "last_seen": "2026-06-20T10:00:05",
    }
    cands = det.detect(make_ctx({8: with_traffic}))
    assert len(cands) == 0, f"with-traffic track should yield 0, got {len(cands)}"
    print("  negative A: with-traffic (heading ~90) -> 0 candidates")

    # ---- NEGATIVE B: enough history but near-stationary (jitter < 1.5px) -> none.
    stationary = {
        "track_id": 9,
        "box": [860, 390, 940, 410],
        "centroid": (900, 400),
        "centroid_history": [(900, 400), (900, 400), (900, 400),
                             (900, 400), (901, 400), (900, 400)],
        "type": "car",
        "hits": 6,
        "first_seen": "2026-06-20T10:00:00",
        "last_seen": "2026-06-20T10:00:05",
    }
    cands = det.detect(make_ctx({9: stationary}))
    assert len(cands) == 0, f"stationary track should yield 0, got {len(cands)}"
    print("  negative B: near-stationary -> 0 candidates")

    # ---- ABSTAIN: too little history (< MIN_HISTORY points) -> none.
    short_hist = {
        "track_id": 10,
        "box": [860, 350, 940, 450],
        "centroid": (900, 400),
        "centroid_history": [(900, 100), (900, 250), (900, 400)],
        "type": "car",
        "hits": 3,
        "first_seen": "2026-06-20T10:00:00",
        "last_seen": "2026-06-20T10:00:02",
    }
    cands = det.detect(make_ctx({10: short_hist}))
    assert len(cands) == 0, f"short-history track should yield 0, got {len(cands)}"
    print("  abstain: <MIN_HISTORY centroids -> 0 candidates")

    # ======================================================================= #
    # ADVERSARIAL REGRESSION (audit found 6 false wrong_side_driving on a pan)
    # ======================================================================= #
    # (a) A "person" (PEDESTRIAN) track moving FAST the wrong way (heading ~270,
    # 250px of travel, consistent) must NOT fire — pedestrians cannot drive the
    # wrong way. Same geometry as the real positive, only the class differs.
    person_wrongway = {
        "track_id": 21,
        "box": [880, 350, 920, 450],
        "centroid": (900, 400),
        "centroid_history": [(900, 150), (900, 200), (900, 250),
                             (900, 300), (900, 350), (900, 400)],
        "type": "person",
        "hits": 6,
        "first_seen": "2026-06-20T10:00:00",
        "last_seen": "2026-06-20T10:00:05",
    }
    cands = det.detect(make_ctx({21: person_wrongway}))
    assert len(cands) == 0, f"person wrong-way should yield 0, got {len(cands)}"
    print("  regression (a): fast wrong-way PERSON -> 0 candidates (vehicle filter)")

    # (b) A "car" inside the lane with ~4px total displacement (box jitter / pan)
    # across a full window must NOT fire — below the min-displacement gate. The
    # box diagonal here is ~128px so 4px is far below max(30, diag) too.
    car_jitter = {
        "track_id": 22,
        "box": [860, 350, 940, 450],
        "centroid": (900, 400),
        "centroid_history": [(900, 400), (901, 401), (902, 400),
                             (901, 399), (903, 400), (904, 401)],
        "type": "car",
        "hits": 6,
        "first_seen": "2026-06-20T10:00:00",
        "last_seen": "2026-06-20T10:00:05",
    }
    cands = det.detect(make_ctx({22: car_jitter}))
    assert len(cands) == 0, f"jitter car should yield 0, got {len(cands)}"
    # Verify it WOULD be opposing if it had moved: displacement is the only block.
    assert det._distance((900, 400), (904, 401)) < det.MIN_DISPLACEMENT_PX
    print("  regression (b): ~4px jitter CAR in lane -> 0 candidates (min-speed gate)")

    # (c) The REAL wrong-way "car" (the original positive) STILL fires.
    cands = det.detect(make_ctx({7: pos_track}))
    assert len(cands) == 1, f"real wrong-way car should yield 1, got {len(cands)}"
    assert cands[0].clamp().violation_type == "wrong_side_driving"
    assert cands[0].track_id == 7
    print("  regression (c): real wrong-way CAR -> 1 candidate (still fires)")

    # ---- GUARDS: no tracks / no lane config -> none (and no crash).
    assert det.detect(make_ctx(None)) == []
    no_cfg = FrameContext(detections=[], timestamp="2026-06-20T10:00:00",
                          tracks={7: pos_track}, camera_config=None)
    assert det.detect(no_cfg) == []
    print("  guards: no tracks / no camera_config -> 0 candidates, no crash")

    print("PASS")
