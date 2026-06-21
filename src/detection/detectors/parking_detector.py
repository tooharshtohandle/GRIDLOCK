"""
parking_detector.py — illegal_parking (mechanism C+D, video).

Combines tracking logic (C: dwell + stationarity over a track's centroid
history) with spatial zone geometry (D: centroid inside a configured no-park
polygon). A vehicle that sits stationary inside a no-park zone for longer than
the per-camera dwell threshold is an illegal-parking candidate.

This is NOT a VLM lead — the judgement is purely geometric/temporal and
deterministic, so candidates are real evidence (vlm_lead_only=False). When the
context lacks the tracker snapshot or the camera calibration, the detector can
make no judgement and returns nothing (the pipeline simply skips this type).

Mechanism legend:
    C  tracking logic    -> dwell_seconds + stationarity of centroid_history
    D  spatial zone      -> point_in_polygon over camera_config.no_park_polygons
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make the project root importable when run directly as a script
# (`python src/detection/detectors/parking_detector.py`). No-op when imported
# as a package — the path insert is idempotent.
_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.detection.camera_config import point_in_polygon
from src.detection.registry import FrameContext, ViolationCandidate

# Max spread (px) a "stationary" track's centroid_history may have from its mean.
STATIONARY_MAX_SPREAD_PX = 25.0

# Minimum number of observed centroids required before a track is trustworthy
# enough to flag. A 2-centroid blob with a (caller-supplied) huge dwell_seconds
# is almost certainly transient detector noise briefly persisting in a zone, not
# a genuinely parked vehicle — we refuse to challan on so little history.
MIN_HISTORY = 4


def _timeline_dwell(track: dict, fps: float) -> float | None:
    """Dwell derived from the track timeline (last_seen - first_seen)/fps.

    Returns None when the timeline is missing/degenerate so callers can fall
    back to a caller-supplied dwell_seconds field. The result is in seconds.
    """
    try:
        first = float(track.get("first_seen"))
        last = float(track.get("last_seen"))
    except (TypeError, ValueError):
        return None
    span = last - first
    if span <= 0.0:
        return None
    return span / max(float(fps), 1e-6)


def _dwell_seconds(track: dict, fps: float, history_len: int) -> float:
    """Resolve dwell time for a track.

    Prefer the track's own timeline (last_seen - first_seen, scaled by fps)
    when it is available — it is independently observable and cannot be spoofed
    by a caller. Only when the timeline is absent do we fall back to the
    caller-supplied ``dwell_seconds`` field, and even then we do NOT trust that
    field for tracks with too little history (< MIN_HISTORY centroids), since a
    tiny-history blob with a fabricated long dwell is exactly the false positive
    we are guarding against. Such tracks resolve to 0.0 and are dropped by the
    threshold check upstream.
    """
    timeline = _timeline_dwell(track, fps)
    if timeline is not None:
        return timeline

    if history_len < MIN_HISTORY:
        # No corroborating timeline AND too few centroids -> do not trust a
        # caller-supplied dwell_seconds (this is the audited false positive).
        return 0.0

    dwell = track.get("dwell_seconds")
    if dwell is not None:
        try:
            return float(dwell)
        except (TypeError, ValueError):
            pass
    return 0.0


def _is_stationary(centroid_history: Any) -> bool:
    """True if every point in the history is within STATIONARY_MAX_SPREAD_PX of
    the mean centroid (a parked car barely moves). Empty/degenerate -> False."""
    if not centroid_history:
        return False
    pts = []
    for p in centroid_history:
        try:
            pts.append((float(p[0]), float(p[1])))
        except (TypeError, ValueError, IndexError):
            continue
    if not pts:
        return False
    mean_x = sum(p[0] for p in pts) / len(pts)
    mean_y = sum(p[1] for p in pts) / len(pts)
    max_dist = 0.0
    for x, y in pts:
        d = ((x - mean_x) ** 2 + (y - mean_y) ** 2) ** 0.5
        if d > max_dist:
            max_dist = d
    return max_dist < STATIONARY_MAX_SPREAD_PX


def _zone_for_centroid(centroid: Any, polygons: list) -> str | None:
    """Name of the first no-park polygon containing the centroid, else None."""
    if centroid is None or not polygons:
        return None
    for i, poly in enumerate(polygons or []):
        points = poly.get("points") if isinstance(poly, dict) else None
        if not points:
            continue
        if point_in_polygon(centroid, points):
            return poly.get("name", f"no_park_{i}")
    return None


class IllegalParkingDetector:
    """C+D: stationary dwell inside a configured no-park polygon."""

    violation_type = "illegal_parking"
    mechanism = "C+D"
    requires_video = True

    def detect(self, ctx: FrameContext) -> list[ViolationCandidate]:
        out: list[ViolationCandidate] = []
        try:
            tracks = ctx.tracks
            cfg = ctx.camera_config
            if not tracks or cfg is None:
                return out

            polygons = getattr(cfg, "no_park_polygons", []) or []
            threshold = float(getattr(cfg, "dwell_seconds_threshold", 12.0))
            if not polygons:
                return out

            for track in tracks.values():
                try:
                    if not isinstance(track, dict):
                        continue

                    history = track.get("centroid_history") or []
                    history_len = len(history) if hasattr(history, "__len__") else 0

                    # A track must be observed for at least MIN_HISTORY centroids
                    # before it can be flagged. Without this a transient noise
                    # blob (e.g. 2 centroids) carrying a fabricated long
                    # dwell_seconds would fire — the audited false positive.
                    if history_len < MIN_HISTORY:
                        continue

                    dwell = _dwell_seconds(track, ctx.fps, history_len)
                    if dwell < threshold:
                        continue

                    if not _is_stationary(history):
                        continue

                    zone = _zone_for_centroid(track.get("centroid"), polygons)
                    if zone is None:
                        continue

                    # Stronger evidence the longer past the threshold it has sat;
                    # saturates at 2x the threshold.
                    strength = min(1.0, dwell / (2.0 * threshold)) if threshold > 0 else 1.0

                    box = track.get("box")
                    evidence_frames = []
                    if ctx.frame is not None:
                        evidence_frames.append((ctx.frame, f"parked_{track.get('track_id')}"))

                    out.append(ViolationCandidate(
                        violation_type=self.violation_type,
                        evidence_strength=strength,
                        bbox=box,
                        track_id=track.get("track_id"),
                        evidence_frames=evidence_frames,
                        vlm_lead_only=False,
                        cannot_tell=False,
                        mechanism=self.mechanism,
                        note=f"stationary {dwell:.1f}s in no-park zone '{zone}'",
                        extra={"dwell_seconds": dwell, "zone": zone},
                    ))
                except Exception as exc:  # noqa: BLE001 - one track must not kill the rest
                    print(f"[parking_detector] track skipped: {exc}")
                    continue
        except Exception as exc:  # noqa: BLE001 - never raise out of detect()
            print(f"[parking_detector] detect failed: {exc}")
        return out


from src.detection.registry import register

register(IllegalParkingDetector())


# --------------------------------------------------------------------------- #
# Self-test — runnable as: python src/detection/detectors/parking_detector.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import numpy as np

    from src.detection.camera_config import load_camera_config, write_sample_config

    write_sample_config()
    cfg = load_camera_config("CAM_DEMO_01")
    assert cfg is not None, "demo config failed to load"
    thr = cfg.dwell_seconds_threshold
    poly = cfg.no_park_polygons[0]["points"]
    inside_pt = (200, 500)   # inside bus_stop_zone
    outside_pt = (1000, 100)  # outside any no-park polygon
    assert point_in_polygon(inside_pt, poly) is True
    assert point_in_polygon(outside_pt, poly) is False

    det = IllegalParkingDetector()

    def history_around(pt, jitter, n=8):
        """n points clustered around pt with a given +/- jitter (px)."""
        return [(pt[0] + (i % 2) * jitter - (jitter / 2 if i % 2 else 0),
                 pt[1] + ((i // 2) % 2) * jitter) for i in range(n)]

    frame = np.zeros((720, 1280, 3), dtype="uint8")

    # ---- POSITIVE: stationary, long dwell, inside no-park polygon ----------
    pos_track = {
        "track_id": 7,
        "box": [160, 460, 240, 540],
        "centroid": inside_pt,
        "centroid_history": [(200, 500), (201, 499), (199, 501),
                             (200, 502), (202, 500), (198, 498)],
        "type": "car",
        "hits": 30,
        # Timeline is the trusted dwell source: (last_seen - first_seen)/fps.
        # Here fps=1.0 so the span (thr+5)s == the dwell, and the supplied
        # dwell_seconds agrees with it (consistent track).
        "first_seen": 0.0,
        "last_seen": thr + 5.0,
        "dwell_seconds": thr + 5.0,   # comfortably above threshold
    }
    ctx_pos = FrameContext(
        detections=[], timestamp="2026-06-20T10:00:00",
        frame=frame, tracks={7: pos_track}, camera_config=cfg, fps=1.0,
    )
    cands = det.detect(ctx_pos)
    assert len(cands) == 1, f"expected 1 positive candidate, got {len(cands)}"
    c = cands[0]
    assert c.violation_type == "illegal_parking", c.violation_type
    assert c.track_id == 7, c.track_id
    assert c.bbox == [160, 460, 240, 540], c.bbox
    assert c.vlm_lead_only is False and c.cannot_tell is False
    expected_strength = min(1.0, (thr + 5.0) / (2.0 * thr))
    assert abs(c.evidence_strength - expected_strength) < 1e-6, c.evidence_strength
    assert 0.0 < c.evidence_strength <= 1.0, c.evidence_strength
    assert c.extra["zone"] == "bus_stop_zone", c.extra
    assert abs(c.extra["dwell_seconds"] - (thr + 5.0)) < 1e-6, c.extra
    assert len(c.evidence_frames) == 1, c.evidence_frames
    print(f"  POSITIVE ok: strength={c.evidence_strength:.3f} zone={c.extra['zone']}")

    # ---- NEGATIVE (a): moving — centroid_history spread > 25px -------------
    moving_track = dict(pos_track)
    moving_track["track_id"] = 8
    moving_track["centroid_history"] = [(200, 500), (210, 500), (260, 500),
                                        (320, 500), (400, 500), (500, 500)]
    ctx_mov = FrameContext(
        detections=[], timestamp="2026-06-20T10:00:00",
        frame=frame, tracks={8: moving_track}, camera_config=cfg, fps=1.0,
    )
    assert det.detect(ctx_mov) == [], "moving track should not be flagged"
    print("  NEGATIVE(a) moving -> 0 ok")

    # ---- NEGATIVE (b): short dwell (below threshold) -----------------------
    short_track = dict(pos_track)
    short_track["track_id"] = 9
    # Drive the (trusted) timeline below threshold as well as the field.
    short_track["first_seen"] = 0.0
    short_track["last_seen"] = max(0.0, thr - 1.0)
    short_track["dwell_seconds"] = max(0.0, thr - 1.0)
    ctx_short = FrameContext(
        detections=[], timestamp="2026-06-20T10:00:00",
        frame=frame, tracks={9: short_track}, camera_config=cfg, fps=1.0,
    )
    assert det.detect(ctx_short) == [], "short-dwell track should not be flagged"
    print("  NEGATIVE(b) short dwell -> 0 ok")

    # ---- NEGATIVE (c): stationary + long dwell but OUTSIDE the polygon -----
    outside_track = dict(pos_track)
    outside_track["track_id"] = 10
    outside_track["centroid"] = outside_pt
    outside_track["centroid_history"] = [(1000, 100), (1001, 99), (999, 101),
                                         (1000, 102), (1002, 100)]
    ctx_out = FrameContext(
        detections=[], timestamp="2026-06-20T10:00:00",
        frame=frame, tracks={10: outside_track}, camera_config=cfg, fps=1.0,
    )
    assert det.detect(ctx_out) == [], "out-of-zone track should not be flagged"
    print("  NEGATIVE(c) outside zone -> 0 ok")

    # ---- ADVERSARIAL REGRESSION (audit false positive) --------------------
    # A transient noise blob: only 2 centroids (< MIN_HISTORY) but carrying a
    # fabricated, caller-supplied dwell_seconds far above threshold, sitting
    # stationary inside the no-park zone. Pre-fix this FIRED (challan on noise);
    # post-fix the MIN_HISTORY gate (and the refusal to trust a tiny-history
    # dwell_seconds) must drop it.
    noise_blob = dict(pos_track)
    noise_blob["track_id"] = 12
    noise_blob["centroid"] = inside_pt
    noise_blob["centroid_history"] = [(200, 500), (201, 500)]  # only 2 points
    # Remove a trustworthy timeline so the ONLY dwell signal is the fabricated
    # field — this isolates the bug: trusting dwell_seconds on tiny history.
    noise_blob["first_seen"] = 0.0
    noise_blob["last_seen"] = 0.0
    noise_blob["dwell_seconds"] = thr + 10.0  # fabricated long dwell
    ctx_noise = FrameContext(
        detections=[], timestamp="2026-06-20T10:00:00",
        frame=frame, tracks={12: noise_blob}, camera_config=cfg, fps=1.0,
    )
    assert det.detect(ctx_noise) == [], (
        "2-centroid noise blob with fabricated long dwell must NOT fire "
        "(insufficient history)"
    )
    print("  REGRESSION(a) 2-centroid blob + fabricated dwell -> 0 ok")

    # Sanity: bump the SAME blob up to exactly MIN_HISTORY stationary centroids
    # with a genuine timeline -> the real positive still fires (the gate is not
    # over-broad; it only rejects under-observed tracks).
    real_blob = dict(noise_blob)
    real_blob["track_id"] = 13
    real_blob["centroid_history"] = [(200, 500), (201, 499),
                                     (199, 501), (200, 500)]  # MIN_HISTORY pts
    real_blob["first_seen"] = 0.0
    real_blob["last_seen"] = thr + 3.0      # genuine timeline above threshold
    real_blob.pop("dwell_seconds", None)    # rely purely on the timeline
    ctx_real = FrameContext(
        detections=[], timestamp="2026-06-20T10:00:00",
        frame=frame, tracks={13: real_blob}, camera_config=cfg, fps=1.0,
    )
    real_cands = det.detect(ctx_real)
    assert len(real_cands) == 1, f"min-history real positive should fire, got {real_cands}"
    assert abs(real_cands[0].extra["dwell_seconds"] - (thr + 3.0)) < 1e-6, real_cands[0].extra
    print("  REGRESSION(b) MIN_HISTORY real positive -> 1 ok")

    # ---- GUARD: no tracks / no config -> [] (analytics skips this type) ----
    assert det.detect(FrameContext(detections=[], timestamp="t",
                                   tracks=None, camera_config=cfg)) == []
    assert det.detect(FrameContext(detections=[], timestamp="t",
                                   tracks={7: pos_track}, camera_config=None)) == []
    print("  GUARDS (missing tracks/config) -> 0 ok")

    # ---- Fallback dwell from first_seen/last_seen/fps (no dwell_seconds) ----
    fb_track = dict(pos_track)
    fb_track.pop("dwell_seconds")
    fb_track["track_id"] = 11
    fb_track["first_seen"] = 0.0
    fb_track["last_seen"] = 20.0   # 20 frames / 2 fps = 10s
    ctx_fb = FrameContext(
        detections=[], timestamp="t", frame=frame,
        tracks={11: fb_track}, camera_config=cfg, fps=2.0,
    )
    fb = det.detect(ctx_fb)
    expected_dwell = 20.0 / 2.0  # 10s, above thr=8
    if expected_dwell >= thr:
        assert len(fb) == 1, fb
        assert abs(fb[0].extra["dwell_seconds"] - expected_dwell) < 1e-6, fb[0].extra
        print(f"  FALLBACK dwell ok: {fb[0].extra['dwell_seconds']:.1f}s")

    print("PASS")
