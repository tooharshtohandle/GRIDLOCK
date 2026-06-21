"""
End-to-end integration self-test for ALL 7 violation types.

The demo video naturally exercises helmet / triple_riding / wrong_side_driving,
but illegal_parking, red_light and stop_line need engineered tracks (dwell,
line-crossing) and seatbelt needs a VLM reply. This test builds a synthetic
FrameContext that TRIGGERS each detector, runs the registry, routes via the real
confidence_router (applying the VLM-lead / cannot_tell caps exactly like the
pipeline), and persists into a fresh DB — then asserts every type produced a
correctly-routed record. Deterministic, no real model/clip needed.

Run: python scripts/test_multiviolation.py
"""
import os
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.registry import FrameContext, run_detectors, load_builtin_detectors, REGISTRY
from src.detection.camera_config import load_camera_config, write_sample_config
from src.enforcement.confidence_router import compute_overall_confidence, route_violation, get_routing_thresholds
from src.analytics import db_manager as db

TS = "2026-06-20T09:00:00"


def _det(cn, bbox, conf=0.8, source="helmet_model", cid=0):
    return {"class_name": cn, "confidence": conf, "bbox": bbox, "class_id": cid, "source": source}


def _track(tid, ttype, centroid, history, hits=10, first=0, last=20, dwell=None):
    t = {"track_id": tid, "type": ttype, "box": [centroid[0]-20, centroid[1]-20, centroid[0]+20, centroid[1]+20],
         "centroid": centroid, "centroid_history": history, "hits": hits,
         "first_seen": first, "last_seen": last}
    if dwell is not None:
        t["dwell_seconds"] = dwell
    return t


def route_candidate(c):
    """Replicate the pipeline routing + caps to get the final tier for a candidate."""
    if c.cannot_tell:
        return "analytics_only", round(compute_overall_confidence(c.evidence_strength, c.plate_confidence, c.violation_type), 4)
    overall = compute_overall_confidence(c.evidence_strength, c.plate_confidence, c.violation_type)
    r = route_violation(overall, c.violation_type)
    tier = r["tier"]
    if c.vlm_lead_only and tier == "auto_challan":
        tier = "human_review"
    return tier, round(overall, 4)


def main():
    write_sample_config("CAM_DEMO_01")
    cfg = load_camera_config("CAM_DEMO_01")
    load_builtin_detectors()
    assert len(REGISTRY) == 7, f"expected 7 detectors, got {len(REGISTRY)}"

    poly = cfg.no_park_polygons[0]["points"]          # bus_stop_zone (left-bottom)
    inside = (200, 500)                                 # inside the no-park polygon
    lane = next(l for l in cfg.lane_directions if l["name"] == "northbound_right")  # heading 90
    in_lane = (900, 250)                                # inside the right lane zone
    stop_seg = cfg.stop_lines[0]["segment"]             # [[450,360],[1150,360]]

    import numpy as np
    frame = np.zeros((720, 1280, 3), dtype="uint8")

    # ----- Build one trigger scenario per violation type ----------------------
    scenarios = {}

    # helmet (A) — a no-helmet box
    scenarios["helmet"] = FrameContext(
        detections=[_det("no-helmet", [100, 100, 150, 180], 0.83, "helmet_model", 2),
                    _det("number-plate", [110, 160, 145, 178], 0.7, "helmet_model", 3)],
        timestamp=TS, frame=None, tracks=None, camera_config=cfg)

    # triple_riding (B) — a bike + 3 overlapping persons (geometric fallback path)
    bike = _det("motorcycle", [300, 300, 380, 420], 0.8, "coco_model", 3)
    persons = [_det("person", [300+i*8, 280, 360+i*8, 400], 0.8, "coco_model", 0) for i in range(3)]
    scenarios["triple_riding"] = FrameContext(
        detections=[bike] + persons, timestamp=TS, frame=None, tracks=None, camera_config=cfg)

    # seatbelt (B) — needs a car + frame + a VLM reply (monkeypatched below)
    scenarios["seatbelt"] = FrameContext(
        detections=[_det("car", [500, 300, 700, 480], 0.85, "coco_model", 2)],
        timestamp=TS, frame=frame, tracks=None, camera_config=cfg)

    # illegal_parking (C+D) — stationary vehicle inside the no-park polygon, long dwell
    park_tracks = {1: _track(1, "car", inside, [inside] * 12, hits=12, first=0, last=40, dwell=cfg.dwell_seconds_threshold + 5)}
    scenarios["illegal_parking"] = FrameContext(
        detections=[], timestamp=TS, frame=frame, tracks=park_tracks, camera_config=cfg, fps=1.0)

    # wrong_side_driving (C) — a CAR in the northbound (heading 90) lane moving
    # consistently DOWN (~270) with enough history + displacement to clear the new
    # precision gates (>=5 centroids, displacement > box-diagonal, consistent heading).
    ww_hist = [(900, 80), (900, 140), (900, 200), (900, 260), (900, 320), (900, 380)]
    ww_tracks = {2: _track(2, "car", (900, 380), ww_hist, hits=8, first=0, last=16)}
    scenarios["wrong_side_driving"] = FrameContext(
        detections=[], timestamp=TS, frame=frame, tracks=ww_tracks, camera_config=cfg, fps=1.0)

    # red_light + stop_line (D) — vehicle crossing the stop line (y=360) while red
    cross_hist = [(800, 300), (800, 420)]
    sig_tracks = {3: _track(3, "car", (800, 420), cross_hist, hits=3, first=0, last=6)}
    scenarios["red_light"] = FrameContext(
        detections=[], timestamp=TS, frame=frame, tracks=sig_tracks, camera_config=cfg,
        signal_state="red", fps=1.0)
    scenarios["stop_line"] = scenarios["red_light"]   # same context triggers both D detectors

    # ----- Monkeypatch the VLM for the seatbelt scenario ----------------------
    import src.detection.detectors.seatbelt_detector as sb
    sb.vlm_available = lambda: True
    sb.vlm_json = lambda *a, **k: {"wearing_seatbelt": False, "cannot_tell": False,
                                   "confidence": "medium", "reason": "no strap visible"}

    # ----- Run detectors, route, persist --------------------------------------
    test_db = ROOT / "data" / "test_multiviolation.db"
    if test_db.exists():
        test_db.unlink()
    db.init_db(test_db)

    found = {}
    print("=" * 70)
    print("Multi-violation end-to-end self-test (7 types)")
    print("=" * 70)
    for vtype, ctx in scenarios.items():
        cands = run_detectors(ctx, video=True)
        match = [c for c in cands if c.violation_type == vtype]
        assert match, f"[FAIL] no candidate produced for '{vtype}' (got {[c.violation_type for c in cands]})"
        c = match[0]
        tier, overall = route_candidate(c)
        rid = db.insert_violation({
            "plate_number": c.plate_text, "plate_confidence": c.plate_confidence,
            "violation_type": vtype, "detection_confidence": round(c.evidence_strength, 4),
            "overall_confidence": overall, "routing_tier": tier,
            "source_type": "cctv", "camera_id": "CAM_DEMO_01",
            "latitude": 12.9759, "longitude": 77.6050, "intersection_name": "Test Junction",
            "timestamp": TS, "weather_condition": "Clear", "preprocessing_applied": "none",
            "status": "pending",
        }, db_path=test_db)
        found[vtype] = (c, tier, overall, rid)
        print(f"  {vtype:20s} strength={c.evidence_strength:.2f} mech={c.mechanism:4s} "
              f"lead_only={int(c.vlm_lead_only)} cannot_tell={int(c.cannot_tell)} "
              f"-> overall={overall:.3f} tier={tier:14s} id={rid}")

    # ----- Assertions ---------------------------------------------------------
    canonical = ["helmet", "triple_riding", "seatbelt", "wrong_side_driving",
                 "illegal_parking", "red_light", "stop_line"]
    assert set(found) == set(canonical), f"missing types: {set(canonical) - set(found)}"
    # Safety: VLM-lead types (seatbelt, triple_riding) must NEVER auto-challan.
    for vt in ("seatbelt", "triple_riding"):
        assert found[vt][1] != "auto_challan", f"{vt} must never auto-challan"
    # The uncalibrated/review-biased types must not auto-challan either.
    for vt in ("seatbelt", "wrong_side_driving", "illegal_parking", "stop_line"):
        assert found[vt][1] != "auto_challan", f"{vt} (uncalibrated) must not auto-challan"
    # DB has exactly 7 rows, one per type.
    stats = db.get_stats(test_db)
    assert stats["total"] == 7, f"expected 7 DB rows, got {stats['total']}"
    assert len(stats["by_type"]) == 7, f"expected 7 distinct types, got {stats['by_type']}"

    print("-" * 70)
    print("DB by type:", stats["by_type"])
    print("DB by tier:", stats["by_tier"])
    print("ALL 7 VIOLATION TYPES EXERCISED END-TO-END — PASS")


if __name__ == "__main__":
    main()
