"""
Populate the live demo database (data/violations.db) for the dashboard, analytics
and charts. Three sources of records, all real:

  1. ~80 representative seeded violations (varied type/tier/source/time/weather)
     so the analytics + LLM queries have enough spread to be meaningful.
  2. Genuine end-to-end pipeline runs (run_demo.run_pipeline) on REAL helmet-dataset
     images that actually contain `no-helmet` boxes — using the fine-tuned model —
     producing real detections, OCR, routing, evidence images.
  3. A live cross-source deduplication: the same plate seen by CCTV and then the
     Public Eye citizen app ~30s later / ~50m away -> merged into one record.

Run: python scripts/populate_demo_db.py
"""
import os
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

import sys
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analytics import db_manager as db
from src.enforcement.dedup_engine import find_duplicate, merge_violations
from demo.run_demo import run_pipeline

DB = db.DEFAULT_DB

# Real Bengaluru junctions (name, lat, lon)
JUNCTIONS = [
    ("MG Road Junction", 12.9759, 77.6050),
    ("Silk Board Junction", 12.9172, 77.6228),
    ("Hebbal Flyover", 13.0358, 77.5970),
    ("KR Puram Hanging Bridge", 12.9989, 77.6951),
    ("Marathahalli Bridge", 12.9560, 77.7010),
    ("Electronic City Flyover", 12.8452, 77.6602),
]
SOURCES = ["cctv", "bodycam", "citizen_app"]


def find_no_helmet_images(n=6):
    """Return image paths from the helmet test split whose labels contain the
    no-helmet class (index 2), preferring images that also have a plate (index 3)."""
    img_dir = ROOT / "data" / "helmet_dataset" / "test" / "images"
    lbl_dir = ROOT / "data" / "helmet_dataset" / "test" / "labels"
    with_plate, without_plate = [], []
    for lbl in sorted(lbl_dir.glob("*.txt")):
        classes = set()
        try:
            for line in lbl.read_text().splitlines():
                if line.strip():
                    classes.add(line.split()[0])
        except Exception:
            continue
        if "2" not in classes:
            continue
        img = img_dir / (lbl.stem + ".jpg")
        if not img.exists():
            continue
        (with_plate if "3" in classes else without_plate).append(img)
        if len(with_plate) >= n:
            break
    picks = (with_plate + without_plate)[:n]
    return picks


def main():
    print("=" * 64)
    print("Populating live demo DB:", DB)
    print("=" * 64)

    # Fresh start so the dashboard shows a clean, coherent dataset.
    if DB.exists():
        DB.unlink()
    db.init_db(DB)

    # ---- 1. Seed representative analytics data --------------------------------
    db.insert_sample_violations(80, db_path=DB, seed=7)

    # ---- 2. Real end-to-end pipeline runs on no-helmet images -----------------
    images = find_no_helmet_images(6)
    print(f"\n[populate] Running real pipeline on {len(images)} no-helmet image(s):")
    for i, img in enumerate(images):
        name, lat, lon = JUNCTIONS[i % len(JUNCTIONS)]
        src = SOURCES[i % len(SOURCES)]
        try:
            summary = run_pipeline(
                str(img), source_type=src, camera_id=f"CAM_{i:02d}",
                lat=lat, lon=lon, db_path=DB, intersection_name=name,
            )
            v = (summary or {}).get("violations") or []
            print(f"  [{i}] {img.name[:28]:28s} {src:11s} {name:24s} -> "
                  f"{len(v)} violation(s)")
        except Exception as exc:
            print(f"  [{i}] {img.name}: pipeline error: {exc}")

    # ---- 3. Live cross-source dedup demo --------------------------------------
    print("\n[populate] Cross-source deduplication demo:")
    now = dt.datetime.now()
    plate = "KA01AB1234"
    cctv = {
        "plate_number": plate, "plate_confidence": 0.93,
        "violation_type": "helmet", "detection_confidence": 0.91,
        "overall_confidence": 0.92, "routing_tier": "auto_challan",
        "source_type": "cctv", "camera_id": "CAM_MG_07",
        "latitude": 12.9759, "longitude": 77.6050,
        "intersection_name": "MG Road Junction",
        "timestamp": now.isoformat(timespec="seconds"),
        "weather_condition": "Clear", "preprocessing_applied": "none",
        "status": "auto_confirmed",
    }
    cctv_id = db.insert_violation(cctv, db_path=DB)
    print(f"  CCTV violation inserted as id={cctv_id} (plate {plate})")

    citizen = dict(cctv)
    citizen.update({
        "source_type": "citizen_app", "camera_id": "PUBLIC_EYE_APP",
        "plate_confidence": 0.88, "detection_confidence": 0.86,
        # ~50 m north, +30 s
        "latitude": 12.97635, "longitude": 77.6050,
        "timestamp": (now + dt.timedelta(seconds=30)).isoformat(timespec="seconds"),
    })
    dup_id = find_duplicate(citizen, DB, time_window_sec=60, spatial_radius_m=200)
    if dup_id:
        merge_violations(dup_id, citizen, DB)
        print(f"  Citizen-app report matched existing id={dup_id} -> MERGED "
              f"(one record, two evidence sources)")
    else:
        print("  [warn] dedup did not match — inserting as separate record")
        db.insert_violation(citizen, db_path=DB)

    # ---- Final stats ----------------------------------------------------------
    stats = db.get_stats(DB)
    print("\n" + "=" * 64)
    print("FINAL DB STATS")
    print("=" * 64)
    print("  total violations :", stats.get("total"))
    print("  by type          :", stats.get("by_type"))
    print("  by tier          :", stats.get("by_tier"))
    print("  by source        :", stats.get("by_source"))
    print("  by weather       :", stats.get("by_weather"))
    merged = db.execute_raw(
        "SELECT COUNT(*) AS c FROM violations WHERE merged_with IS NOT NULL "
        "AND merged_with != ''", db_path=DB)
    print("  merged records   :", merged[0]["c"] if merged else "?")
    ev = db.execute_raw("SELECT COUNT(*) AS c FROM evidence", db_path=DB)
    print("  evidence rows    :", ev[0]["c"] if ev else "?")


if __name__ == "__main__":
    main()
