"""
db_manager.py — SQLite persistence layer for the Gridlock traffic-violation system.

Responsibilities
----------------
- Create / initialise the `violations` and `evidence` tables (exact hackathon schema).
- Insert violations and evidence rows (ignoring unknown keys, stamping created_at).
- Query violations with a flexible, parameterised filter dictionary.
- Update arbitrary violation columns by id.
- Produce aggregate statistics (totals + grouped count maps) for the dashboard.
- Run raw read-only SQL on behalf of the LLM analytics layer.
- Generate realistic fake violations and bulk-insert them (reused by other modules).

All SQL is parameterised; the connection uses sqlite3.Row so every read returns
plain dicts. This module is independently testable via the __main__ block below.
"""

import sys
import pathlib

# Make this module runnable both as "python src/analytics/db_manager.py" and
# as "python -m src.analytics.db_manager" by ensuring the project root is importable.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "violations.db"

# Exact column lists per the hackathon schema. Used to filter incoming dicts so
# callers can pass extra keys without breaking the INSERT.
VIOLATION_COLUMNS = [
    "plate_number",
    "plate_confidence",
    "violation_type",
    "detection_confidence",
    "overall_confidence",
    "routing_tier",
    "source_type",
    "camera_id",
    "latitude",
    "longitude",
    "intersection_name",
    "timestamp",
    "weather_condition",
    "preprocessing_applied",
    "evidence_image_path",
    "merged_with",
    "status",
    "created_at",
]

EVIDENCE_COLUMNS = [
    "violation_id",
    "source_type",
    "image_path",
    "camera_id",
    "timestamp",
    "raw_image_path",
]

# Vocabulary used by the fake-data generator (kept consistent with the rest of
# the system: violation types, tiers, sources, weather, Bengaluru hotspots).
VIOLATION_TYPES = [
    "helmet", "triple_riding", "seatbelt", "wrong_side_driving",
    "illegal_parking", "red_light", "stop_line",
]
ROUTING_TIERS = ["auto_challan", "human_review", "analytics_only"]
SOURCE_TYPES = ["cctv", "bodycam", "citizen_app"]
WEATHER_CONDITIONS = ["Clear", "Haze/Fog", "Rain/Low-light"]
STATUSES = ["pending", "challan_issued", "under_review", "dismissed"]

# Bengaluru intersections with approximate (lat, lon) coordinates.
BENGALURU_INTERSECTIONS = [
    ("MG Road Junction", 12.9758, 77.6045),
    ("Silk Board", 12.9172, 77.6228),
    ("Hebbal Flyover", 13.0358, 77.5970),
    ("KR Puram", 13.0076, 77.6960),
    ("Marathahalli", 12.9560, 77.7010),
    ("Electronic City", 12.8452, 77.6602),
]

# Plate format helpers for realistic Indian (Karnataka) plates: KA 01 AB 1234.
_KA_RTO_CODES = ["01", "02", "03", "04", "05", "09", "41", "51", "53"]
_PLATE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


# --------------------------------------------------------------------------- #
# Connection helper                                                            #
# --------------------------------------------------------------------------- #

def _connect(db_path):
    """Open a SQLite connection with Row factory and foreign keys enabled.

    The parent directory is created on demand so a fresh DB path just works.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


# --------------------------------------------------------------------------- #
# Schema                                                                       #
# --------------------------------------------------------------------------- #

def init_db(db_path=DEFAULT_DB):
    """Create the `violations` and `evidence` tables if they do not exist.

    Returns the resolved db_path so callers can chain.
    """
    print(f"[db] Initialising database at {db_path}")
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS violations (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number          TEXT,
                plate_confidence      REAL,
                violation_type        TEXT,
                detection_confidence  REAL,
                overall_confidence    REAL,
                routing_tier          TEXT,
                source_type           TEXT,
                camera_id             TEXT,
                latitude              REAL,
                longitude             REAL,
                intersection_name     TEXT,
                timestamp             TEXT,
                weather_condition     TEXT,
                preprocessing_applied TEXT,
                evidence_image_path   TEXT,
                merged_with           TEXT,
                status                TEXT,
                created_at            TEXT
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evidence (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                violation_id   INTEGER,
                source_type    TEXT,
                image_path     TEXT,
                camera_id      TEXT,
                timestamp      TEXT,
                raw_image_path TEXT,
                FOREIGN KEY (violation_id) REFERENCES violations (id)
            );
            """
        )
        conn.commit()
        print("[db] Schema ready (tables: violations, evidence)")
    finally:
        conn.close()
    return Path(db_path)


# --------------------------------------------------------------------------- #
# Inserts                                                                      #
# --------------------------------------------------------------------------- #

def _filtered_row(data, allowed_columns):
    """Return a dict containing only keys that are valid table columns."""
    return {k: data[k] for k in allowed_columns if k in data}


def insert_violation(violation_dict, db_path=DEFAULT_DB):
    """Insert one violation row and return its new integer id.

    Unknown keys are ignored; `created_at` is set to now if absent.
    """
    row = _filtered_row(violation_dict, VIOLATION_COLUMNS)
    row.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))

    if not row:
        raise ValueError("insert_violation: no recognised columns in input dict")

    columns = list(row.keys())
    placeholders = ", ".join("?" for _ in columns)
    col_sql = ", ".join(columns)
    sql = f"INSERT INTO violations ({col_sql}) VALUES ({placeholders})"

    conn = _connect(db_path)
    try:
        cur = conn.execute(sql, [row[c] for c in columns])
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def insert_evidence(evidence_dict, db_path=DEFAULT_DB):
    """Insert one evidence row and return its new integer id.

    Unknown keys are ignored. (Evidence has no created_at column.)
    """
    row = _filtered_row(evidence_dict, EVIDENCE_COLUMNS)
    if not row:
        raise ValueError("insert_evidence: no recognised columns in input dict")

    columns = list(row.keys())
    placeholders = ", ".join("?" for _ in columns)
    col_sql = ", ".join(columns)
    sql = f"INSERT INTO evidence ({col_sql}) VALUES ({placeholders})"

    conn = _connect(db_path)
    try:
        cur = conn.execute(sql, [row[c] for c in columns])
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Queries                                                                      #
# --------------------------------------------------------------------------- #

def query_violations(filters=None, db_path=DEFAULT_DB):
    """Query violations with an optional filter dict; return list[dict].

    Supported filter keys:
        date_from      -> timestamp >= value
        date_to        -> timestamp <= value
        violation_type -> exact match
        routing_tier   -> exact match
        intersection   -> LIKE %value% on intersection_name
        plate_number   -> exact match
        source_type    -> exact match
        status         -> exact match

    Results are ordered by timestamp descending (most recent first).
    """
    filters = filters or {}
    clauses = []
    params = []

    if filters.get("date_from"):
        clauses.append("timestamp >= ?")
        params.append(filters["date_from"])
    if filters.get("date_to"):
        clauses.append("timestamp <= ?")
        params.append(filters["date_to"])
    if filters.get("violation_type"):
        clauses.append("violation_type = ?")
        params.append(filters["violation_type"])
    if filters.get("routing_tier"):
        clauses.append("routing_tier = ?")
        params.append(filters["routing_tier"])
    if filters.get("intersection"):
        clauses.append("intersection_name LIKE ?")
        params.append(f"%{filters['intersection']}%")
    if filters.get("plate_number"):
        clauses.append("plate_number = ?")
        params.append(filters["plate_number"])
    if filters.get("source_type"):
        clauses.append("source_type = ?")
        params.append(filters["source_type"])
    if filters.get("status"):
        clauses.append("status = ?")
        params.append(filters["status"])

    sql = "SELECT * FROM violations"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY timestamp DESC"

    conn = _connect(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_violation(violation_id, updates, db_path=DEFAULT_DB):
    """Update arbitrary recognised columns of one violation by id.

    Returns the number of rows affected (0 or 1). Unknown keys are ignored.
    """
    row = _filtered_row(updates, VIOLATION_COLUMNS)
    if not row:
        raise ValueError("update_violation: no recognised columns to update")

    set_sql = ", ".join(f"{c} = ?" for c in row)
    sql = f"UPDATE violations SET {set_sql} WHERE id = ?"
    params = list(row.values()) + [violation_id]

    conn = _connect(db_path)
    try:
        cur = conn.execute(sql, params)
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Statistics                                                                   #
# --------------------------------------------------------------------------- #

def _count_map(conn, column):
    """Return a {value: count} map for a grouped column, skipping NULLs."""
    sql = (
        f"SELECT {column} AS k, COUNT(*) AS c "
        f"FROM violations WHERE {column} IS NOT NULL "
        f"GROUP BY {column} ORDER BY c DESC"
    )
    return {row["k"]: row["c"] for row in conn.execute(sql).fetchall()}


def get_stats(db_path=DEFAULT_DB):
    """Return aggregate stats: total plus grouped count maps.

    Shape:
        {
          "total": int,
          "by_type":    {violation_type: count, ...},
          "by_tier":    {routing_tier: count, ...},
          "by_weather": {weather_condition: count, ...},
          "by_source":  {source_type: count, ...},
        }
    """
    conn = _connect(db_path)
    try:
        total = conn.execute("SELECT COUNT(*) AS c FROM violations").fetchone()["c"]
        return {
            "total": total,
            "by_type": _count_map(conn, "violation_type"),
            "by_tier": _count_map(conn, "routing_tier"),
            "by_weather": _count_map(conn, "weather_condition"),
            "by_source": _count_map(conn, "source_type"),
        }
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Raw SQL (for the LLM analytics layer)                                        #
# --------------------------------------------------------------------------- #

def execute_raw(sql, params=(), db_path=DEFAULT_DB):
    """Execute a raw SQL statement and return list[dict] of resulting rows.

    Intended for the natural-language analytics layer. For non-SELECT statements
    that return no rows, an empty list is returned. Errors are not swallowed so
    the caller can surface them to the user.
    """
    conn = _connect(db_path)
    try:
        cur = conn.execute(sql, params)
        if cur.description is None:
            conn.commit()
            return []
        return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Fake-data generation (reusable by other modules)                            #
# --------------------------------------------------------------------------- #

def _random_plate():
    """Generate a realistic Karnataka plate string, e.g. 'KA 01 AB 1234'."""
    rto = random.choice(_KA_RTO_CODES)
    letters = "".join(random.choice(_PLATE_LETTERS) for _ in range(2))
    number = random.randint(1, 9999)
    return f"KA {rto} {letters} {number:04d}"


def make_fake_violation(now=None):
    """Build one realistic fake violation dict matching the schema.

    Timestamps are spread across the last ~7 days; roughly a third land in the
    8-10 AM rush window so time-of-day analytics have signal. The returned dict
    is ready to pass straight to insert_violation().
    """
    now = now or datetime.now()

    days_ago = random.randint(0, 6)
    # ~1/3 of the rows are pinned to the morning rush (08:00-10:00) so downstream
    # analytics (e.g. "violations between 8 and 10 AM") have meaningful counts.
    if random.random() < 0.34:
        hour = random.randint(8, 9)
    else:
        hour = random.randint(0, 23)
    minute = random.randint(0, 59)
    second = random.randint(0, 59)

    ts = (now - timedelta(days=days_ago)).replace(
        hour=hour, minute=minute, second=second, microsecond=0
    )

    intersection, lat, lon = random.choice(BENGALURU_INTERSECTIONS)
    # Jitter the coordinates a touch so dedup/spatial logic has variety.
    lat += random.uniform(-0.0015, 0.0015)
    lon += random.uniform(-0.0015, 0.0015)

    violation_type = random.choice(VIOLATION_TYPES)
    source_type = random.choice(SOURCE_TYPES)
    weather = random.choice(WEATHER_CONDITIONS)

    detection_conf = round(random.uniform(0.45, 0.99), 3)
    plate_conf = round(random.uniform(0.40, 0.98), 3)
    # Derive overall + tier from the REAL router so the seeded demo DB is exactly
    # consistent with what the live pipeline would produce (adversarial-audit fix:
    # the old random tier contradicted the router on ~half the rows). With the
    # router's uncalibrated-types posture, only helmet can land in auto_challan.
    from src.enforcement.confidence_router import (
        compute_overall_confidence, route_violation)
    overall_conf = round(compute_overall_confidence(detection_conf, plate_conf, violation_type), 3)
    routing_tier = route_violation(overall_conf, violation_type)["tier"]

    preprocessing = "adaptive_clahe" if weather != "Clear" else "none"
    cam_num = random.randint(1, 12)

    return {
        "plate_number": _random_plate(),
        "plate_confidence": plate_conf,
        "violation_type": violation_type,
        "detection_confidence": detection_conf,
        "overall_confidence": overall_conf,
        "routing_tier": routing_tier,
        "source_type": source_type,
        "camera_id": f"CAM_{cam_num:02d}",
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "intersection_name": intersection,
        "timestamp": ts.isoformat(timespec="seconds"),
        "weather_condition": weather,
        "preprocessing_applied": preprocessing,
        "evidence_image_path": f"data/evidence/violation_{random.randint(1000, 9999)}.jpg",
        "merged_with": None,
        "status": random.choice(STATUSES),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def insert_sample_violations(n=20, db_path=DEFAULT_DB, seed=None):
    """Generate and insert N realistic fake violations; return list of new ids.

    Ensures the schema exists first. Useful for demos, dashboard previews and
    self-tests across the codebase.
    """
    if seed is not None:
        random.seed(seed)
    init_db(db_path)
    print(f"[db] Inserting {n} sample violations into {db_path}")
    ids = []
    for _ in range(n):
        ids.append(insert_violation(make_fake_violation(), db_path=db_path))
    print(f"[db] Inserted {len(ids)} sample violations (ids {ids[0]}..{ids[-1]})")
    return ids


# --------------------------------------------------------------------------- #
# Self-test                                                                    #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import json

    test_db = PROJECT_ROOT / "data" / "test_violations.db"

    # Start from a clean slate so repeated runs are deterministic in count.
    if test_db.exists():
        test_db.unlink()
        print(f"[db] Removed existing {test_db}")

    print("=" * 70)
    print("Gridlock db_manager self-test")
    print("=" * 70)

    init_db(test_db)
    new_ids = insert_sample_violations(20, db_path=test_db, seed=42)

    # Attach a couple of evidence rows to exercise insert_evidence().
    first_id = new_ids[0]
    ev_id = insert_evidence(
        {
            "violation_id": first_id,
            "source_type": "cctv",
            "image_path": "data/evidence/violation_0001.jpg",
            "camera_id": "CAM_01",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "raw_image_path": "data/raw/violation_0001_raw.jpg",
            "ignored_unknown_key": "should be dropped",
        },
        db_path=test_db,
    )
    print(f"[db] Inserted evidence row id={ev_id} for violation id={first_id}")

    # Exercise update_violation.
    affected = update_violation(first_id, {"status": "challan_issued"}, db_path=test_db)
    print(f"[db] update_violation affected {affected} row(s)")

    # Exercise query_violations with a few filters.
    helmets = query_violations({"violation_type": "helmet"}, db_path=test_db)
    print(f"[db] query_violations(violation_type=helmet) -> {len(helmets)} rows")

    morning = query_violations(
        {
            "date_from": (datetime.now() - timedelta(days=7))
            .replace(hour=8, minute=0, second=0, microsecond=0)
            .isoformat(timespec="seconds")
        },
        db_path=test_db,
    )
    print(f"[db] query_violations(date_from=7d ago) -> {len(morning)} rows")

    silk = query_violations({"intersection": "Silk"}, db_path=test_db)
    print(f"[db] query_violations(intersection LIKE Silk) -> {len(silk)} rows")

    # Exercise execute_raw (used by the LLM layer).
    raw = execute_raw(
        "SELECT violation_type, COUNT(*) AS c FROM violations GROUP BY violation_type",
        db_path=test_db,
    )
    print(f"[db] execute_raw grouped result -> {raw}")

    # Final stats.
    stats = get_stats(test_db)
    print("-" * 70)
    print("get_stats():")
    print(json.dumps(stats, indent=2))
    print("-" * 70)

    # Sanity assertions so a regression surfaces loudly.
    assert stats["total"] == 20, f"expected 20 rows, got {stats['total']}"
    assert sum(stats["by_type"].values()) == 20, "by_type counts must sum to total"
    assert stats["by_tier"], "by_tier should be non-empty"
    assert stats["by_weather"], "by_weather should be non-empty"
    assert stats["by_source"], "by_source should be non-empty"
    print("[db] All self-test assertions passed.")
