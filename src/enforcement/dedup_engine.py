"""
dedup_engine.py — Multi-source violation deduplication for Gridlock.

Differentiator #2: the same real-world violation can arrive from several
independent sources — a fixed CCTV camera, an officer's bodycam, and a
citizen-app upload. Persisting all three as separate "violations" inflates the
challan count and double-penalises the offender. This module collapses such
records into a single confirmed violation backed by multiple evidence rows.

A new violation is considered a DUPLICATE of an existing one when ALL of these
hold simultaneously:
    1. Same plate (EXACT match after normalising spaces/punctuation + uppercasing;
       both plates must be >= MIN_PLATE_LEN chars, empty/short reads never match).
       NB: fuzzy edit-distance matching is deliberately NOT used for hard merges —
       it false-merges distinct vehicles 1 edit apart (see _plates_match).
    2. Timestamps within +/- time_window_sec seconds (default 60s).
    3. Locations within spatial_radius_m metres (haversine, default 200m).
    4. Same or compatible violation_type.

Public API
----------
    haversine(lat1, lon1, lat2, lon2) -> float (metres)
    find_duplicate(new_violation, db_path, time_window_sec=60,
                   spatial_radius_m=200) -> str | None
    merge_violations(existing_id, new_violation, db_path) -> dict

This module is independently testable via the __main__ block at the bottom
(`python src/enforcement/dedup_engine.py`).
"""

import sys
import pathlib

# Make this module runnable both as "python src/enforcement/dedup_engine.py"
# and as "python -m src.enforcement.dedup_engine" by ensuring the project root
# is importable before importing any sibling src modules.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import math
from datetime import datetime
from pathlib import Path

from src.analytics.db_manager import (  # noqa: E402
    DEFAULT_DB,
    init_db,
    insert_evidence,
    update_violation,
    execute_raw,
)

# --------------------------------------------------------------------------- #
# Constants                                                                    #
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Mean Earth radius in metres (used by the haversine great-circle formula).
_EARTH_RADIUS_M = 6_371_000.0

# Default matching windows (the hackathon spec: +/-60s, +/-200m).
DEFAULT_TIME_WINDOW_SEC = 60
DEFAULT_SPATIAL_RADIUS_M = 200

# Minimum number of alphanumeric characters a normalised plate must have before
# it is allowed to drive a dedup. Indian plates are ~9-10 chars (e.g.
# "KA01AB1234"); anything shorter is almost certainly a partial/garbled OCR read.
# Two such fragments must NEVER be treated as the same plate, otherwise a failed
# OCR would silently fuse two genuinely different riders into one challan. We pick
# 6 as a conservative floor: it tolerates a missing state/series block but still
# rejects 2-3 char garbage like "KA1".
MIN_PLATE_LEN = 6

# Violation types that should be treated as the same offence when fusing
# sources. The vocabulary is "helmet", "triple_riding", "red_light"; by default
# a type is only compatible with itself, but we keep a small map so future
# aliases (e.g. "no_helmet" -> "helmet") can be folded in centrally.
_VIOLATION_ALIASES = {
    "no_helmet": "helmet",
    "without_helmet": "helmet",
    "no-helmet": "helmet",
    "triple": "triple_riding",
    "triple_ride": "triple_riding",
    "redlight": "red_light",
    "red-light": "red_light",
    "signal_jump": "red_light",
}


# --------------------------------------------------------------------------- #
# Geospatial helper                                                            #
# --------------------------------------------------------------------------- #

def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance between two lat/lon points, in metres.

    Args:
        lat1, lon1: Decimal degrees of the first point.
        lat2, lon2: Decimal degrees of the second point.

    Returns:
        Distance in metres (float). Returns float('inf') if any coordinate is
        missing/non-numeric so callers treat "unknown location" as "not nearby".
    """
    try:
        lat1f, lon1f, lat2f, lon2f = (
            float(lat1),
            float(lon1),
            float(lat2),
            float(lon2),
        )
    except (TypeError, ValueError):
        return float("inf")

    phi1 = math.radians(lat1f)
    phi2 = math.radians(lat2f)
    d_phi = math.radians(lat2f - lat1f)
    d_lambda = math.radians(lon2f - lon1f)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return _EARTH_RADIUS_M * c


# --------------------------------------------------------------------------- #
# Matching primitives                                                          #
# --------------------------------------------------------------------------- #

def _normalise_plate(plate):
    """Strip spaces/punctuation and uppercase a plate string for comparison."""
    if not plate:
        return ""
    return "".join(ch for ch in str(plate).upper() if ch.isalnum())


def _levenshtein(a, b):
    """Levenshtein edit distance between two strings (substitution/insert/delete).

    Classic dynamic-programming implementation with two rolling rows so memory is
    O(min(len)). Returns the minimum number of single-character edits to turn
    ``a`` into ``b``. Unlike a positional character-diff, this aligns the strings,
    so a single inserted/deleted character ANYWHERE (not just at the tail) counts
    as exactly one edit — which is what an OCR slip actually produces.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Keep the shorter string as the inner dimension for less memory.
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(
                min(
                    previous[j] + 1,       # deletion
                    current[j - 1] + 1,    # insertion
                    previous[j - 1] + cost,  # substitution / match
                )
            )
        previous = current
    return previous[-1]


def _plates_match(plate_a, plate_b, max_diff=0):
    """True if two plates refer to the same vehicle.

    Plates are first normalised (spaces/punctuation removed, uppercased) so that
    formatting differences ("KA 01 AB 1234" vs "KA01AB1234") collapse to one
    string. By default (``max_diff=0``) a match requires an EXACT normalised
    equality.

    ENFORCEMENT-SAFETY RATIONALE (changed after adversarial review): the merge is
    a HARD merge — two records become one. Treating plates within 1 Levenshtein
    edit as identical FALSELY MERGES genuinely different vehicles (e.g. KA01AB1234
    and KA01AB1235 are two distinct bikes), which DROPS a real violation and can
    attribute evidence to the wrong plate. In enforcement, a missed dedup (two
    challans, one of which the citizen disputes) is recoverable; a false merge
    (an offender escaping, or the wrong citizen fined) is not. So fuzzy
    edit-distance matching is NO LONGER used for hard merges. The Levenshtein
    machinery and ``max_diff`` argument are retained only for a possible future
    "flag as POSSIBLE duplicate for human review" path — never for auto-merge.

    Safety guards that prevent fusing two genuinely different riders:
      * Either plate empty / None  -> NO match (OCR failed; cannot dedup).
      * Either normalised plate shorter than MIN_PLATE_LEN -> NO match, even if
        the two fragments are byte-for-byte identical.

    Returns:
        bool: True only when both plates are long enough AND within ``max_diff``
        edits of each other (exact match by default).
    """
    a = _normalise_plate(plate_a)
    b = _normalise_plate(plate_b)

    # Empty / missing plate on either side: OCR failed, never dedup on plate.
    if not a or not b:
        return False

    # Too-short plate on either side: an unreliable partial read must not merge
    # two different riders, even when the fragments are identical.
    if len(a) < MIN_PLATE_LEN or len(b) < MIN_PLATE_LEN:
        return False

    if a == b:
        return True

    # A length gap larger than max_diff can never be closed by <= max_diff edits;
    # short-circuit before paying for the full DP table.
    if abs(len(a) - len(b)) > max_diff:
        return False

    return _levenshtein(a, b) <= max_diff


def _canonical_violation_type(violation_type):
    """Lower/trim a violation type and fold known aliases to canonical names."""
    key = (violation_type or "").strip().lower()
    return _VIOLATION_ALIASES.get(key, key)


def _violation_types_compatible(type_a, type_b):
    """True if two violation types are the same offence (after alias folding).

    An empty/unknown type on either side is treated as compatible so a source
    that failed to classify the offence can still fuse with a confident one.
    """
    a = _canonical_violation_type(type_a)
    b = _canonical_violation_type(type_b)
    if not a or not b:
        return True
    return a == b


def _parse_timestamp(value):
    """Parse an ISO-8601 timestamp string into a datetime, or None on failure."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def _seconds_apart(ts_a, ts_b):
    """Absolute seconds between two ISO timestamps, or float('inf') if unknown."""
    a = _parse_timestamp(ts_a)
    b = _parse_timestamp(ts_b)
    if a is None or b is None:
        return float("inf")
    return abs((a - b).total_seconds())


# --------------------------------------------------------------------------- #
# Duplicate detection                                                          #
# --------------------------------------------------------------------------- #

def find_duplicate(
    new_violation,
    db_path=DEFAULT_DB,
    time_window_sec=DEFAULT_TIME_WINDOW_SEC,
    spatial_radius_m=DEFAULT_SPATIAL_RADIUS_M,
):
    """Find an existing violation that the new one duplicates.

    A candidate matches when plate (fuzzy), timestamp window, spatial radius and
    violation type ALL agree. To keep the SQL cheap we pre-filter on the fuzzy
    plate at the DB level (normalised plate prefix is unreliable, so we fetch
    rows sharing the first 2 alphanumerics, then refine in Python). Candidates
    already merged into the new record are skipped.

    Args:
        new_violation: dict with at least plate_number, timestamp, latitude,
            longitude, violation_type.
        db_path: SQLite database path.
        time_window_sec: Allowed +/- timestamp gap in seconds.
        spatial_radius_m: Allowed great-circle distance in metres.

    Returns:
        The matching violation id as a STRING, or None if no duplicate exists.
        When several candidates match, the closest in time wins.
    """
    new_plate = _normalise_plate(new_violation.get("plate_number"))
    new_ts = new_violation.get("timestamp")
    new_lat = new_violation.get("latitude")
    new_lon = new_violation.get("longitude")
    new_type = new_violation.get("violation_type")

    if not new_plate:
        # Without a plate we cannot reliably fuse sources; skip dedup.
        print("[dedup] New violation has no plate; skipping duplicate search.")
        return None

    # Cheap DB-side prefilter: same first two plate characters keeps the Python
    # comparison set small while still catching single-character OCR slips
    # anywhere after the prefix. We deliberately keep this loose and rely on the
    # full fuzzy + spatio-temporal check below for correctness.
    prefix = new_plate[:2]
    try:
        rows = execute_raw(
            "SELECT id, plate_number, timestamp, latitude, longitude, "
            "violation_type, source_type, merged_with "
            "FROM violations "
            "WHERE UPPER(REPLACE(REPLACE(plate_number, ' ', ''), '-', '')) LIKE ? "
            "ORDER BY timestamp DESC",
            (f"{prefix}%",),
            db_path=db_path,
        )
    except Exception as exc:  # noqa: BLE001 - surface, never crash silently
        print(f"[dedup] DB prefilter query failed ({exc}); scanning all rows.")
        try:
            rows = execute_raw(
                "SELECT id, plate_number, timestamp, latitude, longitude, "
                "violation_type, source_type, merged_with FROM violations",
                db_path=db_path,
            )
        except Exception as exc2:  # noqa: BLE001
            print(f"[dedup] Fallback scan also failed ({exc2}); no dedup.")
            return None

    best_id = None
    best_gap = float("inf")

    for row in rows:
        # Plate (fuzzy).
        if not _plates_match(new_plate, row.get("plate_number")):
            continue
        # Timestamp window.
        gap = _seconds_apart(new_ts, row.get("timestamp"))
        if gap > time_window_sec:
            continue
        # Spatial radius.
        dist = haversine(new_lat, new_lon, row.get("latitude"), row.get("longitude"))
        if dist > spatial_radius_m:
            continue
        # Violation type compatibility.
        if not _violation_types_compatible(new_type, row.get("violation_type")):
            continue

        # All criteria met — keep the temporally closest candidate.
        if gap < best_gap:
            best_gap = gap
            best_id = row.get("id")

    if best_id is None:
        print("[dedup] No duplicate found for plate "
              f"'{new_violation.get('plate_number')}'.")
        return None

    print(
        f"[dedup] Duplicate match: existing id={best_id} "
        f"(time gap {best_gap:.0f}s) for plate "
        f"'{new_violation.get('plate_number')}'."
    )
    return str(best_id)


# --------------------------------------------------------------------------- #
# Merge                                                                        #
# --------------------------------------------------------------------------- #

def _as_float(value, default=0.0):
    """Best-effort float conversion (used when maxing confidence scores)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _merge_sources(existing_merged_with, existing_source, new_source):
    """Build the updated merged_with list (comma-separated source types).

    Starts from the existing record's own source_type plus whatever was already
    merged in, then adds the new source. Order is preserved and duplicates are
    dropped so a record fused twice from the same channel stays clean.
    """
    seen = []

    def _add(token):
        token = (token or "").strip()
        if token and token not in seen:
            seen.append(token)

    _add(existing_source)
    if existing_merged_with:
        for part in str(existing_merged_with).split(","):
            _add(part)
    _add(new_source)
    return ",".join(seen)


def merge_violations(existing_id, new_violation, db_path=DEFAULT_DB):
    """Fuse a new violation into an existing one and record the new evidence.

    Effects:
        * The existing row's confidence scores are raised to the max of the two.
        * The new source_type is appended to merged_with.
        * A new evidence row is inserted, linked to the existing violation_id.
        * status becomes "confirmed" once the violation is seen from >1 source.

    Args:
        existing_id: The id of the surviving violation (str or int).
        new_violation: The incoming duplicate violation dict.
        db_path: SQLite database path.

    Returns:
        dict summarising the merge: {existing_id, merged_with, status,
        evidence_id, updated_confidence}. Returns {} if the existing row is gone.
    """
    existing_id_int = int(existing_id)

    rows = execute_raw(
        "SELECT * FROM violations WHERE id = ?",
        (existing_id_int,),
        db_path=db_path,
    )
    if not rows:
        print(f"[dedup] merge_violations: no existing violation id={existing_id}.")
        return {}
    existing = rows[0]

    # 1. Confidence scores -> element-wise max of existing vs incoming.
    new_det = _as_float(new_violation.get("detection_confidence"))
    new_plate_c = _as_float(new_violation.get("plate_confidence"))
    new_overall = _as_float(new_violation.get("overall_confidence"))

    merged_det = max(_as_float(existing.get("detection_confidence")), new_det)
    merged_plate = max(_as_float(existing.get("plate_confidence")), new_plate_c)
    merged_overall = max(_as_float(existing.get("overall_confidence")), new_overall)

    # 2. merged_with -> existing source(s) + new source.
    merged_with = _merge_sources(
        existing.get("merged_with"),
        existing.get("source_type"),
        new_violation.get("source_type"),
    )

    # 3. status -> "confirmed" once >1 distinct source has reported it.
    distinct_sources = {s for s in merged_with.split(",") if s}
    new_status = "confirmed" if len(distinct_sources) > 1 else existing.get("status")

    updates = {
        "detection_confidence": round(merged_det, 4),
        "plate_confidence": round(merged_plate, 4),
        "overall_confidence": round(merged_overall, 4),
        "merged_with": merged_with,
        "status": new_status,
    }
    update_violation(existing_id_int, updates, db_path=db_path)

    # 4. Insert a new evidence row linked to the surviving violation.
    evidence_id = insert_evidence(
        {
            "violation_id": existing_id_int,
            "source_type": new_violation.get("source_type"),
            "image_path": new_violation.get("evidence_image_path"),
            "camera_id": new_violation.get("camera_id"),
            "timestamp": new_violation.get("timestamp"),
            "raw_image_path": new_violation.get("raw_image_path"),
        },
        db_path=db_path,
    )

    print(
        f"[dedup] Merged new {new_violation.get('source_type')} report into "
        f"violation id={existing_id_int}: merged_with='{merged_with}', "
        f"status='{new_status}', new evidence id={evidence_id}."
    )

    return {
        "existing_id": str(existing_id_int),
        "merged_with": merged_with,
        "status": new_status,
        "evidence_id": evidence_id,
        "updated_confidence": {
            "detection_confidence": updates["detection_confidence"],
            "plate_confidence": updates["plate_confidence"],
            "overall_confidence": updates["overall_confidence"],
        },
    }


# --------------------------------------------------------------------------- #
# Self-test                                                                    #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import json
    from datetime import timedelta

    from src.analytics.db_manager import insert_violation

    test_db = PROJECT_ROOT / "data" / "test_dedup.db"

    # Fresh DB so repeated runs are deterministic.
    if test_db.exists():
        test_db.unlink()
        print(f"[dedup] Removed existing {test_db}")

    print("=" * 70)
    print("Gridlock dedup_engine self-test")
    print("=" * 70)

    init_db(test_db)

    # --- Quick haversine sanity check (MG Road -> ~50m north) -------------- #
    d = haversine(12.9759, 77.6050, 12.97635, 77.6050)
    print(f"[dedup] haversine ~50m check -> {d:.1f} m")
    assert 30 < d < 70, f"expected ~50m, got {d:.1f}m"

    now = datetime.now()

    # 1. Original CCTV violation.
    original = {
        "plate_number": "KA 01 AB 1234",
        "plate_confidence": 0.82,
        "violation_type": "helmet",
        "detection_confidence": 0.88,
        "overall_confidence": 0.85,
        "routing_tier": "human_review",
        "source_type": "cctv",
        "camera_id": "CAM_07",
        "latitude": 12.9759,
        "longitude": 77.6050,
        "intersection_name": "MG Road Junction",
        "timestamp": now.isoformat(timespec="seconds"),
        "weather_condition": "Clear",
        "preprocessing_applied": "none",
        "evidence_image_path": "data/evidence/cctv_0001.jpg",
        "merged_with": None,
        "status": "pending",
    }
    original_id = insert_violation(original, db_path=test_db)
    print(f"[dedup] Inserted original CCTV violation id={original_id}")

    # Seed an evidence row for the original so we can prove the count grows to 2.
    insert_evidence(
        {
            "violation_id": original_id,
            "source_type": "cctv",
            "image_path": "data/evidence/cctv_0001.jpg",
            "camera_id": "CAM_07",
            "timestamp": now.isoformat(timespec="seconds"),
            "raw_image_path": "data/raw/cctv_0001_raw.jpg",
        },
        db_path=test_db,
    )

    # 2. Citizen-app report: SAME plate, +30s, ~50m away, same offence.
    citizen = {
        "plate_number": "KA01AB1234",  # different spacing on purpose
        "plate_confidence": 0.91,       # higher -> should win the max()
        "violation_type": "helmet",
        "detection_confidence": 0.79,
        "overall_confidence": 0.86,
        "routing_tier": "human_review",
        "source_type": "citizen_app",
        "camera_id": "CITIZEN_UPLOAD",
        "latitude": 12.97635,           # ~50m north of original
        "longitude": 77.6050,
        "intersection_name": "MG Road Junction",
        "timestamp": (now + timedelta(seconds=30)).isoformat(timespec="seconds"),
        "weather_condition": "Clear",
        "preprocessing_applied": "none",
        "evidence_image_path": "data/evidence/citizen_0001.jpg",
        "raw_image_path": "data/raw/citizen_0001_raw.jpg",
        "merged_with": None,
        "status": "pending",
    }

    # 3. find_duplicate must return the original id (as a string).
    dup_id = find_duplicate(citizen, db_path=test_db)
    print(f"[dedup] find_duplicate -> {dup_id!r}")
    assert dup_id == str(original_id), (
        f"expected duplicate id '{original_id}', got {dup_id!r}"
    )

    # 4. merge.
    result = merge_violations(dup_id, citizen, db_path=test_db)
    print("[dedup] merge result:")
    print(json.dumps(result, indent=2))

    # --- Verify the merged record -------------------------------------------- #
    merged_row = execute_raw(
        "SELECT * FROM violations WHERE id = ?", (original_id,), db_path=test_db
    )[0]
    print("-" * 70)
    print("Merged violation row:")
    print(json.dumps(merged_row, indent=2, default=str))

    evidence_rows = execute_raw(
        "SELECT * FROM evidence WHERE violation_id = ?",
        (original_id,),
        db_path=test_db,
    )
    print("-" * 70)
    print(f"Evidence rows linked to violation {original_id}: {len(evidence_rows)}")
    for ev in evidence_rows:
        print(f"  - id={ev['id']} source={ev['source_type']} img={ev['image_path']}")
    print("-" * 70)

    # --- Negative control: a clearly different violation must NOT match ------ #
    different = dict(citizen)
    different["plate_number"] = "KA 05 XY 9999"
    different["latitude"] = 12.8452       # Electronic City, far away
    different["longitude"] = 77.6602
    none_id = find_duplicate(different, db_path=test_db)
    print(f"[dedup] negative-control find_duplicate -> {none_id!r}")

    # --- Assertions ---------------------------------------------------------- #
    assert merged_row["merged_with"] and "citizen_app" in merged_row["merged_with"], \
        "merged_with should contain citizen_app"
    assert "cctv" in merged_row["merged_with"], "merged_with should contain cctv"
    assert merged_row["status"] == "confirmed", \
        f"status should be 'confirmed', got {merged_row['status']!r}"
    assert merged_row["plate_confidence"] == 0.91, \
        f"plate_confidence should have maxed to 0.91, got {merged_row['plate_confidence']}"
    assert len(evidence_rows) == 2, \
        f"expected 2 evidence rows, got {len(evidence_rows)}"
    assert none_id is None, "different plate/location must NOT be a duplicate"

    # ----------------------------------------------------------------------- #
    # Labeled edge-case matrix: end-to-end find_duplicate() against a seeded   #
    # anchor. Each case asserts merge / no-merge matches the expected label.   #
    # This exercises the plate gate (Levenshtein <=1 edit, min-length, empty)  #
    # alongside the spatio-temporal gates.                                     #
    # ----------------------------------------------------------------------- #
    print("=" * 70)
    print("Edge-case dedup matrix (find_duplicate, anchor='KA01AB1234')")
    print("=" * 70)

    matrix_db = PROJECT_ROOT / "data" / "test_dedup_matrix.db"
    if matrix_db.exists():
        matrix_db.unlink()
    init_db(matrix_db)

    base_lat, base_lon = 12.9759, 77.6050   # MG Road
    near_lat = 12.97635                       # ~50m north (within 200m)
    far_lat, far_lon = 12.8452, 77.6602       # Electronic City (>>200m)
    t0 = datetime(2026, 6, 20, 10, 0, 0)

    anchor = {
        "plate_number": "KA01AB1234", "plate_confidence": 0.85,
        "violation_type": "helmet", "detection_confidence": 0.88,
        "overall_confidence": 0.85, "routing_tier": "human_review",
        "source_type": "cctv", "camera_id": "CAM_07",
        "latitude": base_lat, "longitude": base_lon,
        "intersection_name": "MG Road",
        "timestamp": t0.isoformat(timespec="seconds"),
        "weather_condition": "Clear", "preprocessing_applied": "none",
        "evidence_image_path": "x.jpg", "merged_with": None, "status": "pending",
    }
    anchor_id = insert_violation(anchor, db_path=matrix_db)

    def _incoming(plate, dt_sec=30, lat=near_lat, lon=base_lon, vtype="helmet"):
        return {
            "plate_number": plate, "plate_confidence": 0.9,
            "violation_type": vtype, "detection_confidence": 0.8,
            "overall_confidence": 0.85, "source_type": "citizen_app",
            "camera_id": "C", "latitude": lat, "longitude": lon,
            "timestamp": (t0 + timedelta(seconds=dt_sec)).isoformat(
                timespec="seconds"),
        }

    # (label, incoming_violation, expected_merge)
    # Enforcement-safe policy (post-adversarial-review): merge ONLY on an exact
    # normalised plate match. Plates 1 edit apart are treated as DISTINCT vehicles
    # and must NOT merge, because a false merge drops a real violation.
    edge_cases = [
        ("exact match",                       _incoming("KA01AB1234"),          True),
        ("spacing/case diff (same plate)",    _incoming("ka 01 ab 1234"),       True),
        ("1-char sub = DISTINCT bike",        _incoming("KA01AB1235"),          False),
        ("1-char series = DISTINCT bike",     _incoming("KA01AC1234"),          False),
        ("1-char deletion (distinct/partial)", _incoming("KA01AB123"),          False),
        ("1-char insertion = DISTINCT",       _incoming("KA001AB1234"),         False),
        ("2+ char diff",                      _incoming("KA01XY9999"),          False),
        ("different plate",                   _incoming("MH12CD5678"),          False),
        ("empty plate (OCR fail)",            _incoming(""),                    False),
        ("None plate (OCR fail)",             _incoming(None),                  False),
        ("too-short plate",                   _incoming("KA1", lat=base_lat),   False),
        ("same plate >60s apart",             _incoming("KA01AB1234", dt_sec=120), False),
        ("same plate >200m apart",            _incoming("KA01AB1234",
                                                        lat=far_lat, lon=far_lon), False),
    ]

    correct = 0
    print(f"{'CASE':28s} {'EXPECT':8s} {'GOT':8s} RESULT")
    print("-" * 70)
    for label, incoming, expect_merge in edge_cases:
        dup = find_duplicate(incoming, db_path=matrix_db)
        got_merge = dup is not None
        passed = got_merge == expect_merge
        correct += passed
        print(f"{label:28s} "
              f"{('MERGE' if expect_merge else 'NO'):8s} "
              f"{('MERGE' if got_merge else 'NO'):8s} "
              f"{'PASS' if passed else 'FAIL'}")
    print("-" * 70)
    print(f"Edge-case matrix correctness: {correct}/{len(edge_cases)}")

    # The matrix must be fully correct after the hardening.
    for label, incoming, expect_merge in edge_cases:
        got = find_duplicate(incoming, db_path=matrix_db) is not None
        assert got == expect_merge, (
            f"edge case '{label}': expected "
            f"{'MERGE' if expect_merge else 'NO-MERGE'}, got "
            f"{'MERGE' if got else 'NO-MERGE'}"
        )

    print("[dedup] All self-test assertions passed.")
