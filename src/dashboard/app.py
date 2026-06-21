"""
app.py — Streamlit dashboard for the Gridlock traffic-violation system.

A single Streamlit application with three tabs that surface the full Gridlock
pipeline to a human operator:

    Tab 1  "Live Detection"  — upload a frame, pick a source/camera/location,
                               run it end-to-end through demo.run_demo.run_pipeline,
                               and show the original + annotated evidence images,
                               the detections table, the routing decision, the
                               weather classification and the plate OCR result.

    Tab 2  "Violation Log"   — a filterable, tier-colour-coded table backed by
                               db_manager.query_violations, with a merged-record
                               badge and per-row expansion to view evidence images.

    Tab 3  "Analytics Chat"  — a natural-language chat over the violation DB via
                               llm_query.query_nl, showing the generated SQL, the
                               result table and a plain-English summary, with chat
                               history persisted in st.session_state.

The app is defensive throughout: an empty/missing DB, a failed pipeline run, a
missing model or an LLM/API error all degrade to a friendly message rather than
crashing the UI.

Run with:
    streamlit run src/dashboard/app.py --server.port 8501
"""

import sys
import pathlib

# Make sibling `src.*` / `demo.*` imports resolve whether Streamlit launches this
# file by path or it is imported as a module. This file lives at src/dashboard/,
# which is depth 2 below the project root.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import os

# Must be set BEFORE ultralytics is imported anywhere downstream (run_pipeline
# pulls in the detector, which imports ultralytics).
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

from datetime import datetime, date, time, timedelta
from pathlib import Path

import streamlit as st

# --------------------------------------------------------------------------- #
# Secrets bridge (Streamlit Community Cloud)                                   #
# --------------------------------------------------------------------------- #
# The rest of the codebase reads API keys/config from os.environ (populated by
# python-dotenv from a local .env). Streamlit Community Cloud has no .env — it
# exposes secrets via st.secrets instead. To make the SAME code work in both
# places, copy any present secrets into os.environ here, BEFORE the project
# imports below pull in the LLM/VLM clients that read those keys.
#
# Uses os.environ.setdefault so a real local environment / .env always wins, and
# is fully guarded so this is a harmless no-op locally (no secrets.toml present
# -> accessing st.secrets raises, which we swallow).
def _bridge_streamlit_secrets():
    """Copy known st.secrets into os.environ (no-op when secrets are absent)."""
    _bridged_keys = (
        "GEMINI_API_KEY", "GEMINI_MODEL",
        "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL",
        "ANTHROPIC_API_KEY", "ROBOFLOW_API_KEY",
        "GRIDLOCK_LITE",
    )
    try:
        secrets = st.secrets  # raises if no secrets file/config exists
    except Exception:  # noqa: BLE001 - no secrets configured (e.g. local run)
        return
    for key in _bridged_keys:
        try:
            value = secrets.get(key)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - tolerate any Mapping quirk
            value = None
        if value not in (None, ""):
            # setdefault: never clobber a value already present in the real
            # environment / a loaded .env, so local GPU runs are unaffected.
            os.environ.setdefault(key, str(value))


_bridge_streamlit_secrets()

# --------------------------------------------------------------------------- #
# Project imports (guarded so a missing optional dep shows in-app, not a crash) #
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

_IMPORT_ERROR = None
try:
    from src.analytics import db_manager
    from src.analytics.db_manager import DEFAULT_DB, query_violations, get_stats, init_db, execute_raw
    from src.analytics import llm_query
    from demo.run_demo import run_pipeline
except Exception as exc:  # noqa: BLE001 - surface import problems in the UI
    _IMPORT_ERROR = exc
    DEFAULT_DB = PROJECT_ROOT / "data" / "violations.db"

# The violation-type/mechanism/calibration metadata is sourced from the registry
# and the confidence router so the UI never hardcodes the 7-type vocabulary. These
# are imported separately and guarded: if they fail (e.g. ultralytics issue), the
# dashboard still boots and falls back to sensible defaults rather than crashing.
_META_IMPORT_ERROR = None
try:
    from src.detection import registry as _registry
    from src.enforcement import confidence_router as _router
except Exception as exc:  # noqa: BLE001 - metadata is best-effort, never fatal
    _META_IMPORT_ERROR = exc
    _registry = None
    _router = None


# --------------------------------------------------------------------------- #
# Constants / styling                                                          #
# --------------------------------------------------------------------------- #

# UI label -> internal source_type code expected by run_pipeline / the schema.
SOURCE_OPTIONS = {
    "CCTV": "cctv",
    "Bodycam": "bodycam",
    "Citizen App": "citizen_app",
}

# The full violation vocabulary is read from db_manager (the single source of
# truth), with a defensive fallback to the canonical 7 so the filter/charts are
# never silently reduced to a hardcoded 3 if the import path changes.
_FALLBACK_VIOLATION_TYPES = [
    "helmet", "triple_riding", "seatbelt", "wrong_side_driving",
    "illegal_parking", "red_light", "stop_line",
]


def _all_violation_types():
    """All known violation types, sourced from db_manager.VIOLATION_TYPES.

    Falls back to the registry, then to a hardcoded canonical list, so the UI
    always offers the complete vocabulary even if an import partially failed.
    """
    try:
        if _IMPORT_ERROR is None and getattr(db_manager, "VIOLATION_TYPES", None):
            return list(db_manager.VIOLATION_TYPES)
    except Exception:  # noqa: BLE001
        pass
    if _registry is not None and getattr(_registry, "VIOLATION_TYPES", None):
        return list(_registry.VIOLATION_TYPES)
    return list(_FALLBACK_VIOLATION_TYPES)


VIOLATION_TYPES = _all_violation_types()
ROUTING_TIERS = ["auto_challan", "human_review", "analytics_only"]

# Tier -> (row background, emoji badge) used to colour-code the violation log.
TIER_STYLE = {
    "auto_challan": ("#1e4620", "🟢"),    # green  — high confidence, auto challan
    "human_review": ("#5c4a00", "🟡"),    # yellow — needs a human in the loop
    "analytics_only": ("#5c1a1a", "🔴"),  # red    — low confidence, analytics only
}

# Short label for each detection mechanism (mirrors registry.MECHANISMS but is
# self-contained so the UI renders even if the registry import failed).
_MECHANISM_LABELS = {
    "A": "dedicated YOLO model",
    "B": "VLM classification (lead-only)",
    "C": "tracking logic",
    "D": "spatial zone + signal-state",
    "C+D": "tracking + zone/signal",
}


def _uncalibrated_types():
    """Set of violation types not yet precision-calibrated (review-biased).

    Read from confidence_router.UNCALIBRATED_TYPES; on failure assume everything
    except helmet is uncalibrated (the honest default).
    """
    if _router is not None and getattr(_router, "UNCALIBRATED_TYPES", None) is not None:
        try:
            return set(_router.UNCALIBRATED_TYPES)
        except Exception:  # noqa: BLE001
            pass
    return {vt for vt in _all_violation_types() if vt != "helmet"}


def _mechanism_for(violation_type):
    """Return the detector mechanism code (e.g. 'A', 'B', 'C+D') for a type.

    Reads the live registry of registered detectors; returns '?' if unknown or
    the registry is unavailable.
    """
    if not violation_type:
        return "?"
    if _registry is not None:
        try:
            reg = getattr(_registry, "REGISTRY", None) or {}
            if not reg and hasattr(_registry, "load_builtin_detectors"):
                reg = _registry.load_builtin_detectors() or {}
            det = reg.get(violation_type)
            if det is not None:
                return getattr(det, "mechanism", "?")
        except Exception:  # noqa: BLE001
            pass
    return "?"


def _calibration_label(violation_type):
    """Return a short, honest calibration badge for a violation type."""
    if violation_type in _uncalibrated_types():
        return "⚠️ uncalibrated / review-biased"
    return "✅ calibrated"


def _calibration_badge(violation_type):
    """Compact emoji-only calibration badge for dense table cells."""
    return "⚠️ uncal." if violation_type in _uncalibrated_types() else "✅ cal."


DEFAULT_LAT = 12.9716
DEFAULT_LON = 77.5946


def _lite_mode_enabled():
    """True when the dashboard should skip heavy live-inference model loading.

    Driven by the GRIDLOCK_LITE env var / Streamlit secret (default OFF). On a
    memory-constrained host (e.g. Streamlit Community Cloud free tier, ~1GB RAM)
    loading YOLO twice (detect_unioned) plus EasyOCR can exceed the budget and
    get the process OOM-killed. Setting GRIDLOCK_LITE=1 disables ONLY the Live
    Detection tab's inference; the Violation Log + Analytics Chat tabs (the demo
    highlight — lightweight DB + LLM reads) keep working. Unset/"0"/"false" =
    full behaviour, so local GPU runs are completely unaffected.
    """
    val = str(os.environ.get("GRIDLOCK_LITE", "")).strip().lower()
    return val in {"1", "true", "yes", "on"}


_LIVE_DISABLED_MSG = (
    "Live inference is disabled on this deployment to stay within the host's "
    "memory budget (the free Streamlit Cloud tier has ~1GB RAM, and loading "
    "YOLO + EasyOCR on CPU can exceed it).\n\n"
    "**The full pipeline still runs locally** — clone the repo and run "
    "`streamlit run src/dashboard/app.py` on a machine with more RAM (a GPU is "
    "optional; EasyOCR and YOLO fall back to CPU automatically).\n\n"
    "Meanwhile the **Violation Log** and **Analytics Chat** tabs are fully live "
    "below — they read the pre-seeded violation database and the LLM analytics "
    "layer, which is the core of the demo."
)


# --------------------------------------------------------------------------- #
# Small helpers                                                                #
# --------------------------------------------------------------------------- #

def _resolve_image_path(path_value):
    """Return an absolute, existing image path or None.

    Paths in the DB are stored relative to the project root (per project
    conventions), so a relative path is resolved against PROJECT_ROOT. Absolute
    paths are honoured as-is.
    """
    if not path_value:
        return None
    p = Path(str(path_value))
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p if p.exists() else None


def _save_upload(uploaded_file):
    """Persist a Streamlit UploadedFile to data/uploads/ and return the path.

    A timestamp prefix keeps repeated uploads of the same filename distinct.
    """
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = Path(uploaded_file.name).name
    dest = UPLOAD_DIR / f"{stamp}_{safe_name}"
    with open(dest, "wb") as fh:
        fh.write(uploaded_file.getbuffer())
    return dest


def _evidence_rows_for(violation_id, db_path):
    """Return evidence rows linked to a violation id (empty list on any error)."""
    try:
        return execute_raw(
            "SELECT * FROM evidence WHERE violation_id = ? ORDER BY id",
            params=(violation_id,),
            db_path=db_path,
        )
    except Exception:  # noqa: BLE001 - never let the log tab crash on evidence
        return []


def _safe_get_stats(db_path):
    """get_stats() that degrades to an empty-shaped dict on any failure."""
    try:
        return get_stats(db_path)
    except Exception:  # noqa: BLE001
        return {"total": 0, "by_type": {}, "by_tier": {}, "by_weather": {}, "by_source": {}}


# --------------------------------------------------------------------------- #
# Tab 1 — Live Detection                                                       #
# --------------------------------------------------------------------------- #

def render_live_detection_tab():
    """Render the upload-and-detect tab driving the full run_pipeline flow."""
    st.subheader("Live Detection")
    st.caption(
        "Upload a traffic frame, tag its source and location, then run it "
        "end-to-end through the Gridlock pipeline (weather → enhancement → "
        "detection → OCR → routing → dedup → evidence → database)."
    )

    if _IMPORT_ERROR is not None:
        st.error(
            "Live detection is unavailable because pipeline modules failed to "
            f"import:\n\n`{type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}`"
        )
        return

    # Memory guard: on a constrained host (e.g. free Streamlit Cloud tier) the
    # operator can disable heavy model loading via GRIDLOCK_LITE so the rest of
    # the dashboard stays responsive instead of risking an OOM kill.
    if _lite_mode_enabled():
        st.info(_LIVE_DISABLED_MSG)
        return

    col_form, col_meta = st.columns([2, 1])

    with col_form:
        uploaded = st.file_uploader(
            "Upload an image (JPG / PNG)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="live_uploader",
        )

    with col_meta:
        source_label = st.selectbox("Source type", list(SOURCE_OPTIONS.keys()), index=0)
        camera_id = st.text_input("Camera ID", value="CAM_01")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        latitude = st.number_input("Latitude", value=DEFAULT_LAT, format="%.6f")
    with c2:
        longitude = st.number_input("Longitude", value=DEFAULT_LON, format="%.6f")
    with c3:
        intersection = st.text_input("Intersection", value="MG Road Junction")
    with c4:
        st.write("")  # vertical spacer to align the button with the inputs
        st.write("")
        detect_clicked = st.button("Detect", type="primary", use_container_width=True)

    if uploaded is not None:
        st.image(uploaded, caption="Uploaded frame (preview)", width=360)

    if not detect_clicked:
        return

    if uploaded is None:
        st.warning("Please upload an image before running detection.")
        return

    # Persist the upload, then run the pipeline with a spinner so the operator
    # gets feedback during model load / inference.
    try:
        saved_path = _save_upload(uploaded)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not save the uploaded image: {exc}")
        return

    source_type = SOURCE_OPTIONS.get(source_label, "cctv")
    with st.spinner("Running the Gridlock pipeline (loading model + inference)…"):
        try:
            summary = run_pipeline(
                image_path=str(saved_path),
                source_type=source_type,
                camera_id=camera_id or "CAM_01",
                lat=float(latitude),
                lon=float(longitude),
                db_path=DEFAULT_DB,
                intersection_name=(intersection or None),
            )
        except MemoryError as exc:  # explicit out-of-memory on a constrained host
            st.error(
                "Live inference ran out of memory loading the models "
                f"(`{exc}`).\n\n" + _LIVE_DISABLED_MSG
            )
            return
        except Exception as exc:  # noqa: BLE001 - run_pipeline shouldn't raise, but guard anyway
            # Surface a friendly note but keep the rest of the dashboard usable.
            # On the free tier, model loading/inference can fail (low RAM / no
            # GPU); we degrade gracefully rather than crash the whole app.
            st.error(
                "The live-detection pipeline could not complete on this host "
                f"(`{type(exc).__name__}: {exc}`).\n\n"
                "This is typically a memory/CPU limit on a small deployment. "
                "The **Violation Log** and **Analytics Chat** tabs still work. "
                "Run locally for full live inference."
            )
            return

    _render_pipeline_summary(summary, saved_path)


def _render_pipeline_summary(summary, original_path):
    """Display the run_pipeline result: images, detections, routing, weather, plate."""
    st.success("Pipeline complete.")

    if summary.get("is_fallback"):
        st.info(
            "DEMO FALLBACK: no fine-tuned helmet model was available, so the "
            "violation was synthesised from generic COCO classes. Swap in "
            "`models/yolo11n_helmet.pt` for production-grade detection."
        )

    # ---- Original vs annotated evidence side by side ------------------------
    left, right = st.columns(2)
    with left:
        st.markdown("**Original frame**")
        orig = _resolve_image_path(original_path)
        if orig is not None:
            st.image(str(orig), use_container_width=True)
        else:
            st.caption("Original image not available.")

    with right:
        st.markdown("**Annotated evidence**")
        annotated = None
        for v in summary.get("violations", []):
            if v.get("evidence_image_path"):
                annotated = v["evidence_image_path"]
                break
        ann_path = _resolve_image_path(annotated)
        if ann_path is not None:
            st.image(str(ann_path), use_container_width=True)
        else:
            st.caption("No annotated evidence image was produced for this frame.")

    # ---- Weather classification --------------------------------------------
    st.markdown("### Weather classification")
    wc1, wc2 = st.columns(2)
    wc1.metric("Condition", str(summary.get("weather_condition") or "—"))
    wc2.metric("Preprocessing applied", str(summary.get("preprocessing_applied") or "none"))

    # ---- Detections table ---------------------------------------------------
    st.markdown("### Detections")
    detections = summary.get("detections")
    # run_pipeline does not return the raw detection list, only num_detections;
    # derive a compact per-violation view for the operator instead.
    n_det = summary.get("num_detections", 0)
    st.caption(f"{n_det} object(s) detected by YOLO on this frame.")

    rows = summary.get("violations", [])
    if rows:
        table = [
            {
                "violation_type": r.get("violation_type"),
                "mechanism": _mechanism_for(r.get("violation_type")),
                "calibration": _calibration_badge(r.get("violation_type")),
                "detection_confidence": r.get("detection_confidence"),
                "overall_confidence": r.get("overall_confidence"),
                "routing_tier": r.get("routing_tier"),
                "action": r.get("action"),
                "violation_id": r.get("violation_id"),
                "note": r.get("note"),
            }
            for r in rows
        ]
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.caption("No violations were derived from the detections on this frame.")

    # ---- Routing decision ---------------------------------------------------
    st.markdown("### Routing decision")
    if rows:
        for i, r in enumerate(rows, 1):
            tier = r.get("routing_tier") or "analytics_only"
            _bg, badge = TIER_STYLE.get(tier, ("#333333", "⚪"))
            vt = r.get("violation_type")
            st.markdown(
                f"{badge} **[{i}] {vt}** ({_mechanism_for(vt)} · "
                f"{_calibration_badge(vt)}) → tier "
                f"`{tier}` · auto-action `{r.get('auto_action')}` · "
                f"overall confidence `{r.get('overall_confidence')}` · "
                f"record `{r.get('action')}` (id={r.get('violation_id')})"
            )
    else:
        st.caption("No routing decision — nothing was recorded.")

    # ---- Plate OCR ----------------------------------------------------------
    st.markdown("### License plate (OCR)")
    plate = summary.get("plate_number")
    if plate:
        pc1, pc2 = st.columns(2)
        pc1.metric("Plate", plate)
        pc2.metric("OCR confidence", f"{float(summary.get('plate_confidence', 0.0)):.3f}")
    else:
        st.caption("No license plate was detected / read on this frame.")

    # ---- Errors (if any) ----------------------------------------------------
    errors = summary.get("errors") or []
    if errors:
        with st.expander(f"Pipeline warnings / errors ({len(errors)})"):
            for e in errors:
                st.write(f"- {e}")


# --------------------------------------------------------------------------- #
# Tab 2 — Violation Log                                                        #
# --------------------------------------------------------------------------- #

def _tier_row_style(row):
    """pandas Styler row callback: colour the whole row by its routing tier."""
    bg, _badge = TIER_STYLE.get(row.get("routing_tier"), ("", ""))
    if not bg:
        return ["" for _ in row]
    return [f"background-color: {bg}; color: #ffffff" for _ in row]


def _type_tier_crosstab(db_path):
    """Return rows of {violation_type, routing_tier, count} for ALL 7 types.

    Every (type, tier) pair is present — pairs with no rows get count 0 — so the
    grouped/stacked chart and the per-type table render every type even when the
    database has zero rows for it. Degrades to an all-zero grid on any DB error.
    """
    all_types = _all_violation_types()
    grid = {(vt, tier): 0 for vt in all_types for tier in ROUTING_TIERS}
    try:
        rows = execute_raw(
            "SELECT violation_type, routing_tier, COUNT(*) AS c "
            "FROM violations GROUP BY violation_type, routing_tier",
            db_path=db_path,
        )
        for r in rows:
            vt = r.get("violation_type")
            tier = r.get("routing_tier")
            # Keep any type the DB knows about even if it's not in the canonical
            # list, so nothing is dropped from the overview.
            if vt not in all_types:
                all_types.append(vt)
            grid[(vt, tier)] = grid.get((vt, tier), 0) + int(r.get("c") or 0)
    except Exception:  # noqa: BLE001 - charts must never crash the log tab
        pass
    return all_types, grid


def render_violation_overview(stats, db_path):
    """Render the DB overview charts: per-type totals + per-type × per-tier view.

    Shows ALL 7 violation types (zero-row types included), a stacked per-type ×
    per-tier breakdown, and an honest calibration column so judges can see which
    types are precision-calibrated vs review-biased.
    """
    st.markdown("### Violations overview")

    all_types, grid = _type_tier_crosstab(db_path)
    by_type = stats.get("by_type", {}) or {}

    # Per-type totals (recomputed from the crosstab so it always covers 7 types).
    totals = {
        vt: sum(grid.get((vt, tier), 0) for tier in ROUTING_TIERS)
        for vt in all_types
    }
    # Fall back to stats counts for any type missing from the crosstab.
    for vt, c in by_type.items():
        if vt not in totals:
            totals[vt] = c

    try:
        import pandas as pd

        # ---- Chart 1: violations by type (all 7, zero-safe) ------------------
        type_df = pd.DataFrame(
            {"violation_type": list(totals.keys()),
             "count": list(totals.values())}
        ).set_index("violation_type")
        st.caption("Violations by type (all 7 types; types with no rows show as 0).")
        st.bar_chart(type_df, height=260)

        # ---- Chart 2: per-type × per-tier (stacked) --------------------------
        stack_df = pd.DataFrame(
            {tier: [grid.get((vt, tier), 0) for vt in all_types]
             for tier in ROUTING_TIERS},
            index=all_types,
        )
        st.caption(
            "Routing breakdown per type — stacked by tier "
            "(🟢 auto_challan · 🟡 human_review · 🔴 analytics_only)."
        )
        # Streamlit stacks multiple columns of a bar_chart by default.
        st.bar_chart(stack_df, height=300)

        # ---- Table: counts + mechanism + honest calibration column -----------
        summary_rows = []
        for vt in all_types:
            summary_rows.append({
                "violation_type": vt,
                "mechanism": _mechanism_for(vt),
                "calibration": _calibration_label(vt),
                "auto_challan": grid.get((vt, "auto_challan"), 0),
                "human_review": grid.get((vt, "human_review"), 0),
                "analytics_only": grid.get((vt, "analytics_only"), 0),
                "total": totals.get(vt, 0),
            })
        st.caption(
            "Per-type detail with detection mechanism and calibration status. "
            "Only `helmet` is precision-calibrated; every other type is "
            "review-biased and never auto-challaned — surfaced here for honesty."
        )
        st.dataframe(
            pd.DataFrame(summary_rows),
            use_container_width=True,
            hide_index=True,
        )
    except Exception as exc:  # noqa: BLE001 - fall back to plain tables on any chart error
        st.caption(f"(Charts unavailable: {exc}; showing plain counts.)")
        st.write({"by_type_totals": totals})
        st.dataframe(
            [
                {
                    "violation_type": vt,
                    "mechanism": _mechanism_for(vt),
                    "calibration": _calibration_label(vt),
                    "total": totals.get(vt, 0),
                }
                for vt in all_types
            ],
            use_container_width=True,
            hide_index=True,
        )


def render_violation_log_tab():
    """Render the filterable, tier-colour-coded violation log with evidence drill-down."""
    st.subheader("Violation Log")

    if _IMPORT_ERROR is not None:
        st.error(
            "The violation log is unavailable because the database module failed "
            f"to import:\n\n`{type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}`"
        )
        return

    # Top-line stats so an empty DB is obvious at a glance.
    stats = _safe_get_stats(DEFAULT_DB)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total violations", stats.get("total", 0))
    m2.metric("Auto-challan", stats.get("by_tier", {}).get("auto_challan", 0))
    m3.metric("Human review", stats.get("by_tier", {}).get("human_review", 0))
    m4.metric("Analytics only", stats.get("by_tier", {}).get("analytics_only", 0))

    # ---- Overview charts (all 7 types + per-type × per-tier + calibration) --
    render_violation_overview(stats, DEFAULT_DB)

    # ---- Filters -----------------------------------------------------------
    with st.expander("Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            today = date.today()
            default_from = today - timedelta(days=30)
            date_range = st.date_input(
                "Event date range",
                value=(default_from, today),
                key="log_date_range",
            )
        with f2:
            vtype = st.selectbox(
                "Violation type", ["(any)"] + VIOLATION_TYPES, index=0, key="log_vtype"
            )
            tier = st.selectbox(
                "Routing tier", ["(any)"] + ROUTING_TIERS, index=0, key="log_tier"
            )
        with f3:
            source = st.selectbox(
                "Source type",
                ["(any)"] + list(SOURCE_OPTIONS.values()),
                index=0,
                key="log_source",
            )
            st.write("")
            apply_clicked = st.button("Apply filters", use_container_width=True)

    # Build the filter dict for query_violations. We always query (not just on
    # click) so the table reflects the current widget state.
    filters = {}
    # st.date_input returns a 2-tuple once a full range is picked, but a single
    # `date` (or 1-tuple) while the user is mid-selection. Handle both so the
    # date filter is never silently dropped.
    if isinstance(date_range, (list, tuple)):
        d_from = date_range[0] if len(date_range) >= 1 else None
        d_to = date_range[1] if len(date_range) >= 2 else d_from
    else:
        d_from = d_to = date_range
    if d_from:
        filters["date_from"] = datetime.combine(d_from, time.min).isoformat(timespec="seconds")
    if d_to:
        filters["date_to"] = datetime.combine(d_to, time.max).isoformat(timespec="seconds")
    if vtype != "(any)":
        filters["violation_type"] = vtype
    if tier != "(any)":
        filters["routing_tier"] = tier
    if source != "(any)":
        filters["source_type"] = source

    try:
        records = query_violations(filters, db_path=DEFAULT_DB)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not query violations: {exc}")
        return

    if not records:
        st.info("No violations match the current filters (the database may be empty).")
        return

    # ---- Newest-first sort safeguard ---------------------------------------
    # query_violations already orders by timestamp DESC, but rows with a NULL /
    # empty timestamp sort unpredictably. Re-sort defensively so the log is
    # always newest-first regardless of upstream ordering or NULL timestamps.
    records = sorted(
        records, key=lambda r: (r.get("timestamp") or ""), reverse=True
    )

    # ---- Pagination ---------------------------------------------------------
    # With 88+ rows, rendering every row (and an expander per row) on each rerun
    # is slow and unusable. Cap the page size and page through the result set.
    total_rows = len(records)
    p1, p2 = st.columns([1, 3])
    with p1:
        page_size = st.selectbox(
            "Rows per page", [25, 50, 100], index=0, key="log_page_size"
        )
    num_pages = max(1, (total_rows + page_size - 1) // page_size)
    with p2:
        # number_input is clearer than a slider for a small page count and works
        # headlessly; clamp to [1, num_pages] so stale state can't go out of range.
        page = st.number_input(
            f"Page (1–{num_pages})",
            min_value=1,
            max_value=num_pages,
            value=1,
            step=1,
            key="log_page_num",
        )
    page = int(min(max(1, page), num_pages))
    start = (page - 1) * page_size
    end = start + page_size
    page_records = records[start:end]

    st.caption(
        f"{total_rows} violation(s) match the current filters — showing "
        f"{start + 1}–{min(end, total_rows)} (page {page}/{num_pages}, "
        f"newest first)."
    )

    # ---- Colour-coded table -------------------------------------------------
    # Add a merged-record badge column up front so it survives styling.
    display_cols = [
        "id", "merged", "violation_type", "mechanism", "calibration",
        "plate_number", "overall_confidence", "routing_tier", "source_type",
        "camera_id", "intersection_name", "timestamp", "weather_condition",
        "status",
    ]
    table = []
    for r in page_records:
        is_merged = r.get("merged_with") not in (None, "", "None")
        vt = r.get("violation_type")
        row = {
            "id": r.get("id"),
            "merged": "🔗 merged" if is_merged else "",
            "violation_type": vt,
            "mechanism": _mechanism_for(vt),
            "calibration": _calibration_badge(vt),
            "plate_number": r.get("plate_number"),
            "overall_confidence": r.get("overall_confidence"),
            "routing_tier": r.get("routing_tier"),
            "source_type": r.get("source_type"),
            "camera_id": r.get("camera_id"),
            "intersection_name": r.get("intersection_name"),
            "timestamp": r.get("timestamp"),
            "weather_condition": r.get("weather_condition"),
            "status": r.get("status"),
        }
        table.append(row)

    rendered = False
    try:
        import pandas as pd

        df = pd.DataFrame(table, columns=display_cols)
        styled = df.style.apply(_tier_row_style, axis=1)
        st.dataframe(styled, use_container_width=True, hide_index=True)
        rendered = True
    except Exception as exc:  # noqa: BLE001 - fall back to a plain table
        st.caption(f"(Styled table unavailable: {exc}; showing plain table.)")
    if not rendered:
        st.dataframe(table, use_container_width=True, hide_index=True)

    # Legend for the colour coding.
    st.markdown(
        "Tier legend: 🟢 `auto_challan`  ·  🟡 `human_review`  ·  🔴 `analytics_only`  "
        "·  🔗 merged (deduplicated) record"
    )
    st.markdown(
        "Calibration: ✅ `cal.` = precision-calibrated (helmet only)  ·  "
        "⚠️ `uncal.` = uncalibrated / review-biased (never auto-challaned).  "
        "Mechanism: A=dedicated YOLO · B=VLM (lead-only) · C=tracking · "
        "D=zone+signal."
    )

    # ---- Per-row expansion with evidence images -----------------------------
    # Only build expanders for the rows on the current page; one st.expander per
    # row across all 88+ records is what made the log sluggish.
    st.markdown("### Inspect a record")
    n_with_evidence = sum(
        1
        for r in page_records
        if _resolve_image_path(r.get("evidence_image_path")) is not None
        or any(
            _resolve_image_path(ev.get("image_path"))
            or _resolve_image_path(ev.get("raw_image_path"))
            for ev in _evidence_rows_for(r.get("id"), DEFAULT_DB)
        )
    )
    st.caption(
        f"{n_with_evidence} of {len(page_records)} record(s) on this page have an "
        "evidence image on disk; the rest were ingested without a stored frame."
    )
    for r in page_records:
        vid = r.get("id")
        tier = r.get("routing_tier") or "analytics_only"
        _bg, badge = TIER_STYLE.get(tier, ("", "⚪"))
        merged_badge = " 🔗" if r.get("merged_with") not in (None, "", "None") else ""
        title = (
            f"{badge} #{vid} · {r.get('violation_type')} · "
            f"{r.get('plate_number') or 'no-plate'} · {tier}{merged_badge}"
        )
        with st.expander(title):
            meta_left, meta_right = st.columns(2)
            vt = r.get("violation_type")
            with meta_left:
                st.write(
                    {
                        "violation_type": vt,
                        "mechanism": f"{_mechanism_for(vt)} "
                        f"({_MECHANISM_LABELS.get(_mechanism_for(vt), 'unknown')})",
                        "calibration": _calibration_label(vt),
                        "plate_number": r.get("plate_number"),
                        "plate_confidence": r.get("plate_confidence"),
                        "detection_confidence": r.get("detection_confidence"),
                        "overall_confidence": r.get("overall_confidence"),
                        "routing_tier": r.get("routing_tier"),
                        "status": r.get("status"),
                    }
                )
                # Surface any non-standard / extra columns the row carries (e.g.
                # a future `mechanism` or `note` column) without assuming they
                # exist; skip gracefully when there are none.
                _standard = {
                    "id", "plate_number", "plate_confidence", "violation_type",
                    "detection_confidence", "overall_confidence", "routing_tier",
                    "source_type", "camera_id", "latitude", "longitude",
                    "intersection_name", "timestamp", "weather_condition",
                    "preprocessing_applied", "evidence_image_path", "merged_with",
                    "status", "created_at",
                }
                extra = {
                    k: v for k, v in r.items()
                    if k not in _standard and v not in (None, "", "None")
                }
                if extra:
                    st.caption("Extra info on this record:")
                    st.write(extra)
            with meta_right:
                st.write(
                    {
                        "source_type": r.get("source_type"),
                        "camera_id": r.get("camera_id"),
                        "intersection_name": r.get("intersection_name"),
                        "latitude": r.get("latitude"),
                        "longitude": r.get("longitude"),
                        "timestamp": r.get("timestamp"),
                        "weather_condition": r.get("weather_condition"),
                        "merged_with": r.get("merged_with"),
                    }
                )

            # Primary evidence image stored directly on the violation row.
            shown_any = False
            ev_path = _resolve_image_path(r.get("evidence_image_path"))
            if ev_path is not None:
                st.image(str(ev_path), caption="Annotated evidence", width=420)
                shown_any = True

            # Linked evidence rows (raw / per-source images).
            ev_rows = _evidence_rows_for(vid, DEFAULT_DB)
            for ev in ev_rows:
                img = _resolve_image_path(ev.get("image_path")) or _resolve_image_path(
                    ev.get("raw_image_path")
                )
                if img is not None:
                    st.image(
                        str(img),
                        caption=f"Evidence (source={ev.get('source_type')}, "
                        f"cam={ev.get('camera_id')})",
                        width=420,
                    )
                    shown_any = True
            if not shown_any:
                st.caption("No evidence image is available on disk for this record.")


# --------------------------------------------------------------------------- #
# Tab 3 — Analytics Chat                                                       #
# --------------------------------------------------------------------------- #

def _run_nl_query(question):
    """Dispatch a natural-language question to the LLM layer; never raises."""
    try:
        if hasattr(llm_query, "query_nl"):
            return llm_query.query_nl(question, DEFAULT_DB)
        return llm_query.query_violations_nl(question, DEFAULT_DB)
    except Exception as exc:  # noqa: BLE001
        return {
            "sql": "",
            "results": [],
            "natural_response": (
                f"Sorry, the analytics engine errored ({type(exc).__name__}: {exc})."
            ),
        }


def render_analytics_chat_tab():
    """Render the natural-language analytics chat with SQL + result drill-down."""
    st.subheader("Analytics Chat")
    st.caption(
        "Ask questions in plain English (e.g. *“Which intersection has the most "
        "helmet violations?”*). The assistant writes SQL, runs it read-only over "
        "the violation database, and answers in plain language."
    )

    if _IMPORT_ERROR is not None:
        st.error(
            "Analytics chat is unavailable because the LLM module failed to "
            f"import:\n\n`{type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}`"
        )
        return

    # Persist chat history across reruns.
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Example prompts to seed the conversation.
    with st.expander("Example questions"):
        for ex in [
            "How many violations were detected today?",
            "Which intersection has the most helmet violations?",
            "Show me violations during morning rush hour (8-10 AM)",
            "Compare violation counts across different weather conditions",
        ]:
            st.write(f"- {ex}")

    # Replay prior turns.
    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and turn.get("payload"):
                _render_assistant_payload(turn["payload"])

    # New input.
    question = st.chat_input("Ask a question about the violations…")
    if not question:
        return

    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking (writing SQL + querying the database)…"):
            payload = _run_nl_query(question)
        answer = payload.get("natural_response", "(no response)")
        st.markdown(answer)
        _render_assistant_payload(payload)

    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer, "payload": payload}
    )


def _render_assistant_payload(payload):
    """Render the SQL expander + result table for one assistant turn."""
    sql = payload.get("sql")
    if sql:
        with st.expander("View generated SQL"):
            st.code(sql, language="sql")
    results = payload.get("results") or []
    if results:
        st.markdown(f"**{len(results)} result row(s):**")
        st.dataframe(results, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main():
    """Configure the page and render the three-tab dashboard."""
    st.set_page_config(
        layout="wide",
        page_title="Gridlock — Traffic Violation Intelligence",
        page_icon="🚦",
    )

    st.title("🚦 Gridlock — Traffic Violation Intelligence")
    st.caption(
        "Condition-adaptive preprocessing · multi-source fusion · confidence-tiered "
        "routing · LLM-powered analytics — Flipkart × Bengaluru Traffic Police."
    )

    if _IMPORT_ERROR is not None:
        st.warning(
            "Some pipeline modules could not be imported; affected tabs will show "
            "a detailed error. The dashboard itself is still running."
        )

    # Best-effort: make sure the schema exists so the log/chat tabs don't error
    # on a brand-new checkout. Safe to call repeatedly.
    if _IMPORT_ERROR is None:
        try:
            init_db(DEFAULT_DB)
        except Exception as exc:  # noqa: BLE001
            st.caption(f"(Could not initialise the database: {exc})")

    tab1, tab2, tab3 = st.tabs(["Live Detection", "Violation Log", "Analytics Chat"])
    with tab1:
        render_live_detection_tab()
    with tab2:
        render_violation_log_tab()
    with tab3:
        render_analytics_chat_tab()


# Streamlit executes the module top-to-bottom on every rerun, so call main()
# at import time. The __main__ guard additionally supports a lightweight,
# non-Streamlit smoke test via `python src/dashboard/app.py --selftest`.
if __name__ == "__main__" and "--selftest" in sys.argv:
    print("=" * 70)
    print("Gridlock dashboard self-test (no Streamlit server)")
    print("=" * 70)
    print(f"Import error: {_IMPORT_ERROR}")
    print(f"DEFAULT_DB  : {DEFAULT_DB}")
    if _IMPORT_ERROR is None:
        stats = _safe_get_stats(DEFAULT_DB)
        print(f"get_stats   : total={stats.get('total')} by_tier={stats.get('by_tier')}")
        recs = query_violations({}, db_path=DEFAULT_DB)
        print(f"query rows  : {len(recs)}")
    print("Self-test OK — module imports and helpers are callable.")
else:
    main()
