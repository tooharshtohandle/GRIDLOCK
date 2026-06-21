"""
Violation detector implementations. Importing this package self-registers every
detector into src.detection.registry.REGISTRY. Each import is guarded so a
missing/broken detector never blocks the others.
"""
_MODULES = [
    "helmet_detector",          # A  — no-helmet class (single frame)
    "triple_riding_detector",   # B  — rider count (single frame)
    "seatbelt_detector",        # B  — VLM on windshield crop (single frame)
    "parking_detector",         # C+D — tracker dwell in no-park zone (video)
    "wrongway_detector",        # C  — track heading vs lane reference (video)
    "signal_detector",          # D  — red_light + stop_line via zone+signal (video)
]

for _m in _MODULES:
    try:
        __import__(f"src.detection.detectors.{_m}", fromlist=["*"])
    except Exception as _exc:  # noqa: BLE001
        print(f"[detectors] could not load {_m}: {_exc}")
