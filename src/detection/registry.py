"""
registry.py — the Violation Detector Registry (multi-violation keystone).

Every violation type plugs in a detector behind ONE interface and returns
ViolationCandidate objects carrying an `evidence_strength` in [0,1]. That single
abstraction lets four very different mechanisms share the EXISTING, unchanged
router -> dedup -> DB:

    A  dedicated YOLO      -> evidence_strength = detection confidence
    B  VLM classification  -> evidence_strength = capped self-report (lead only)
    C  tracking logic       -> evidence_strength = dwell-ratio / heading-margin
    D  zone + signal-state  -> evidence_strength = crossing-margin x signal-conf

`compute_overall_confidence(det, plate, type)` consumes evidence_strength in the
`det` slot, so adding the 8th violation type ever is one REGISTRY entry plus one
router dict line — nothing downstream changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, runtime_checkable

# Canonical violation vocabulary (the 7 the problem statement requires).
VIOLATION_TYPES = [
    "helmet",
    "triple_riding",
    "seatbelt",
    "wrong_side_driving",
    "illegal_parking",
    "red_light",
    "stop_line",
]

# Mechanism legend, for documentation/UX.
MECHANISMS = {
    "A": "dedicated YOLO model",
    "B": "VLM classification (lead-only)",
    "C": "tracking logic",
    "D": "spatial zone + signal-state",
}


@dataclass
class FrameContext:
    """Everything any detector might need for one frame (computed once)."""
    detections: list[dict]                       # UNION of helmet + COCO boxes: {class_name, confidence, bbox, class_id, source}
    timestamp: str                               # ISO timestamp of this frame
    frame: Optional[Any] = None                  # BGR ndarray (None in some single-image paths)
    image_path: Optional[str] = None
    tracks: Optional[dict] = None                # CentroidIoUTracker snapshot: track_id -> {centroid, history, hits, last_seen, type, box}
    camera_config: Optional[Any] = None          # CameraConfig (zones/lines/lane dirs/light roi) or None
    signal_state: Optional[str] = None           # 'red'|'amber'|'green'|'unknown' or None
    plate_lookup: Optional[Callable] = None      # callable(bbox)->(text, conf, source, is_valid) reusing the OCR cascade
    fps: float = 1.0
    extra: dict = field(default_factory=dict)


@dataclass
class ViolationCandidate:
    """One candidate violation emitted by a detector; mechanism-agnostic."""
    violation_type: str
    evidence_strength: float                     # [0,1] -> fills the router 'det' slot (NOT a raw YOLO conf)
    bbox: Optional[list] = None
    track_id: Optional[int] = None
    plate_text: Optional[str] = None
    plate_confidence: float = 0.0
    plate_source: Optional[str] = None           # 'easyocr'|'paddleocr'|'gemini'|'qwen'|None
    plate_valid: bool = False
    evidence_frames: list = field(default_factory=list)  # [(ndarray|path, label)] — >=1 for single-frame, pairs/strips for temporal
    vlm_lead_only: bool = False                  # True => CAP overall below auto (never auto-challan)
    cannot_tell: bool = False                    # VLM abstention => analytics_only
    mechanism: str = "?"
    note: str = ""
    extra: dict = field(default_factory=dict)

    def clamp(self) -> "ViolationCandidate":
        self.evidence_strength = max(0.0, min(1.0, float(self.evidence_strength)))
        self.plate_confidence = max(0.0, min(1.0, float(self.plate_confidence)))
        return self


@runtime_checkable
class ViolationDetector(Protocol):
    """Common interface every violation detector implements."""
    violation_type: str
    mechanism: str            # 'A'|'B'|'C'|'D'
    requires_video: bool      # True for temporal types (wrong_side, parking, red_light, stop_line)

    def detect(self, ctx: FrameContext) -> list[ViolationCandidate]:
        ...


# Global registry --------------------------------------------------------------
REGISTRY: "dict[str, ViolationDetector]" = {}


def register(detector: ViolationDetector) -> ViolationDetector:
    """Register a detector instance (idempotent, keyed by violation_type)."""
    REGISTRY[detector.violation_type] = detector
    return detector


def get_detectors(video: bool = False) -> list:
    """Applicable detectors for the current mode (video=True enables temporal types)."""
    return [d for d in REGISTRY.values() if video or not getattr(d, "requires_video", False)]


def run_detectors(ctx: FrameContext, video: bool = False) -> list[ViolationCandidate]:
    """Run every applicable detector on the context; never let one crash the rest."""
    out: list[ViolationCandidate] = []
    for det in get_detectors(video=video):
        try:
            for c in det.detect(ctx) or []:
                c.mechanism = c.mechanism if c.mechanism != "?" else getattr(det, "mechanism", "?")
                out.append(c.clamp())
        except Exception as exc:  # noqa: BLE001 - one detector must not break the pipeline
            print(f"[registry] detector '{getattr(det,'violation_type','?')}' failed: {exc}")
    return out


def load_builtin_detectors():
    """Import the detectors package so each module self-registers. Idempotent."""
    try:
        from src.detection import detectors  # noqa: F401  (import triggers registration)
    except Exception as exc:  # noqa: BLE001
        print(f"[registry] could not load builtin detectors: {exc}")
    return REGISTRY


if __name__ == "__main__":
    print("Canonical violation types:", VIOLATION_TYPES)
    reg = load_builtin_detectors()
    print(f"Registered detectors ({len(reg)}):")
    for vt, d in reg.items():
        print(f"  {vt:20s} mechanism={getattr(d,'mechanism','?')} requires_video={getattr(d,'requires_video','?')}")
    # Smoke: build an empty context and run single-image detectors.
    ctx = FrameContext(detections=[], timestamp="2026-06-20T10:00:00")
    cands = run_detectors(ctx, video=False)
    print(f"Single-image run on empty context -> {len(cands)} candidates (expected 0).")
