"""
ocr_reader.py — Multi-tier license-plate OCR cascade for Gridlock.

Reads license-plate text from an image (file path or BGR numpy array) using a
three-tier cascade with super-resolution for tiny crops:

    crop -> [super-resolution if h<40px] -> Tier 1 PaddleOCR (pluggable)
                                          -> Tier 2 EasyOCR (primary engine)
                                          -> Tier 3 Qwen2.5-VL-3B (VLM fallback)

The best candidate is chosen by: prefer a valid Indian-format plate with the
highest confidence; a valid plate from a *later* tier beats an invalid plate
from an earlier one. Every reading is normalized (uppercase, alphanumeric only)
and validated against a lenient Indian number-plate regex.

Public API (UNCHANGED CONTRACT)
-------------------------------
read_plate(image_or_path) -> {
    text                  : normalized plate string (best reading), or ""
    confidence            : float in [0, 1]
    is_valid_indian_plate : bool
    source                : 'paddleocr' | 'easyocr' | 'qwen-vl' | 'none'  (added)
}
Accepts both a file path (str / pathlib.Path) and a BGR numpy array.

LAZY LOADING
------------
Importing this module loads NO OCR engine. EasyOCR and Qwen are each constructed
exactly once, on first actual use, via lazy singletons. This keeps import cheap
(a few seconds) so run_demo.py and the Streamlit dashboard can import it at
startup without OOM-ing alongside YOLO / a concurrent training job.

Module flags
------------
USE_VLM         : bool  — enable the Qwen VLM fallback tier (default True;
                          auto-disabled if Qwen fails to load).
PADDLE_AVAILABLE: bool  — None until probed; set True/False on first PaddleOCR
                          use. Broken in this environment (paddle 3.3.1 PIR bug),
                          so it probes False and Tier 1 is skipped cleanly.

Runnable both as:
    python src/detection/ocr_reader.py            # before/after comparison
    python -m src.detection.ocr_reader
"""

import sys
import pathlib

# Make the module runnable as a script AND as "python -m src.detection.ocr_reader"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import os
import re

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

# ---------------------------------------------------------------------------
# Indian plate validation
# ---------------------------------------------------------------------------
# Lenient format: 2 letters (state) + 1-2 digits (RTO) + 1-3 letters (series)
# + 1-4 digits (number). Operates on normalized text (uppercase, no spaces).
_INDIAN_PLATE_RE = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}$")

# Standardized crop height (pixels) fed to OCR — tall enough for EasyOCR to
# resolve glyphs, small enough to stay fast.
_TARGET_HEIGHT = 80

# Crops shorter than this are super-resolved 4x (cubic) before any OCR.
_SR_MIN_HEIGHT = 40
_SR_SCALE = 4

# Confidence below which (or when no valid plate is found) the VLM tier fires.
_VLM_TRIGGER_CONF = 0.6

# Heuristic confidences for the VLM (Qwen returns no probability).
# CAPPED below the trust line (0.6) after adversarial review: on degraded crops
# the VLM can emit a plausible but WRONG format-valid plate (~23% on tiny crops).
# A VLM read is therefore treated as a LEAD, never as high-confidence evidence —
# so it can never on its own push a violation into auto-challan; it must be
# verified by a human (the run_demo enforcement guard also forbids auto-challan
# on a VLM-sourced plate).
_VLM_CONF_VALID = 0.55
_VLM_CONF_INVALID = 0.35

# ---------------------------------------------------------------------------
# Module-level engine flags
# ---------------------------------------------------------------------------
USE_VLM = True            # VLM fallback tier enabled by default
PADDLE_AVAILABLE = None   # None = not yet probed; True/False after first probe

# Qwen model id (downloaded + verified locally).
_QWEN_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


# ===========================================================================
# Image loading + shared preprocessing / normalization helpers
# ===========================================================================
def _load_image(image_or_path):
    """Load a BGR image from a path or accept an existing BGR ndarray.

    Returns the image as a numpy array, or None if it cannot be loaded.
    """
    if isinstance(image_or_path, np.ndarray):
        return image_or_path

    path = pathlib.Path(image_or_path)
    if not path.exists():
        print(f"[ocr_reader] Image not found: {path}")
        return None

    img = cv2.imread(str(path))
    if img is None:
        print(f"[ocr_reader] Failed to decode image: {path}")
    return img


def _super_resolve(img):
    """Upscale tiny crops 4x with cubic interpolation before OCR.

    Real-ESRGAN is intentionally avoided (heavy); cubic is the agreed fast path.
    Only crops shorter than _SR_MIN_HEIGHT are upscaled; others pass through.
    Returns (image, was_upscaled).
    """
    h = img.shape[0]
    if h > 0 and h < _SR_MIN_HEIGHT:
        new_w = max(1, img.shape[1] * _SR_SCALE)
        new_h = max(1, h * _SR_SCALE)
        upscaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        return upscaled, True
    return img, False


def _preprocess_crop(img):
    """Prepare a plate crop for OCR: grayscale -> CLAHE -> standardized resize.

    Returns a single-channel uint8 image scaled to ~_TARGET_HEIGHT while keeping
    aspect ratio. Robust to color or already-grayscale input.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Local contrast enhancement helps faded / low-light plates.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    h, w = enhanced.shape[:2]
    if h > 0 and w > 0:
        scale = _TARGET_HEIGHT / float(h)
        new_w = max(1, int(round(w * scale)))
        # Upscale faded small crops, downscale large ones.
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        enhanced = cv2.resize(enhanced, (new_w, _TARGET_HEIGHT), interpolation=interp)

    return enhanced


def _normalize_text(raw):
    """Normalize OCR output: uppercase and strip everything but A-Z / 0-9."""
    if not raw:
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(raw).upper())


def is_valid_indian_plate(text):
    """Return True if normalized text matches the lenient Indian plate format."""
    return bool(_INDIAN_PLATE_RE.match(_normalize_text(text)))


# ===========================================================================
# Tier 1 — PaddleOCR (pluggable adapter; broken in this env -> skipped)
# ===========================================================================
_PADDLE = {"ocr": None}


def _probe_paddle():
    """Probe whether PaddleOCR can actually run inference in this environment.

    Sets the module-level PADDLE_AVAILABLE flag. Construction can succeed while
    inference raises the paddle 3.3.1 PIR-executor bug
    ("ConvertPirAttribute2RuntimeAttribute ... not support"), so we run a tiny
    inference to catch it. Everything is guarded — this never raises.
    """
    global PADDLE_AVAILABLE
    if PADDLE_AVAILABLE is not None:
        return PADDLE_AVAILABLE

    try:
        from paddleocr import PaddleOCR
        ocr = PaddleOCR(use_textline_orientation=False, lang="en")
        probe = np.full((48, 160, 3), 255, np.uint8)
        cv2.putText(probe, "AB12", (5, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        # Run a real inference — this is where the PIR bug surfaces.
        if hasattr(ocr, "predict"):
            ocr.predict(probe)
        else:  # older API
            ocr.ocr(probe)
        _PADDLE["ocr"] = ocr
        PADDLE_AVAILABLE = True
        print("[ocr_reader] Tier 1 PaddleOCR available.")
    except Exception as exc:  # noqa: BLE001 - broad on purpose; broken env is expected
        PADDLE_AVAILABLE = False
        msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"[ocr_reader] Tier 1 PaddleOCR unavailable (skipped): {msg[:120]}")
    return PADDLE_AVAILABLE


def _paddle_read(crop):
    """Tier 1 reader. Returns (norm_text, confidence) or (None, 0.0).

    Guaranteed never to raise. If PaddleOCR is unavailable (broken in this
    environment) it returns (None, 0.0) immediately so the cascade falls through.
    A future working install auto-activates this tier with no code change.
    """
    try:
        if not _probe_paddle():
            return None, 0.0
        ocr = _PADDLE["ocr"]
        # PaddleOCR expects an RGB / BGR HxWx3 image; pass color crop.
        img = crop if crop.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

        best_text, best_conf = "", 0.0
        if hasattr(ocr, "predict"):
            results = ocr.predict(img)
            for res in results or []:
                d = res if isinstance(res, dict) else getattr(res, "res", {})
                texts = d.get("rec_texts", []) or []
                scores = d.get("rec_scores", []) or []
                for t, s in zip(texts, scores):
                    norm = _normalize_text(t)
                    if norm and float(s) > best_conf:
                        best_text, best_conf = norm, float(s)
        else:  # legacy .ocr() API: [[ (bbox, (text, score)), ... ]]
            results = ocr.ocr(img)
            for line in results or []:
                for det in line or []:
                    try:
                        t, s = det[1][0], float(det[1][1])
                    except (IndexError, TypeError, ValueError):
                        continue
                    norm = _normalize_text(t)
                    if norm and s > best_conf:
                        best_text, best_conf = norm, s
        if best_text:
            return best_text, best_conf
    except Exception as exc:  # noqa: BLE001 - tier must never crash the cascade
        print(f"[ocr_reader] PaddleOCR inference error (skipped): {str(exc)[:100]}")
    return None, 0.0


# ===========================================================================
# Tier 2 — EasyOCR (primary working engine; lazy singleton)
# ===========================================================================
_READER = None


def _get_reader():
    """Return a process-wide singleton EasyOCR English Reader.

    Tries GPU first; on any error (no CUDA, OOM, driver issues) falls back to
    CPU so the module never crashes on a non-GPU host. Constructed lazily.
    """
    global _READER
    if _READER is not None:
        return _READER

    import easyocr  # imported lazily so module import stays cheap

    try:
        print("[ocr_reader] Initializing EasyOCR reader (gpu=True)...")
        _READER = easyocr.Reader(["en"], gpu=True)
        print("[ocr_reader] EasyOCR ready on GPU.")
    except Exception as exc:  # noqa: BLE001 - broad on purpose, fall back to CPU
        print(f"[ocr_reader] GPU init failed ({exc}); falling back to CPU...")
        _READER = easyocr.Reader(["en"], gpu=False)
        print("[ocr_reader] EasyOCR ready on CPU.")
    return _READER


def _easyocr_read(crop):
    """Tier 2 reader on an already-preprocessed crop.

    Returns (norm_text, confidence) for the best reading, considering both the
    single most-confident token and the left-to-right concatenation of tokens
    (plates are sometimes split across boxes). Never raises.
    """
    try:
        reader = _get_reader()
        detections = reader.readtext(crop, detail=1, paragraph=False)
    except Exception as exc:  # noqa: BLE001 - OCR must not crash the caller
        print(f"[ocr_reader] EasyOCR failed: {exc}")
        return None, 0.0

    if not detections:
        return None, 0.0

    # Strategy 1: best single token by confidence (after normalization).
    best_text, best_conf = "", 0.0
    ordered = []
    for det in detections:
        try:
            bbox, raw_text, conf = det[0], det[1], float(det[2])
            x_left = min(pt[0] for pt in bbox)
        except (IndexError, TypeError, ValueError):
            continue
        norm = _normalize_text(raw_text)
        if not norm:
            continue
        if conf > best_conf:
            best_text, best_conf = norm, conf
        ordered.append((x_left, norm, conf))

    # Strategy 2: concatenate tokens left-to-right; prefer if it forms a valid
    # plate while the single best token does not.
    ordered.sort(key=lambda t: t[0])
    if ordered:
        joined_text = "".join(tok for _, tok, _ in ordered)
        joined_conf = float(np.mean([c for _, _, c in ordered]))
    else:
        joined_text, joined_conf = "", 0.0

    candidates = []
    if best_text:
        candidates.append((best_text, best_conf))
    if joined_text and joined_text != best_text:
        candidates.append((joined_text, joined_conf))
    if not candidates:
        return None, 0.0

    valid = [c for c in candidates if is_valid_indian_plate(c[0])]
    if valid:
        return max(valid, key=lambda c: c[1])
    return max(candidates, key=lambda c: c[1])


# ===========================================================================
# Tier 3 — VLM fallback. Default Gemini 2.5 Flash (cloud); local Qwen2.5-VL if
# USE_LOCAL_VLM=1. Delegated to src.detection.vlm_backend so the OCR cascade and
# the violation classifiers share ONE pluggable backend and the local Qwen 7GB
# is reclaimed by default. A VLM read is a LEAD, never trusted for auto-challan:
# run_demo's trusted-source guard accepts only easyocr/paddleocr, so a 'gemini'/
# 'qwen' plate source can at most reach human_review.
# ===========================================================================


def _looks_hallucinated(norm):
    """Heuristic guard against VLM fabrications on illegible crops.

    On crops too small / blurry to read, Qwen tends to emit a placeholder such
    as a monotonic digit run ("1234567890") or a single repeated character.
    Returning those with a real confidence would poison the enforcement DB, so
    we reject the obvious patterns. Returns True if `norm` looks fabricated.
    """
    if not norm:
        return True
    # An Indian plate normalizes to <= ~10 chars. A long string is a VLM REFUSAL
    # or scene description ("THELICENSEPLATEISUNREADABLE..."), never a plate —
    # a cloud VLM (Gemini) tends to refuse verbosely on illegible crops.
    if len(norm) > 12:
        return True
    # A real plate has BOTH letters and digits; an all-letters ("UNREADABLE") or
    # all-digits blob is not a plausible plate read.
    if not re.search(r"[A-Z]", norm) or not re.search(r"[0-9]", norm):
        return True
    digits = re.sub(r"[^0-9]", "", norm)
    # A strictly ascending/descending digit run of length >= 5 (e.g. 123456789).
    for seq in ("0123456789", "9876543210"):
        if len(digits) >= 5 and digits in (seq + seq):
            return True
    # A single character repeated for the whole string (e.g. "AAAAAA").
    if len(norm) >= 4 and len(set(norm)) == 1:
        return True
    return False


def vlm_plate_reader(crop_bgr):
    """Tier 3 VLM reader via the shared pluggable backend (Gemini / local Qwen).

    Returns {text, confidence, source}. The VLM yields no calibrated probability,
    so confidence is heuristic and CAPPED below the trust line (~0.55 valid /
    ~0.35 invalid) — a VLM plate is a lead, never auto-challan evidence. Obvious
    fabrications on illegible crops are rejected (empty read) to keep the
    enforcement DB clean. Never raises; disables the tier on hard failure.
    """
    global USE_VLM
    from src.detection import vlm_backend
    if not vlm_backend.vlm_available():
        return {"text": "", "confidence": 0.0, "source": "vlm-none"}
    provider = vlm_backend.vlm_provider()
    try:
        raw = vlm_backend.vlm_text(
            crop_bgr,
            "Read the vehicle license plate number in this image. "
            "Return ONLY the alphanumeric characters.")
        norm = _normalize_text(raw or "")
        if not norm or _looks_hallucinated(norm):
            return {"text": "", "confidence": 0.0, "source": provider}
        conf = _VLM_CONF_VALID if is_valid_indian_plate(norm) else _VLM_CONF_INVALID
        return {"text": norm, "confidence": conf, "source": provider}
    except Exception as exc:  # noqa: BLE001 - VLM must not crash the cascade
        print(f"[ocr_reader] VLM tier ({provider}) failed ({str(exc)[:120]}); disabling.")
        USE_VLM = False
        return {"text": "", "confidence": 0.0, "source": provider}


# ===========================================================================
# Candidate selection
# ===========================================================================
def _pick_best(candidates):
    """Choose the best candidate from a list of (text, conf, source).

    Rule: prefer any valid Indian-format plate (highest confidence among them);
    a valid plate from a later tier therefore beats an invalid earlier one.
    Otherwise return the highest-confidence reading regardless of validity.
    """
    candidates = [(t, c, s) for (t, c, s) in candidates if t]
    if not candidates:
        return "", 0.0, "none"
    valid = [c for c in candidates if is_valid_indian_plate(c[0])]
    pool = valid if valid else candidates
    return max(pool, key=lambda c: c[1])


# ===========================================================================
# Public API
# ===========================================================================
def read_plate(image_or_path):
    """Read a license plate via the multi-tier cascade.

    Flow: load -> super-resolve tiny crops -> Tier 1 PaddleOCR (skipped if
    broken) -> Tier 2 EasyOCR -> Tier 3 Qwen VLM (only when the best non-VLM
    candidate is low-confidence or not a valid plate, and USE_VLM is True).

    Returns
    -------
    dict with keys:
        text                  : normalized plate string (best reading), or ""
        confidence            : float in [0, 1]
        is_valid_indian_plate : bool
        source                : 'paddleocr' | 'easyocr' | 'qwen-vl' | 'none'
    """
    result = {"text": "", "confidence": 0.0,
              "is_valid_indian_plate": False, "source": "none"}

    img = _load_image(image_or_path)
    if img is None:
        return result

    # Super-resolution: upscale tiny crops 4x (cubic) for the CLASSICAL engines
    # (EasyOCR / PaddleOCR), which read low-res crops better when upscaled. The
    # VLM is fed the ORIGINAL crop — Qwen has its own vision preprocessing and
    # empirically reads native pixels more accurately than the cubic upscale.
    try:
        sr_img, _ = _super_resolve(img)
    except Exception as exc:  # noqa: BLE001 - SR must never crash the pipeline
        print(f"[ocr_reader] Super-resolution failed ({exc}); using raw crop.")
        sr_img = img

    candidates = []  # list of (text, conf, source)

    # --- Tier 1: PaddleOCR (color crop; pluggable, currently broken -> skip) ---
    p_text, p_conf = _paddle_read(sr_img)
    if p_text:
        candidates.append((p_text, p_conf, "paddleocr"))

    # --- Tier 2: EasyOCR (preprocessed crop) ---
    try:
        prep = _preprocess_crop(sr_img)
    except Exception as exc:  # noqa: BLE001 - never crash on preprocessing
        print(f"[ocr_reader] Preprocessing failed ({exc}); using raw crop.")
        prep = sr_img
    e_text, e_conf = _easyocr_read(prep)
    if e_text:
        candidates.append((e_text, e_conf, "easyocr"))

    # Best non-VLM candidate so far.
    best_text, best_conf, _ = _pick_best(candidates)
    best_valid = is_valid_indian_plate(best_text)

    # --- Tier 3: Qwen VLM fallback (fed the ORIGINAL crop, not the SR one) ---
    # Fire only when the best classical reading is weak or not a valid plate.
    if USE_VLM and (best_conf < _VLM_TRIGGER_CONF or not best_valid):
        vlm = vlm_plate_reader(img)
        if vlm["text"]:
            candidates.append((vlm["text"], vlm["confidence"], vlm["source"]))

    # --- Final selection ---
    final_text, final_conf, final_source = _pick_best(candidates)
    result["text"] = final_text
    result["confidence"] = round(float(max(0.0, min(1.0, final_conf))), 4)
    result["is_valid_indian_plate"] = is_valid_indian_plate(final_text)
    result["source"] = final_source if final_text else "none"
    return result


# ===========================================================================
# Self-test: QUANTIFIED before/after comparison (EasyOCR-only vs cascade)
# ===========================================================================
def _easyocr_only_read(image_or_path):
    """Reference 'OLD' path: super-resolution + EasyOCR only (no VLM, no Paddle).

    Mirrors the previous module's behaviour with the new SR step held constant,
    so the before/after table isolates the *cascade's* contribution (Qwen tier).
    Returns the same dict shape as read_plate (source always 'easyocr'/'none').
    """
    result = {"text": "", "confidence": 0.0,
              "is_valid_indian_plate": False, "source": "none"}
    img = _load_image(image_or_path)
    if img is None:
        return result
    try:
        sr_img, _ = _super_resolve(img)
    except Exception:
        sr_img = img
    try:
        prep = _preprocess_crop(sr_img)
    except Exception:
        prep = sr_img
    text, conf = _easyocr_read(prep)
    if text:
        result["text"] = text
        result["confidence"] = round(float(max(0.0, min(1.0, conf))), 4)
        result["is_valid_indian_plate"] = is_valid_indian_plate(text)
        result["source"] = "easyocr"
    return result


def _read_cascade_capped(image_or_path, vlm_budget):
    """read_plate-equivalent, but only spends a VLM call if vlm_budget[0] > 0.

    vlm_budget is a single-element list used as a mutable counter so the caller
    can cap total Qwen calls across a whole batch. Returns (result, used_vlm).
    """
    result = {"text": "", "confidence": 0.0,
              "is_valid_indian_plate": False, "source": "none"}
    img = _load_image(image_or_path)
    if img is None:
        return result, False
    try:
        sr_img, _ = _super_resolve(img)
    except Exception:
        sr_img = img

    candidates = []
    p_text, p_conf = _paddle_read(sr_img)
    if p_text:
        candidates.append((p_text, p_conf, "paddleocr"))
    try:
        prep = _preprocess_crop(sr_img)
    except Exception:
        prep = sr_img
    e_text, e_conf = _easyocr_read(prep)
    if e_text:
        candidates.append((e_text, e_conf, "easyocr"))

    best_text, best_conf, _ = _pick_best(candidates)
    best_valid = is_valid_indian_plate(best_text)

    used_vlm = False
    if (USE_VLM and (best_conf < _VLM_TRIGGER_CONF or not best_valid)
            and vlm_budget[0] > 0):
        vlm_budget[0] -= 1
        used_vlm = True
        vlm = vlm_plate_reader(img)  # original crop, not super-resolved
        if vlm["text"]:
            candidates.append((vlm["text"], vlm["confidence"], vlm["source"]))

    final_text, final_conf, final_source = _pick_best(candidates)
    result["text"] = final_text
    result["confidence"] = round(float(max(0.0, min(1.0, final_conf))), 4)
    result["is_valid_indian_plate"] = is_valid_indian_plate(final_text)
    result["source"] = final_source if final_text else "none"
    return result, used_vlm


def _yolo_crop(image_path, label_path, class_idx):
    """Yield BGR crops for every box of `class_idx` in a YOLO label file."""
    img = cv2.imread(str(image_path))
    if img is None or not pathlib.Path(label_path).exists():
        return
    h, w = img.shape[:2]
    with open(label_path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 5 or int(parts[0]) != class_idx:
                continue
            cx, cy, bw, bh = (float(p) for p in parts[1:5])
            x1 = max(0, int((cx - bw / 2) * w))
            y1 = max(0, int((cy - bh / 2) * h))
            x2 = min(w, int((cx + bw / 2) * w))
            y2 = min(h, int((cy + bh / 2) * h))
            if x2 > x1 and y2 > y1:
                yield img[y1:y2, x1:x2], (x2 - x1, y2 - y1)


def _summarize(results):
    """Return (n, valid_rate, mean_conf) over a list of read dicts."""
    n = len(results)
    if n == 0:
        return 0, 0.0, 0.0
    valid = sum(1 for r in results if r["is_valid_indian_plate"])
    nonempty = sum(1 for r in results if r["text"])
    mean_conf = float(np.mean([r["confidence"] for r in results]))
    return n, valid / n, mean_conf, nonempty / n


def _run_comparison():
    """OLD (EasyOCR-only) vs NEW (cascade) — quantified before/after."""
    import random
    random.seed(7)

    LP = PROJECT_ROOT / "data" / "license_plate"
    HD = PROJECT_ROOT / "data" / "helmet_dataset"

    # ---- (A) license_plate dataset: full images (single plate per image) ----
    print("\n" + "=" * 72)
    print("(A) license_plate dataset — full plate images (~60 sampled)")
    print("=" * 72)
    lp_imgs = []
    for split in ("train", "valid"):
        d = LP / split / "images"
        if d.exists():
            lp_imgs += sorted(d.glob("*.jpg")) + sorted(d.glob("*.png"))
    random.shuffle(lp_imgs)
    lp_imgs = lp_imgs[:60]
    print(f"    sampled {len(lp_imgs)} images")

    old_a, new_a = [], []
    budget_a = [20]  # cap VLM calls in set A
    for i, p in enumerate(lp_imgs, 1):
        old_a.append(_easyocr_only_read(p))
        res, _ = _read_cascade_capped(p, budget_a)
        new_a.append(res)
        if i % 15 == 0:
            print(f"    ...{i}/{len(lp_imgs)} (VLM budget left {budget_a[0]})")

    # ---- (B) helmet test: number-plate GT boxes (class idx 3) ----
    print("\n" + "=" * 72)
    print("(B) helmet_dataset/test — number-plate GT crops (class 3, ~40)")
    print("=" * 72)
    hd_labels = sorted((HD / "test" / "labels").glob("*.txt"))
    random.shuffle(hd_labels)
    crops_b = []
    for lab in hd_labels:
        img_p = HD / "test" / "images" / (lab.stem + ".jpg")
        if not img_p.exists():
            continue
        for crop, _dims in _yolo_crop(img_p, lab, class_idx=3):
            crops_b.append(crop)
        if len(crops_b) >= 40:
            break
    crops_b = crops_b[:40]
    print(f"    collected {len(crops_b)} number-plate crops")

    old_b, new_b = [], []
    budget_b = [20]  # cap VLM calls in set B
    for i, crop in enumerate(crops_b, 1):
        old_b.append(_easyocr_only_read(crop))
        res, _ = _read_cascade_capped(crop, budget_b)
        new_b.append(res)
        if i % 10 == 0:
            print(f"    ...{i}/{len(crops_b)} (VLM budget left {budget_b[0]})")

    # ---- summary table ----
    def _row(label, results):
        n, vr, mc, rr = _summarize(results)
        return f"    {label:<26} n={n:<4} read-rate={rr:5.1%}  valid-rate={vr:5.1%}  mean-conf={mc:.3f}"

    def _src_counts(results):
        from collections import Counter
        c = Counter(r["source"] for r in results if r["text"])
        return dict(c)

    def _vlm_recovered(old, new):
        """# crops where the cascade read something the OLD path missed (text='')."""
        return sum(1 for o, n in zip(old, new)
                   if not o["text"] and n["text"] and n["source"] == "qwen-vl")

    print("\n" + "=" * 72)
    print("BEFORE / AFTER SUMMARY  (read-rate = non-empty, valid-rate = Indian fmt)")
    print("=" * 72)
    print("[A] license_plate full images")
    print(_row("OLD  EasyOCR-only", old_a))
    print(_row("NEW  cascade", new_a))
    print(f"    cascade source mix: {_src_counts(new_a)}   "
          f"VLM-recovered (was blank): {_vlm_recovered(old_a, new_a)}")
    print("[B] helmet test plate crops (class 3)")
    print(_row("OLD  EasyOCR-only", old_b))
    print(_row("NEW  cascade", new_b))
    print(f"    cascade source mix: {_src_counts(new_b)}   "
          f"VLM-recovered (was blank): {_vlm_recovered(old_b, new_b)}")

    # ---- (C) HEADLINE: specific failed small crops ----
    print("\n" + "=" * 72)
    print("(C) HEADLINE — small/low-res plate crops the live pipeline failed on")
    print("=" * 72)
    headline_stems = [
        "BikesHelmets394_png_jpg.rf.f620f1f52c08f4d48be6a3ad7fbe4273",
        "frame_10_577_jpg.rf.eacd4b6127328061eefb140cf4340d37",
        "frame_10_591_jpg.rf.1105ad6867b5e29193802b811e94747b",
    ]
    headline_crops = []  # (label, crop)
    for stem in headline_stems:
        img_p = HD / "test" / "images" / (stem + ".jpg")
        lab_p = HD / "test" / "labels" / (stem + ".txt")
        if not img_p.exists():
            continue
        for idx, (crop, dims) in enumerate(_yolo_crop(img_p, lab_p, class_idx=3)):
            tag = f"{stem.split('_jpg')[0]}#{idx} ({dims[0]}x{dims[1]}px)"
            headline_crops.append((tag, crop))

    print(f"    {len(headline_crops)} small plate crops\n")
    hdr = f"    {'crop':<34} {'BEFORE EasyOCR':<22} {'AFTER cascade':<22} {'src':<8}"
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    budget_c = [len(headline_crops) + 2]  # ensure VLM fires on every headline crop
    for tag, crop in headline_crops:
        before = _easyocr_only_read(crop)
        after, _ = _read_cascade_capped(crop, budget_c)
        b = f"{(before['text'] or '-'):<10} {before['confidence']:.3f}"
        a = f"{(after['text'] or '-'):<10} {after['confidence']:.3f}"
        print(f"    {tag:<34} {b:<22} {a:<22} {after['source']:<8}")

    print("\n[ocr_reader] Comparison complete.")


if __name__ == "__main__":
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

    # Quick contract self-test on the synthetic plate.
    sample = SAMPLES_DIR / "plate_synth.jpg"
    if sample.exists():
        print(f"[ocr_reader] Self-test on: {sample}")
        out = read_plate(sample)
        print(f"    text={out['text']!r} conf={out['confidence']} "
              f"valid={out['is_valid_indian_plate']} source={out['source']}")

    # Full quantified before/after comparison.
    try:
        _run_comparison()
    except Exception as exc:  # noqa: BLE001 - report, never crash the demo run
        import traceback
        print(f"[ocr_reader] Comparison error: {exc}")
        traceback.print_exc()
