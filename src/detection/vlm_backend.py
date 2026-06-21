"""
vlm_backend.py — unified Vision-Language-Model backend for Gridlock.

One backend serves BOTH the OCR tier-3 fallback and the VLM violation
classifiers (triple-riding count, seatbelt). Providers, in priority order:

    1. gemini  — Gemini 2.5 Flash (cloud, google-genai SDK). DEFAULT when
                 GEMINI_API_KEY is set. Frees the ~7GB the local Qwen used.
    2. qwen    — local Qwen2.5-VL-3B (offline / no-cloud / CI). Opt-in via
                 USE_LOCAL_VLM=1 (or auto when no Gemini key AND it is allowed).
    3. none    — disabled. Callers degrade gracefully (OCR stays on the trusted
                 classical engine; VLM violation detectors emit cannot_tell).

ADVERSARIAL-AUDIT RULE baked in: a VLM output is a LEAD, never auto-challan
evidence (it can fabricate fluent-but-wrong text/labels). Callers must cap VLM
results below the auto-challan threshold; this module never claims calibrated
confidence.

Public API:
    vlm_available() -> bool
    vlm_provider()  -> 'gemini' | 'qwen' | 'none'
    vlm_json(image_bgr, prompt, schema_hint=None) -> dict | None
    vlm_text(image_bgr, prompt, max_tokens=32)     -> str | None
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

_ENV = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(_ENV)

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()
# Allow local Qwen as an explicit offline fallback (default off -> VRAM reclaimed).
USE_LOCAL_VLM = (os.getenv("USE_LOCAL_VLM", "0").strip() not in ("", "0", "false", "False"))

_QWEN_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
_state = {"provider": None, "gemini": None, "qwen": None}


# --------------------------------------------------------------------------- #
# Provider selection
# --------------------------------------------------------------------------- #
def vlm_provider() -> str:
    """Resolve (and cache) the active provider name."""
    if _state["provider"] is not None:
        return _state["provider"]
    if GEMINI_API_KEY:
        _state["provider"] = "gemini"
    elif USE_LOCAL_VLM:
        _state["provider"] = "qwen"
    else:
        _state["provider"] = "none"
    print(f"[vlm_backend] provider = {_state['provider']} "
          f"(gemini_key={'set' if GEMINI_API_KEY else 'empty'}, local_qwen={'on' if USE_LOCAL_VLM else 'off'})")
    return _state["provider"]


def vlm_available() -> bool:
    return vlm_provider() != "none"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _to_jpeg_bytes(image_bgr) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", image_bgr)
    return buf.tobytes() if ok else b""


def _strip_json(text: str):
    """Extract the first JSON object from a model reply (tolerates ``` fences)."""
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
def _gemini_client():
    if _state["gemini"] is None:
        from google import genai
        _state["gemini"] = genai.Client(api_key=GEMINI_API_KEY)
    return _state["gemini"]


def _gemini_call(image_bgr, prompt, as_json):
    from google.genai import types
    client = _gemini_client()
    parts = [
        types.Part.from_bytes(data=_to_jpeg_bytes(image_bgr), mime_type="image/jpeg"),
        types.Part.from_text(text=prompt),
    ]
    cfg = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json" if as_json else "text/plain",
    )
    resp = client.models.generate_content(
        model=GEMINI_MODEL, contents=parts, config=cfg)
    return (resp.text or "").strip()


# --------------------------------------------------------------------------- #
# Qwen (local, lazy, opt-in)
# --------------------------------------------------------------------------- #
def _qwen():
    if _state["qwen"] is None:
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            _QWEN_ID, torch_dtype=torch.float16, device_map="cuda")
        proc = AutoProcessor.from_pretrained(_QWEN_ID)
        _state["qwen"] = (model, proc)
    return _state["qwen"]


def _qwen_call(image_bgr, prompt):
    import cv2
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    model, proc = _qwen()
    img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(msgs)
    inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors="pt").to("cuda")
    out = model.generate(**inp, max_new_tokens=128, do_sample=False)
    gen = out[:, inp["input_ids"].shape[1]:]
    return proc.batch_decode(gen, skip_special_tokens=True)[0].strip()


# --------------------------------------------------------------------------- #
# Public calls
# --------------------------------------------------------------------------- #
def vlm_text(image_bgr, prompt, max_tokens=32):
    """Free-text VLM call (used by OCR tier-3). Returns text or None."""
    prov = vlm_provider()
    try:
        if prov == "gemini":
            return _gemini_call(image_bgr, prompt, as_json=False)
        if prov == "qwen":
            return _qwen_call(image_bgr, prompt)
    except Exception as exc:  # noqa: BLE001 - VLM must never crash a caller
        print(f"[vlm_backend] {prov} text call failed: {exc}")
    return None


def vlm_json(image_bgr, prompt, schema_hint=None):
    """Structured VLM call. Appends schema_hint, parses JSON. Returns dict or None."""
    prov = vlm_provider()
    full = prompt
    if schema_hint:
        full = prompt + "\nReturn ONLY valid JSON of the form: " + schema_hint
    try:
        if prov == "gemini":
            return _strip_json(_gemini_call(image_bgr, full, as_json=True))
        if prov == "qwen":
            return _strip_json(_qwen_call(image_bgr, full))
    except Exception as exc:  # noqa: BLE001
        print(f"[vlm_backend] {prov} json call failed: {exc}")
    return None


if __name__ == "__main__":
    import numpy as np
    print("provider:", vlm_provider(), "| available:", vlm_available())
    # 64x64 noise crop — exercises the call path (no key -> None, graceful).
    crop = np.random.randint(0, 255, (64, 180, 3), dtype="uint8")
    r = vlm_json(crop, "Count the people in this image.",
                 schema_hint='{"count": int, "cannot_tell": bool}')
    print("vlm_json result:", r, "(None expected when provider=none)")
