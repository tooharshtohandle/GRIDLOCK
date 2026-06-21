"""Synthetic image degradation for the Gridlock preprocessing benchmark.

This module produces physically-motivated degraded versions of clean camera
frames so we can measure how robust the preprocessing / detection pipeline is
under adverse conditions (fog, rain, low-light, motion blur). It is used by the
DAWN benchmark and for ad-hoc stress testing.

Public functions (BGR ndarray in -> BGR ndarray out):
    add_fog(image, intensity=0.5)
    add_rain(image, intensity=0.5)
    add_low_light(image, gamma=2.5)
    add_blur(image, kernel_size=7)

All functions accept either a BGR ndarray or a path (str / pathlib.Path) and
return a freshly allocated BGR uint8 ndarray (the input is never mutated).
"""

import sys
import pathlib

# Make the module runnable both as "python src/preprocessing/synthetic_degrade.py"
# and as "python -m src.preprocessing.synthetic_degrade".
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _to_image(image_or_path):
    """Load a BGR ndarray from a path, or return the array unchanged.

    Args:
        image_or_path: a BGR ndarray, or a str / pathlib.Path to an image.

    Returns:
        A BGR uint8 ndarray (a copy when a path was supplied; the original
        object when an ndarray was supplied).

    Raises:
        FileNotFoundError: if a path is given but cannot be read.
        TypeError: if the argument is neither an ndarray nor a path-like.
    """
    if isinstance(image_or_path, np.ndarray):
        return image_or_path
    if isinstance(image_or_path, (str, Path)):
        path = Path(image_or_path)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return img
    raise TypeError(
        f"Expected ndarray or path-like, got {type(image_or_path).__name__}"
    )


def add_fog(image, intensity=0.5):
    """Add atmospheric fog using the standard scattering model.

    Implements I = J * t + A * (1 - t), where J is the clean radiance, A is
    the near-white airlight, and t = exp(-beta * depth) is transmission.
    Depth is approximated with a vertical gradient (top of frame = far away =
    more fog), so the horizon greys out first, like real fog.

    Args:
        image: BGR ndarray or path.
        intensity: float in [0, 1]; scales the scattering coefficient beta and
            the overall fog strength. 0 = almost clear, 1 = heavy fog.

    Returns:
        Foggy BGR uint8 ndarray.
    """
    img = _to_image(image).astype(np.float32)
    h, w = img.shape[:2]

    intensity = float(np.clip(intensity, 0.0, 1.0))

    # Airlight: near-white, slightly cool (typical for daytime fog).
    airlight = np.array([235.0, 235.0, 235.0], dtype=np.float32)

    # Depth map: 0 at the bottom (near) -> 1 at the top (far). Add a small
    # floor so even the near field has a touch of haze.
    depth = np.linspace(1.0, 0.15, num=h, dtype=np.float32).reshape(h, 1)
    depth = np.repeat(depth, w, axis=1)

    # beta grows with intensity. Transmission t = exp(-beta * depth).
    beta = 0.6 + 2.4 * intensity
    transmission = np.exp(-beta * depth)
    transmission = transmission[:, :, np.newaxis]  # (h, w, 1) broadcasts over channels

    foggy = img * transmission + airlight * (1.0 - transmission)
    return np.clip(foggy, 0, 255).astype(np.uint8)


def add_rain(image, intensity=0.5):
    """Overlay random diagonal rain streaks, then a slight motion blur.

    Rain streaks are drawn as semi-transparent bright diagonal lines and then
    blurred along their direction with a motion-blur kernel so they read as
    falling rain rather than static scratches. A faint global desaturation /
    darkening evokes the overcast sky that accompanies rain.

    Args:
        image: BGR ndarray or path.
        intensity: float in [0, 1]; controls streak count, length and the
            strength of the motion blur.

    Returns:
        Rainy BGR uint8 ndarray.
    """
    img = _to_image(image).copy()
    h, w = img.shape[:2]

    intensity = float(np.clip(intensity, 0.0, 1.0))

    # Build a black layer and draw bright streaks onto it.
    rain_layer = np.zeros((h, w), dtype=np.uint8)

    rng = np.random.default_rng(42)  # deterministic for reproducible benchmarks
    num_drops = int(600 + 2400 * intensity)
    length = int(10 + 25 * intensity)
    slant = -1 - int(2 * intensity)  # diagonal direction (down-left)

    for _ in range(num_drops):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        x2 = x + slant * length
        y2 = y + length
        brightness = int(rng.integers(160, 230))
        cv2.line(rain_layer, (x, y), (x2, y2), brightness, 1, lineType=cv2.LINE_AA)

    # Motion-blur the streaks along the falling direction.
    blur_len = max(3, length // 2)
    motion_kernel = np.zeros((blur_len, blur_len), dtype=np.float32)
    motion_kernel[:, blur_len // 2] = 1.0  # vertical-ish streak
    motion_kernel /= motion_kernel.sum()
    rain_layer = cv2.filter2D(rain_layer, -1, motion_kernel)

    rain_bgr = cv2.cvtColor(rain_layer, cv2.COLOR_GRAY2BGR).astype(np.float32)

    # Overcast tint: gently darken and desaturate the scene before adding rain.
    overcast = img.astype(np.float32) * (1.0 - 0.15 * intensity)
    alpha = 0.55 + 0.25 * intensity
    rainy = overcast + alpha * rain_bgr

    rainy = np.clip(rainy, 0, 255).astype(np.uint8)

    # Final slight global motion blur to sell the "in motion" look.
    rainy = cv2.blur(rainy, (3, 3))
    return rainy


def add_low_light(image, gamma=2.5):
    """Darken an image with a gamma curve (LUT-based).

    Applies out = 255 * (in / 255) ** gamma using a precomputed 256-entry LUT.
    gamma > 1 darkens (mid-tones drop faster than highlights), simulating
    under-exposed night-time capture.

    Args:
        image: BGR ndarray or path.
        gamma: float > 0; larger = darker. 1.0 is a no-op.

    Returns:
        Darkened BGR uint8 ndarray.
    """
    img = _to_image(image)
    gamma = max(float(gamma), 1e-3)

    inv = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.power(inv, gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def add_blur(image, kernel_size=7):
    """Apply Gaussian blur to simulate defocus / atmospheric softening.

    Args:
        image: BGR ndarray or path.
        kernel_size: odd positive int; the Gaussian kernel side length. Even
            values are bumped up to the next odd number.

    Returns:
        Blurred BGR uint8 ndarray.
    """
    img = _to_image(image)
    k = int(kernel_size)
    if k < 1:
        k = 1
    if k % 2 == 0:
        k += 1  # GaussianBlur requires an odd kernel size
    return cv2.GaussianBlur(img, (k, k), 0)


def _label(img, text):
    """Return a copy of img with a text banner drawn at the top-left."""
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
        (255, 255, 255), 2, cv2.LINE_AA,
    )
    return out


def _build_montage(clean):
    """Build a labeled 2x3 montage: original + 4 degraded versions."""
    panels = [
        _label(clean, "Original"),
        _label(add_fog(clean, intensity=0.6), "Fog"),
        _label(add_rain(clean, intensity=0.6), "Rain"),
        _label(add_low_light(clean, gamma=2.5), "Low-light"),
        _label(add_blur(clean, kernel_size=9), "Blur"),
    ]
    # Pad to fill a 2x3 grid with a blank panel.
    blank = np.zeros_like(clean)
    panels.append(_label(blank, ""))

    row1 = cv2.hconcat(panels[0:3])
    row2 = cv2.hconcat(panels[3:6])
    return cv2.vconcat([row1, row2])


if __name__ == "__main__":
    print("[synthetic_degrade] self-test starting...")

    sample = PROJECT_ROOT / "data" / "samples" / "weather_clear.jpg"
    out_dir = PROJECT_ROOT / "data" / "samples" / "_out"
    out_path = out_dir / "synthetic_degrade_demo.jpg"

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[synthetic_degrade] loading sample: {sample}")
        clean = _to_image(sample)
        print(f"[synthetic_degrade] loaded image of shape {clean.shape}")

        print("[synthetic_degrade] generating fog...")
        fog = add_fog(clean, intensity=0.6)
        print("[synthetic_degrade] generating rain...")
        rain = add_rain(clean, intensity=0.6)
        print("[synthetic_degrade] generating low-light...")
        low = add_low_light(clean, gamma=2.5)
        print("[synthetic_degrade] generating blur...")
        blur = add_blur(clean, kernel_size=9)

        # Sanity checks: same shape, valid dtype, and actually different.
        for name, deg in [("fog", fog), ("rain", rain), ("low", low), ("blur", blur)]:
            assert deg.shape == clean.shape, f"{name} shape mismatch"
            assert deg.dtype == np.uint8, f"{name} dtype mismatch"
            diff = float(np.mean(np.abs(deg.astype(np.int16) - clean.astype(np.int16))))
            print(f"[synthetic_degrade]   {name}: mean abs diff vs original = {diff:.2f}")
            assert diff > 1.0, f"{name} did not visibly change the image"

        print("[synthetic_degrade] building montage...")
        montage = _build_montage(clean)
        ok = cv2.imwrite(str(out_path), montage)
        if not ok:
            raise IOError(f"cv2.imwrite failed for {out_path}")

        print(f"[synthetic_degrade] SUCCESS -> saved montage to {out_path}")
        print(f"[synthetic_degrade] montage shape: {montage.shape}")
    except Exception as exc:  # noqa: BLE001 - self-test should report, not crash silently
        print(f"[synthetic_degrade] SELF-TEST FAILED: {type(exc).__name__}: {exc}")
        raise
