"""
Bootstrap sample images for module self-tests.

Creates a small set of local images under data/samples/ so that every module's
__main__ validation block can run WITHOUT waiting on the large dataset downloads:
  - real vehicle/person scenes (from ultralytics bundled assets)
  - a synthetic Indian-style license plate (for OCR tests)
  - weather variants (clear / hazy / low-light) for the weather classifier

Run:  python scripts/bootstrap_samples.py
"""
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"


def copy_ultralytics_assets() -> list[Path]:
    """Copy bundled ultralytics demo images (real scenes) into samples/."""
    out = []
    try:
        from ultralytics.utils import ASSETS
        for name, dst in [("bus.jpg", "traffic_bus.jpg"), ("zidane.jpg", "people.jpg")]:
            src = Path(ASSETS) / name
            if src.exists():
                target = SAMPLES / dst
                shutil.copy(src, target)
                out.append(target)
                print(f"  copied {src.name} -> {target.relative_to(ROOT)}")
    except Exception as e:  # pragma: no cover - best effort
        print(f"  [warn] ultralytics assets unavailable: {e}")
    return out


def make_synthetic_plate() -> Path:
    """Render a synthetic yellow Indian-style plate 'KA 01 AB 1234'."""
    img = np.full((160, 520, 3), (40, 215, 245), dtype=np.uint8)  # yellow BGR
    cv2.rectangle(img, (6, 6), (513, 153), (0, 0, 0), 4)
    cv2.putText(img, "KA 01 AB 1234", (24, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 1.7, (0, 0, 0), 5, cv2.LINE_AA)
    target = SAMPLES / "plate_synth.jpg"
    cv2.imwrite(str(target), img)
    print(f"  created synthetic plate -> {target.relative_to(ROOT)}")
    return target


def make_weather_variants(base: Path) -> list[Path]:
    """Derive clear / hazy / low-light variants from a base image."""
    out = []
    img = cv2.imread(str(base))
    if img is None:
        print(f"  [warn] cannot read base image {base}")
        return out

    # Clear = original
    clear = SAMPLES / "weather_clear.jpg"
    cv2.imwrite(str(clear), img)
    out.append(clear)

    # Hazy = low-contrast, washed-out (blend toward grey + reduce contrast)
    grey = np.full_like(img, 200)
    hazy = cv2.addWeighted(img, 0.45, grey, 0.55, 0)
    hazy = cv2.GaussianBlur(hazy, (5, 5), 0)
    cv2.imwrite(str(SAMPLES / "weather_hazy.jpg"), hazy)
    out.append(SAMPLES / "weather_hazy.jpg")

    # Low-light = gamma darken
    inv = 1.0 / 2.6
    lut = np.array([((i / 255.0) ** inv) * 255 for i in range(256)]).astype("uint8")
    dark = cv2.LUT(img, lut)
    cv2.imwrite(str(SAMPLES / "weather_lowlight.jpg"), dark)
    out.append(SAMPLES / "weather_lowlight.jpg")

    for p in out:
        print(f"  created {p.relative_to(ROOT)}")
    return out


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    print(f"Bootstrapping sample images into {SAMPLES.relative_to(ROOT)}/ ...")
    assets = copy_ultralytics_assets()
    make_synthetic_plate()
    base = assets[0] if assets else None
    if base is None:
        # Fabricate a base scene if assets missing
        base = SAMPLES / "traffic_bus.jpg"
        canvas = np.random.randint(60, 180, (640, 640, 3), dtype=np.uint8)
        cv2.rectangle(canvas, (200, 300), (440, 520), (90, 90, 90), -1)
        cv2.imwrite(str(base), canvas)
        print(f"  fabricated base scene -> {base.relative_to(ROOT)}")
    make_weather_variants(base)
    n = len(list(SAMPLES.glob("*.jpg")))
    print(f"Done. {n} sample images ready in {SAMPLES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
