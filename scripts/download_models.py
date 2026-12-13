"""Prefetch and verify pretrained weights for Intelligent Media Restoration Studio."""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path
from typing import Callable, TypeVar

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_CACHE_DIR = PROJECT_ROOT / "models_cache"
DNCNN_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_color_blind.pth"
DNCNN_PATH = MODELS_CACHE_DIR / "dncnn_color_blind.pth"
DNCNN_MIN_BYTES = 2_500_000

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
SIGLIP_MODEL_ID = "google/siglip-base-patch16-256-multilingual"

T = TypeVar("T")


def _with_retries(label: str, fn: Callable[[], T], max_attempts: int = 5, delay_sec: float = 3.0) -> T:
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[WARN] {label} failed on attempt {attempt}/{max_attempts}: {exc}", flush=True)
            if attempt < max_attempts:
                time.sleep(delay_sec)
    raise RuntimeError(f"{label} failed after {max_attempts} attempts: {last_err}") from last_err


def download_dncnn() -> Path:
    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if DNCNN_PATH.exists() and DNCNN_PATH.stat().st_size >= DNCNN_MIN_BYTES:
        print(f"[OK] DnCNN weights already cached: {DNCNN_PATH} ({DNCNN_PATH.stat().st_size:,} bytes)", flush=True)
        return DNCNN_PATH

    def _fetch() -> Path:
        print(f"[1/3] Downloading DnCNN color blind weights from {DNCNN_URL} ...", flush=True)
        tmp_path = DNCNN_PATH.with_suffix(".pth.tmp")
        urllib.request.urlretrieve(DNCNN_URL, tmp_path)
        size = tmp_path.stat().st_size
        if size < DNCNN_MIN_BYTES:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded DnCNN file too small ({size} bytes).")
        tmp_path.replace(DNCNN_PATH)
        print(f"[OK] Saved {DNCNN_PATH} ({size:,} bytes)", flush=True)
        return DNCNN_PATH

    return _with_retries("DnCNN download", _fetch)


def download_depth_model() -> None:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    def _fetch() -> None:
        print(f"[2/3] Prefetching Depth model: {DEPTH_MODEL_ID} ...", flush=True)
        AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID)
        print(f"[OK] Depth model ready: {DEPTH_MODEL_ID}", flush=True)

    _with_retries("Depth-Anything-V2-Small download", _fetch)


def download_siglip_model() -> None:
    from transformers import AutoModel, AutoProcessor

    def _fetch() -> None:
        print(f"[3/3] Prefetching Multilingual Vision-Language model: {SIGLIP_MODEL_ID} ...", flush=True)
        AutoProcessor.from_pretrained(SIGLIP_MODEL_ID)
        AutoModel.from_pretrained(SIGLIP_MODEL_ID)
        print(f"[OK] SigLIP model ready: {SIGLIP_MODEL_ID}", flush=True)

    _with_retries("Multilingual-SigLIP download", _fetch)


def main() -> int:
    download_dncnn()
    download_depth_model()
    download_siglip_model()
    print("\nAll 3 pretrained models downloaded and verified successfully.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
