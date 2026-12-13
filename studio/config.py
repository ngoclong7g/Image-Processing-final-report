"""Central paths, device selection, limits, and typed errors for the Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLES_DIR = DATA_DIR / "samples"
ARCHIVE_DIR = DATA_DIR / "archive"
SESSIONS_DIR = DATA_DIR / "sessions"
MODELS_CACHE_DIR = PROJECT_ROOT / "models_cache"
STATIC_DIR = PROJECT_ROOT / "static"

DNCNN_WEIGHTS_PATH = MODELS_CACHE_DIR / "dncnn_color_blind.pth"
DNCNN_MIN_BYTES = 2_500_000
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
SIGLIP_MODEL_ID = "google/siglip-base-patch16-256-multilingual"

SUPPORTED_QUERY_LANGUAGES = [
    "Tiếng Việt (vi)",
    "English (en)",
]

MAX_WORKING_DIM = 1280
MAX_CANVAS_DIM = 4096
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per file


class StudioError(Exception):
    """Structured error surfaced cleanly to the Web UI and API clients."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "studio_error",
        hint: str = "",
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.hint = hint
        self.status_code = status_code

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": self.code,
            "message": self.message,
        }
        if self.hint:
            payload["hint"] = self.hint
        return payload


class InputValidationError(StudioError):
    """Raised when user inputs (files, count, ROI, empty query) fail validation."""

    def __init__(self, message: str, *, code: str = "invalid_input", hint: str = "") -> None:
        super().__init__(message, code=code, hint=hint, status_code=422)


class ModelMissingError(StudioError):
    """Raised when required pretrained model weights are missing or unloadable."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "model_missing",
        hint: str = "Chạy lệnh: python scripts/download_models.py để tải đầy đủ trọng số mô hình.",
    ) -> None:
        super().__init__(message, code=code, hint=hint, status_code=503)


def get_device() -> str:
    """Return 'cuda' when a usable CUDA GPU is available, else 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_device_info() -> dict[str, Any]:
    """Return human-readable compute hardware details for the Studio status bar."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "name": props.name,
            "vram_mb": int(props.total_memory // (1024 * 1024)),
            "torch_version": torch.__version__,
        }
    return {
        "device": "cpu",
        "name": "CPU (Fallback)",
        "vram_mb": 0,
        "torch_version": torch.__version__,
    }


def ensure_runtime_dirs() -> None:
    """Create persistent runtime folders safely on startup."""
    for folder in (DATA_DIR, SAMPLES_DIR, ARCHIVE_DIR, SESSIONS_DIR, MODELS_CACHE_DIR):
        folder.mkdir(parents=True, exist_ok=True)
