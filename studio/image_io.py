"""RGB uint8 image decoding, encoding, safe resizing, and ROI helpers."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from studio.config import InputValidationError, MAX_UPLOAD_BYTES, MAX_WORKING_DIM


def resize_max_dim(img: np.ndarray, max_dim: int = MAX_WORKING_DIM) -> np.ndarray:
    """Proportionally downscale an RGB uint8 image if either edge exceeds max_dim."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def decode_image_bytes(
    raw: bytes,
    *,
    filename: str = "upload",
    max_dim: int = MAX_WORKING_DIM,
) -> np.ndarray:
    """Decode raw uploaded bytes into an EXIF-oriented RGB uint8 numpy array."""
    if not raw:
        raise InputValidationError(
            f"Tệp '{filename}' rỗng, không có dữ liệu ảnh.",
            code="empty_file",
        )
    if len(raw) > MAX_UPLOAD_BYTES:
        mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise InputValidationError(
            f"Tệp '{filename}' vượt quá giới hạn {mb} MB.",
            code="file_too_large",
        )
    try:
        with Image.open(io.BytesIO(raw)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb = pil_img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputValidationError(
            f"Không thể đọc tệp ảnh '{filename}'. Hãy dùng định dạng PNG, JPG hoặc WEBP hợp lệ.",
            code="invalid_image",
        ) from exc

    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
        raise InputValidationError(
            f"Ảnh '{filename}' có kích thước không hợp lệ ({arr.shape}). Tối thiểu 16x16 pixel.",
            code="invalid_dimensions",
        )
    return resize_max_dim(arr, max_dim=max_dim)


def load_rgb_image(path: Path, max_dim: int | None = None) -> np.ndarray:
    """Load an image file from disk as an RGB uint8 array."""
    if not path.exists():
        raise InputValidationError(f"Không tìm thấy tệp ảnh: {path.name}", code="file_not_found")
    raw = path.read_bytes()
    return decode_image_bytes(
        raw,
        filename=path.name,
        max_dim=max_dim if max_dim is not None else 10_000,
    )


def save_rgb_image(img: np.ndarray, path: Path) -> Path:
    """Persist an RGB uint8 numpy array to PNG on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(img, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        pil_img = Image.fromarray(arr, mode="L")
    else:
        pil_img = Image.fromarray(arr, mode="RGB")
    pil_img.save(path, format="PNG")
    return path


def clamp_roi(
    shape: tuple[int, ...],
    x: int,
    y: int,
    w: int,
    h: int,
    min_size: int = 24,
) -> tuple[int, int, int, int]:
    """Clamp ROI (x, y, w, h) strictly within image bounds (H, W)."""
    img_h, img_w = int(shape[0]), int(shape[1])
    w = max(min(min_size, img_w), min(int(w), img_w))
    h = max(min(min_size, img_h), min(int(h), img_h))
    x = max(0, min(int(x), img_w - w))
    y = max(0, min(int(y), img_h - h))
    return (x, y, w, h)


def crop_roi(img: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """Crop ROI (x, y, w, h) safely from an image."""
    x, y, w, h = clamp_roi(img.shape, *roi)
    return img[y : y + h, x : x + w].copy()
