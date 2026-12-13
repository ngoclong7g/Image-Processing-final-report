"""Step 3: Relative depth estimation (Depth-Anything-V2-Small) and soft-mask portrait bokeh."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from studio.config import DEPTH_MODEL_ID, ModelMissingError, get_device

_DEPTH_CACHE: dict[str, tuple[Any, Any]] = {}


def is_depth_model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(DEPTH_MODEL_ID, "model.safetensors")
        return isinstance(found, str)
    except Exception:  # noqa: BLE001
        return False


def _load_depth_model(device: str) -> tuple[Any, Any]:
    if device in _DEPTH_CACHE:
        return _DEPTH_CACHE[device]
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID, torch_dtype=dtype)
        model.eval()
        model.to(device)
        _DEPTH_CACHE[device] = (processor, model)
        return processor, model
    except Exception as exc:  # noqa: BLE001
        raise ModelMissingError(
            f"Không thể nạp mô hình ước lượng độ sâu '{DEPTH_MODEL_ID}': {exc}",
            code="depth_model_missing",
        ) from exc


@dataclass
class DepthEffectResult:
    effect_image: np.ndarray
    depth_vis: np.ndarray
    soft_mask_vis: np.ndarray
    boundary_vis: np.ndarray
    soft_mask: np.ndarray


def estimate_depth(image: np.ndarray) -> np.ndarray:
    """Estimate relative depth normalized to float32 [0.0, 1.0] (1.0 = nearest foreground)."""
    h, w = image.shape[:2]
    pil_img = Image.fromarray(image, mode="RGB")
    device = get_device()

    def _run_on(dev: str) -> np.ndarray:
        processor, model = _load_depth_model(dev)
        inputs = processor(images=pil_img, return_tensors="pt")
        dtype = torch.float16 if dev == "cuda" else torch.float32
        inputs = {
            k: v.to(device=dev, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            if pred.ndim == 3:
                pred = pred.unsqueeze(1)
            resized = F.interpolate(pred.float(), size=(h, w), mode="bicubic", align_corners=False)
            depth = resized.squeeze().cpu().numpy().astype(np.float32)
        d_min = float(depth.min())
        d_max = float(depth.max())
        if d_max - d_min < 1e-6:
            return np.full((h, w), 0.5, dtype=np.float32)
        return np.clip((depth - d_min) / (d_max - d_min), 0.0, 1.0).astype(np.float32)

    try:
        return _run_on(device)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _run_on("cpu")


def _build_soft_mask(
    depth_map: np.ndarray,
    focus_threshold: float,
    feather_width: float,
    invert_focus: bool,
) -> np.ndarray:
    thresh = float(np.clip(focus_threshold, 0.05, 0.95))
    width = float(np.clip(feather_width, 0.02, 0.50))
    low = thresh - width * 0.5
    raw_alpha = np.clip((depth_map - low) / width, 0.0, 1.0).astype(np.float32)
    if invert_focus:
        raw_alpha = 1.0 - raw_alpha
    # Edge-preserving feather smoothing so transitions stay soft without jagged halos
    refined = cv2.bilateralFilter(raw_alpha, d=9, sigmaColor=0.25, sigmaSpace=9.0)
    refined = cv2.GaussianBlur(refined, (5, 5), sigmaX=1.2)
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def _render_boundary_overlay(
    image: np.ndarray,
    depth_map: np.ndarray,
    soft_mask: np.ndarray,
) -> np.ndarray:
    base = np.clip(image.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
    binary = (soft_mask >= 0.5).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_boundary = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
    fg_boundary = cv2.dilate(fg_boundary, kernel, iterations=1)

    depth_u8 = np.clip(np.round(depth_map * 255.0), 0, 255).astype(np.uint8)
    depth_edges = cv2.Canny(depth_u8, 35, 100)

    # Secondary depth discontinuities in soft violet, primary subject boundary in bright cyan
    base[depth_edges > 0] = (168, 85, 247)
    base[fg_boundary > 0] = (34, 211, 238)
    return base


def _apply_portrait_bokeh(
    image: np.ndarray,
    soft_mask: np.ndarray,
    blur_strength: float,
    bg_desaturate: float,
) -> np.ndarray:
    strength = float(np.clip(blur_strength, 0.0, 40.0))
    desat = float(np.clip(bg_desaturate, 0.0, 0.90))
    if strength <= 0.1 and desat <= 0.001:
        return image.copy()

    img_f = image.astype(np.float32)
    bg_f = img_f.copy()

    if strength > 0.1:
        sigma_mid = max(0.6, strength * 0.30)
        sigma_far = max(1.2, strength * 0.68)
        mid_blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma_mid, sigmaY=sigma_mid)
        far_blur = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma_far, sigmaY=sigma_far)
        # Progressive bokeh: deeper background transitions smoothly from mid_blur -> far_blur
        far_weight = np.clip((0.55 - soft_mask) / 0.55, 0.0, 1.0)[..., None]
        bg_f = mid_blur * (1.0 - far_weight) + far_blur * far_weight

    if desat > 0.001:
        luma = (0.299 * bg_f[..., 0] + 0.587 * bg_f[..., 1] + 0.114 * bg_f[..., 2])[..., None]
        bg_f = bg_f * (1.0 - desat) + luma * desat

    alpha = soft_mask[..., None]
    composited = img_f * alpha + bg_f * (1.0 - alpha)
    return np.clip(np.round(composited), 0, 255).astype(np.uint8)


def apply_depth_effect(
    image: np.ndarray,
    depth_map: np.ndarray,
    blur_strength: float = 15.0,
    focus_threshold: float = 0.50,
    feather_width: float = 0.18,
    invert_focus: bool = False,
    bg_desaturate: float = 0.15,
) -> DepthEffectResult:
    """Generate depth visualization, soft mask, object boundary, and depth-aware portrait image."""
    if depth_map.shape[:2] != image.shape[:2]:
        depth_map = cv2.resize(depth_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

    depth_norm = np.clip(depth_map.astype(np.float32), 0.0, 1.0)
    soft_mask = _build_soft_mask(
        depth_norm,
        focus_threshold=focus_threshold,
        feather_width=feather_width,
        invert_focus=invert_focus,
    )

    depth_u8 = np.clip(np.round(depth_norm * 255.0), 0, 255).astype(np.uint8)
    depth_vis = cv2.cvtColor(cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    mask_u8 = np.clip(np.round(soft_mask * 255.0), 0, 255).astype(np.uint8)
    soft_mask_vis = np.stack([mask_u8, mask_u8, mask_u8], axis=-1)

    boundary_vis = _render_boundary_overlay(image, depth_norm, soft_mask)
    effect_image = _apply_portrait_bokeh(
        image,
        soft_mask=soft_mask,
        blur_strength=blur_strength,
        bg_desaturate=bg_desaturate,
    )

    return DepthEffectResult(
        effect_image=effect_image,
        depth_vis=depth_vis,
        soft_mask_vis=soft_mask_vis,
        boundary_vis=boundary_vis,
        soft_mask=soft_mask,
    )
