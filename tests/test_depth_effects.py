"""Tests for Step 3: Depth-Anything-V2 relative depth estimation & portrait bokeh."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from studio.depth_effects import DepthEffectResult, apply_depth_effect, estimate_depth
from studio.image_io import load_rgb_image


def test_estimate_depth_normalized_range(samples_dir: Path) -> None:
    img = load_rgb_image(samples_dir / "astronaut_3view" / "clean_gt.png")
    depth = estimate_depth(img)

    assert depth.shape == img.shape[:2]
    assert depth.dtype == np.float32
    assert float(depth.min()) >= 0.0
    assert float(depth.max()) <= 1.0
    assert float(depth.std()) > 0.05


def test_apply_depth_effect_produces_soft_mask_boundaries_and_variable_blur(
    samples_dir: Path,
) -> None:
    img = load_rgb_image(samples_dir / "astronaut_3view" / "clean_gt.png")
    depth = estimate_depth(img)

    res_zero = apply_depth_effect(
        img,
        depth,
        blur_strength=0.0,
        focus_threshold=0.50,
        feather_width=0.18,
        bg_desaturate=0.0,
    )
    res_strong = apply_depth_effect(
        img,
        depth,
        blur_strength=24.0,
        focus_threshold=0.50,
        feather_width=0.18,
        bg_desaturate=0.20,
    )

    assert isinstance(res_strong, DepthEffectResult)
    for arr in (
        res_strong.effect_image,
        res_strong.depth_vis,
        res_strong.soft_mask_vis,
        res_strong.boundary_vis,
    ):
        assert arr.shape == img.shape
        assert arr.dtype == np.uint8

    # Soft mask must have smooth transition zone values between 0.05 and 0.95
    mid_pixels = np.sum((res_strong.soft_mask > 0.05) & (res_strong.soft_mask < 0.95))
    assert mid_pixels > 50, "Soft mask lacks feathered transition pixels."

    # Zero blur + zero desat should closely match original image
    assert np.mean(np.abs(res_zero.effect_image.astype(np.float32) - img.astype(np.float32))) < 1.0

    # Strong blur should reduce high-frequency detail in background while keeping foreground sharp
    fg_region = res_strong.soft_mask > 0.95
    bg_region = res_strong.soft_mask < 0.05
    assert np.any(fg_region) and np.any(bg_region)

    fg_diff = np.mean(
        np.abs(res_strong.effect_image[fg_region].astype(np.float32) - img[fg_region].astype(np.float32))
    )
    bg_diff = np.mean(
        np.abs(res_strong.effect_image[bg_region].astype(np.float32) - img[bg_region].astype(np.float32))
    )
    assert fg_diff < 5.0
    assert bg_diff > fg_diff + 2.0

    # Laplacian variance on background drops when blurred
    orig_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur_gray = cv2.cvtColor(res_strong.effect_image, cv2.COLOR_RGB2GRAY)
    lap_orig = cv2.Laplacian(orig_gray, cv2.CV_64F)[bg_region].var()
    lap_blur = cv2.Laplacian(blur_gray, cv2.CV_64F)[bg_region].var()
    assert lap_blur < lap_orig * 0.7
