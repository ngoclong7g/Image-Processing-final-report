"""Unit and integration tests for Step 2: Classical vs. DnCNN denoising restoration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from studio.alignment import align_and_stitch
from studio.config import DNCNN_WEIGHTS_PATH
from studio.image_io import load_rgb_image
from studio.restoration import DnCNN, RestorationResult, restore_image


def test_dncnn_loads_pretrained_weights_strict() -> None:
    assert DNCNN_WEIGHTS_PATH.exists(), "Run scripts/download_models.py before testing DnCNN."
    model = DnCNN(in_nc=3, out_nc=3, nc=64, nb=20)
    state = torch.load(DNCNN_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == x.shape


def test_restore_noisy_image_with_clean_gt_improves_psnr(samples_dir: Path) -> None:
    noisy = load_rgb_image(samples_dir / "rocket_single" / "view_1.png")
    clean = load_rgb_image(samples_dir / "rocket_single" / "clean_gt.png")

    result = restore_image(noisy, clean_gt=clean, baseline_method="nlm", baseline_strength=10.0)

    assert isinstance(result, RestorationResult)
    assert result.baseline_image.shape == noisy.shape
    assert result.deep_image.shape == noisy.shape
    assert result.metrics is not None
    assert result.error_maps is not None

    # Pretrained Color Blind DnCNN must measurably beat raw noisy PSNR
    assert result.metrics["deep"]["psnr"] > result.metrics["degraded"]["psnr"] + 2.0
    assert result.metrics["baseline"]["psnr"] > result.metrics["degraded"]["psnr"]
    assert result.metrics["deep"]["ssim"] > result.metrics["degraded"]["ssim"]

    for key in ("degraded_err", "baseline_err", "deep_err"):
        assert key in result.error_maps
        assert result.error_maps[key].shape == noisy.shape

    # Synchronized ROI crops must have identical shape across all methods
    c_deg = result.crops["degraded_crop"]
    c_base = result.crops["baseline_crop"]
    c_deep = result.crops["deep_crop"]
    c_clean = result.crops["clean_crop"]
    assert c_deg.shape == c_base.shape == c_deep.shape == c_clean.shape


def test_restore_without_clean_gt_returns_no_metrics_and_valid_crops(samples_dir: Path) -> None:
    noisy = load_rgb_image(samples_dir / "cat_single" / "view_1.png")
    result = restore_image(noisy, clean_gt=None, baseline_method="bilateral", roi=(100, 80, 120, 120))

    assert result.metrics is None
    assert result.error_maps is None
    assert result.roi == (100, 80, 120, 120)
    assert result.crops["degraded_crop"].shape == (120, 120, 3)
    assert result.crops["baseline_crop"].shape == (120, 120, 3)
    assert result.crops["deep_crop"].shape == (120, 120, 3)


def test_restore_handles_mismatched_shape_clean_gt_after_stitching(
    astronaut_views: list[np.ndarray],
    samples_dir: Path,
) -> None:
    aligned = align_and_stitch(astronaut_views)
    assert aligned.status == "accepted" and aligned.merged_image is not None
    full_clean_gt = load_rgb_image(samples_dir / "astronaut_3view" / "clean_gt.png")

    result = restore_image(aligned.merged_image, clean_gt=full_clean_gt)

    assert result.deep_image.shape == aligned.merged_image.shape
    assert result.metrics is not None
    assert result.error_maps is not None
    assert result.metrics["deep"]["psnr"] > result.metrics["degraded"]["psnr"]
