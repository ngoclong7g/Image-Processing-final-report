"""Unit tests for Step 1: multi-view alignment, stitching, and rejection gates."""

from __future__ import annotations

import numpy as np
import pytest

from studio.alignment import AlignmentResult, align_and_stitch
from studio.config import InputValidationError


def test_align_three_overlapping_views_accepted(astronaut_views: list[np.ndarray]) -> None:
    result = align_and_stitch(astronaut_views, detector="sift")

    assert isinstance(result, AlignmentResult)
    assert result.status == "accepted"
    assert result.reference_index == 1
    assert result.merged_image is not None
    assert result.merged_image.ndim == 3 and result.merged_image.shape[2] == 3
    assert result.merged_image.dtype == np.uint8
    assert result.merged_image.shape[1] >= astronaut_views[1].shape[1]
    assert result.stats["inliers"] >= 10
    assert result.stats["overlap_ratio"] >= 0.12

    for key in ("raw_matches", "filtered_matches", "inliers", "warp_overlay", "valid_mask"):
        assert key in result.visuals, f"Missing visualization: {key}"
        vis = result.visuals[key]
        assert vis.ndim == 3 and vis.shape[2] == 3 and vis.dtype == np.uint8
        assert vis.shape[0] > 0 and vis.shape[1] > 0


def test_align_two_overlapping_views_accepted(coffee_views: list[np.ndarray]) -> None:
    result = align_and_stitch(coffee_views, detector="sift")

    assert result.status == "accepted"
    assert result.reference_index == 0
    assert result.merged_image is not None
    assert result.merged_image.shape[1] >= coffee_views[0].shape[1]


def test_align_unrelated_scenes_rejected_with_reference_fallback(
    unrelated_views: list[np.ndarray],
) -> None:
    result = align_and_stitch(unrelated_views, detector="sift")

    assert result.status == "rejected"
    assert result.merged_image is None
    assert result.reason and len(result.reason) > 10
    assert np.array_equal(result.reference_image, unrelated_views[0])
    # Diagnostic match visualizations must still exist to explain failure
    assert "raw_matches" in result.visuals
    assert "filtered_matches" in result.visuals


def test_single_image_passthrough(astronaut_views: list[np.ndarray]) -> None:
    single = astronaut_views[1]
    result = align_and_stitch([single])

    assert result.status == "single_passthrough"
    assert result.reference_index == 0
    assert result.merged_image is not None
    assert np.array_equal(result.merged_image, single)


def test_invalid_image_count_raises() -> None:
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(InputValidationError):
        align_and_stitch([])
    with pytest.raises(InputValidationError):
        align_and_stitch([dummy, dummy, dummy, dummy])
