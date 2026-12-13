"""Shared fixtures for Studio unit and integration tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from studio.config import SAMPLES_DIR
from studio.image_io import load_rgb_image


class FakeEmbedder:
    """Fast deterministic test double implementing EmbedderProtocol for isolated archive tests."""

    model_id = "fake-dual-encoder-v1"
    supported_languages = ["Tiếng Việt (vi)", "English (en)"]

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        # Derive a deterministic 16-d unit vector from coarse spatial color signature
        small = image[:: max(1, image.shape[0] // 4), :: max(1, image.shape[1] // 4), :].astype(np.float32)
        mean_rgb = small.mean(axis=(0, 1))
        std_rgb = small.std(axis=(0, 1))
        vec = np.zeros(16, dtype=np.float32)
        vec[:3] = mean_rgb / 255.0
        vec[3:6] = std_rgb / 128.0
        h = hashlib.sha256(image.tobytes()[:4096]).digest()
        for i in range(10):
            vec[6 + i] = (h[i] / 255.0) - 0.5
        norm = float(np.linalg.norm(vec)) + 1e-8
        return vec / norm

    def encode_text(self, query: str) -> np.ndarray:
        h = hashlib.sha256(query.strip().lower().encode("utf-8")).digest()
        vec = np.array([(b / 255.0) - 0.5 for b in h[:16]], dtype=np.float32)
        norm = float(np.linalg.norm(vec)) + 1e-8
        return vec / norm


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    assert (SAMPLES_DIR / "manifest.json").exists(), "Run scripts/generate_samples.py before tests."
    return SAMPLES_DIR


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture(scope="session")
def astronaut_views(samples_dir: Path) -> list[np.ndarray]:
    return [load_rgb_image(samples_dir / "astronaut_3view" / f"view_{i}.png") for i in (1, 2, 3)]


@pytest.fixture(scope="session")
def coffee_views(samples_dir: Path) -> list[np.ndarray]:
    return [load_rgb_image(samples_dir / "coffee_2view" / f"view_{i}.png") for i in (1, 2)]


@pytest.fixture(scope="session")
def unrelated_views(samples_dir: Path) -> list[np.ndarray]:
    return [load_rgb_image(samples_dir / "error_different_scenes" / f"view_{i}.png") for i in (1, 2)]
