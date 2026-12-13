"""Tests for Step 4: Unified Multilingual-SigLIP semantic archive, search, export & rebuild."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from studio.config import InputValidationError
from studio.image_io import load_rgb_image
from studio.semantic_archive import SemanticArchive, SiglipEmbedder


def test_archive_defaults_to_restored_index_and_saves_both_images(
    tmp_path: Path,
    fake_embedder,
) -> None:
    archive = SemanticArchive(tmp_path / "archive", embedder=fake_embedder)
    restored = np.full((64, 64, 3), 200, dtype=np.uint8)
    effect = np.full((64, 64, 3), 40, dtype=np.uint8)

    item = archive.add_item(
        restored_img=restored,
        depth_effect_img=effect,
        title="Test Scene",
        metadata={"note": "unit"},
    )

    assert item.index_source == "restored"
    item_dir = tmp_path / "archive" / "items" / item.item_id
    assert (item_dir / "restored.png").exists()
    assert (item_dir / "depth_effect.png").exists()
    assert (item_dir / "meta.json").exists()
    assert (tmp_path / "archive" / "index.npz").exists()


def test_empty_query_raises_validation_error(tmp_path: Path, fake_embedder) -> None:
    archive = SemanticArchive(tmp_path / "archive", embedder=fake_embedder)
    with pytest.raises(InputValidationError):
        archive.search("")
    with pytest.raises(InputValidationError):
        archive.search("   \n\t  ")


def test_import_zip_rejects_zip_slip_traversal(tmp_path: Path, fake_embedder) -> None:
    archive = SemanticArchive(tmp_path / "archive", embedder=fake_embedder)
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escaped.txt", "malicious")

    with pytest.raises(InputValidationError):
        archive.import_zip(evil_zip)
    assert not (tmp_path / "escaped.txt").exists()


def test_real_siglip_multilingual_search_and_cold_rebuild(
    tmp_path: Path,
    samples_dir: Path,
) -> None:
    embedder = SiglipEmbedder()
    archive_dir = tmp_path / "live_archive"
    archive = SemanticArchive(archive_dir, embedder=embedder)

    scenes = [
        ("astronaut", load_rgb_image(samples_dir / "astronaut_3view" / "clean_gt.png")),
        ("coffee", load_rgb_image(samples_dir / "coffee_2view" / "clean_gt.png")),
        ("rocket", load_rgb_image(samples_dir / "rocket_single" / "clean_gt.png")),
        ("cat", load_rgb_image(samples_dir / "cat_single" / "clean_gt.png")),
    ]
    for title, img in scenes:
        # Distinct dummy effect image (darkened) to confirm restored.png is kept separate
        effect = (img.astype(np.float32) * 0.7).astype(np.uint8)
        archive.add_item(restored_img=img, depth_effect_img=effect, title=title, metadata={"scene": title})

    # Test both Vietnamese and English queries using the SAME unified SiglipModel
    vi_cat = archive.search("chú mèo lông màu cam")
    en_cat = archive.search("close-up photo of an orange cat")
    vi_coffee = archive.search("tách cà phê đặt trên đĩa")
    en_rocket = archive.search("a rocket standing on a launchpad at night")
    vi_astro = archive.search("nữ phi hành gia mặc đồ bảo hộ màu cam")

    assert vi_cat[0].item.title == "cat"
    assert en_cat[0].item.title == "cat"
    assert vi_coffee[0].item.title == "coffee"
    assert en_rocket[0].item.title == "rocket"
    assert vi_astro[0].item.title == "astronaut"

    # Export portable ZIP, simulate cold restart with missing index.npz, import & rebuild
    bundle = tmp_path / "collection_export.zip"
    archive.export_zip(bundle)
    assert bundle.exists() and bundle.stat().st_size > 1000

    restarted_dir = tmp_path / "restarted_archive"
    restarted = SemanticArchive(restarted_dir, embedder=embedder)
    imported_count = restarted.import_zip(bundle, rebuild=True)
    assert imported_count == 4

    # Delete index.npz to prove cold-restart rebuild works from disk alone
    (restarted_dir / "index.npz").unlink()
    rebuilt_count = restarted.rebuild_index()
    assert rebuilt_count == 4

    vi_cat_after = restarted.search("chú mèo lông màu cam")
    assert vi_cat_after[0].item.title == "cat"
    assert abs(vi_cat_after[0].cosine_similarity - vi_cat[0].cosine_similarity) < 1e-4
