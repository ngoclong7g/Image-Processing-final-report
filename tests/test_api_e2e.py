"""End-to-end FastAPI TestClient verification covering all 4 pipeline steps & error flows."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from studio import app as app_module
from studio.semantic_archive import SemanticArchive


def _make_client(tmp_path: Path, monkeypatch) -> TestClient:
    """Isolate session and archive directories into tmp_path for clean repeatable E2E tests."""
    sessions_dir = tmp_path / "sessions"
    archive_dir = tmp_path / "archive"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(app_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(app_module, "ARCHIVE_DIR", archive_dir)
    monkeypatch.setattr(app_module, "_ARCHIVE", SemanticArchive(archive_dir))
    app_module._SESSIONS.clear()
    return TestClient(app_module.app)


def test_full_four_step_pipeline_and_archive_rebuild(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)

    # Status check
    st = client.get("/api/status")
    assert st.status_code == 200
    status_data = st.json()
    assert "Tiếng Việt (vi)" in status_data["supported_languages"]
    assert "English (en)" in status_data["supported_languages"]
    assert len(status_data["samples"]) >= 5

    # Step 1: Start from built-in 3-view astronaut sample
    r1 = client.post("/api/session/start", data={"sample_id": "astronaut_3view", "detector": "sift"})
    assert r1.status_code == 200, r1.text
    s1 = r1.json()
    session_id = s1["session_id"]
    assert s1["status"] == "accepted"
    assert s1["visuals"]["raw_matches"]
    assert s1["visuals"]["filtered_matches"]
    assert s1["visuals"]["inliers"]
    assert s1["visuals"]["warp_overlay"]
    assert s1["visuals"]["valid_mask"]
    assert s1["merged_image_url"]

    # Step 2: Restore (Denoising Classical NLM vs DnCNN) + ROI re-crop
    r2 = client.post(
        f"/api/session/{session_id}/restore",
        json={"baseline_method": "nlm", "baseline_strength": 10.0},
    )
    assert r2.status_code == 200, r2.text
    s2 = r2.json()
    assert s2["metrics"] is not None
    assert s2["metrics"]["deep"]["psnr"] > s2["metrics"]["degraded"]["psnr"]
    assert s2["error_maps"]["deep_err"]
    assert s2["crops"]["deep_crop"]

    r2_roi = client.post(
        f"/api/session/{session_id}/roi",
        json={"x": 80, "y": 80, "w": 120, "h": 120},
    )
    assert r2_roi.status_code == 200, r2_roi.text
    assert r2_roi.json()["roi"] == [80, 80, 120, 120]

    # Step 3: Depth-Aware Portrait Bokeh
    r3 = client.post(
        f"/api/session/{session_id}/depth",
        json={
            "source": "deep",
            "blur_strength": 18.0,
            "focus_threshold": 0.50,
            "feather_width": 0.18,
            "bg_desaturate": 0.15,
        },
    )
    assert r3.status_code == 200, r3.text
    s3 = r3.json()
    assert s3["restored_url"]
    assert s3["depth_effect_url"]
    assert s3["depth_vis_url"]
    assert s3["soft_mask_vis_url"]
    assert s3["boundary_vis_url"]

    # Export current 4-step session bundle ZIP
    exp_sess = client.get(f"/api/session/{session_id}/export")
    assert exp_sess.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp_sess.content), "r") as zf:
        names = set(zf.namelist())
        assert "report.json" in names
        assert "step2_restored.png" in names
        assert "step3_depth_effect.png" in names

    # Step 4: Archive current scene + seed additional scenes for multi-scene discrimination
    r4_add = client.post(
        "/api/archive/add",
        json={"session_id": session_id, "title": "Nữ phi hành gia (3 góc chụp)", "index_source": "restored"},
    )
    assert r4_add.status_code == 200, r4_add.text
    assert r4_add.json()["item"]["index_source"] == "restored"

    r4_seed = client.post("/api/archive/seed-samples")
    assert r4_seed.status_code == 200, r4_seed.text

    # Vietnamese & English search queries
    q_vi = client.post("/api/archive/search", json={"query": "chú mèo lông màu cam", "top_k": 5})
    assert q_vi.status_code == 200, q_vi.text
    hits_vi = q_vi.json()["results"]
    assert len(hits_vi) >= 2
    assert "mèo" in hits_vi[0]["item"]["title"].lower() or "cat" in hits_vi[0]["item"]["title"].lower()

    q_en = client.post("/api/archive/search", json={"query": "portrait of an astronaut in an orange suit", "top_k": 5})
    assert q_en.status_code == 200, q_en.text
    hits_en = q_en.json()["results"]
    assert "phi hành gia" in hits_en[0]["item"]["title"].lower() or "astronaut" in hits_en[0]["item"]["title"].lower()

    # Archive ZIP export + rebuild after restart
    exp_arch = client.get("/api/archive/export")
    assert exp_arch.status_code == 200
    assert len(exp_arch.content) > 1000

    rebuilt = client.post("/api/archive/rebuild")
    assert rebuilt.status_code == 200
    assert rebuilt.json()["indexed_count"] >= 4


def test_error_scenarios_and_reference_recovery(tmp_path: Path, monkeypatch) -> None:
    client = _make_client(tmp_path, monkeypatch)

    # Error 1: Unrelated scenes rejected in Step 1 -> recover using reference image
    r1 = client.post("/api/session/start", data={"sample_id": "error_different_scenes"})
    assert r1.status_code == 200, r1.text
    s1 = r1.json()
    assert s1["status"] == "rejected"
    assert s1["merged_image_url"] is None
    assert s1["reason"]
    session_id = s1["session_id"]

    # Recover with reference image and complete Step 2
    rec = client.post(f"/api/session/{session_id}/use-reference")
    assert rec.status_code == 200, rec.text
    assert rec.json()["ready_for_restore"] is True

    r2 = client.post(f"/api/session/{session_id}/restore", json={"baseline_method": "nlm"})
    assert r2.status_code == 200, r2.text

    # Error 2: Empty search query -> HTTP 422 with clear Vietnamese guidance
    empty_q = client.post("/api/archive/search", json={"query": "   "})
    assert empty_q.status_code == 422
    assert empty_q.json()["message"]

    # Error 3: Uploading > 3 images -> HTTP 422
    png_bytes = (Path(app_module.SAMPLES_DIR) / "rocket_single" / "view_1.png").read_bytes()
    files = [("files", (f"img_{i}.png", png_bytes, "image/png")) for i in range(4)]
    too_many = client.post("/api/session/start", files=files)
    assert too_many.status_code == 422
    assert too_many.json()["message"]
