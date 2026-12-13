"""FastAPI backend serving the 4-stage Computer Vision Studio API and Web UI."""

from __future__ import annotations

import io
import json
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from studio.alignment import AlignmentResult, align_and_stitch
from studio.config import (
    ARCHIVE_DIR,
    DEPTH_MODEL_ID,
    InputValidationError,
    MAX_UPLOAD_BYTES,
    SAMPLES_DIR,
    SESSIONS_DIR,
    SIGLIP_MODEL_ID,
    STATIC_DIR,
    SUPPORTED_QUERY_LANGUAGES,
    StudioError,
    ensure_runtime_dirs,
    get_device_info,
)
from studio.depth_effects import apply_depth_effect, estimate_depth, is_depth_model_cached
from studio.image_io import decode_image_bytes, load_rgb_image, save_rgb_image
from studio.restoration import build_roi_crops, is_dncnn_available, restore_image
from studio.semantic_archive import ArchiveItem, SemanticArchive, is_siglip_cached

ensure_runtime_dirs()

app = FastAPI(
    title="Intelligent Media Restoration & Semantic Archiving Studio",
    version="1.0.0",
)


@dataclass
class SessionState:
    session_id: str
    session_dir: Path
    source_label: str
    input_images: list[np.ndarray]
    clean_gt_image: np.ndarray | None = None
    alignment: AlignmentResult | None = None
    step2_input_image: np.ndarray | None = None
    used_reference_fallback: bool = False
    # Step 2 artifacts
    degraded_image: np.ndarray | None = None
    baseline_image: np.ndarray | None = None
    deep_image: np.ndarray | None = None
    clean_aligned_image: np.ndarray | None = None
    roi: tuple[int, int, int, int] | None = None
    restoration_metrics: dict[str, Any] | None = None
    gt_alignment_note: str = ""
    baseline_method: str = "nlm"
    # Step 3 artifacts
    selected_restored_source: str = "deep"
    restored_selected_image: np.ndarray | None = None
    depth_maps: dict[str, np.ndarray] = field(default_factory=dict)
    depth_effect_image: np.ndarray | None = None
    depth_params: dict[str, Any] = field(default_factory=dict)


_SESSIONS: dict[str, SessionState] = {}
_ARCHIVE: SemanticArchive = SemanticArchive(ARCHIVE_DIR)


@app.exception_handler(StudioError)
async def _studio_error_handler(_request: Request, exc: StudioError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


def _load_samples_manifest() -> list[dict[str, Any]]:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return list(data.get("samples", []))
    except (OSError, ValueError):
        return []


def _get_session(session_id: str) -> SessionState:
    sess = _SESSIONS.get(session_id)
    if sess is None:
        raise InputValidationError(
            f"Không tìm thấy phiên làm việc '{session_id}'. Hãy tải ảnh hoặc chọn bộ mẫu để bắt đầu lại.",
            code="session_not_found",
        )
    return sess


def _session_url(session_id: str, filename: str, bust: bool = False) -> str:
    base = f"/media/sessions/{session_id}/{filename}"
    return f"{base}?v={int(time.time() * 1000)}" if bust else base


def _serialize_archive_item(item: ArchiveItem) -> dict[str, Any]:
    data = item.to_dict()
    data["restored_url"] = f"/media/archive/{item.item_id}/{item.restored_rel}"
    data["depth_effect_url"] = f"/media/archive/{item.item_id}/{item.depth_effect_rel}"
    return data


class RestoreRequest(BaseModel):
    baseline_method: str = "nlm"
    baseline_strength: float = Field(default=10.0, ge=1.0, le=35.0)
    synthetic_noise_sigma: float = Field(default=0.0, ge=0.0, le=60.0)
    roi: list[int] | None = None


class RoiRequest(BaseModel):
    x: int
    y: int
    w: int = Field(default=140, ge=24, le=800)
    h: int = Field(default=140, ge=24, le=800)


class DepthRequest(BaseModel):
    source: str = "deep"  # "deep" | "baseline"
    blur_strength: float = Field(default=16.0, ge=0.0, le=40.0)
    focus_threshold: float = Field(default=0.50, ge=0.05, le=0.95)
    feather_width: float = Field(default=0.18, ge=0.02, le=0.50)
    invert_focus: bool = False
    bg_desaturate: float = Field(default=0.15, ge=0.0, le=0.90)


class ArchiveAddRequest(BaseModel):
    session_id: str
    title: str = ""
    note: str = ""
    index_source: str = "restored"


class SearchRequest(BaseModel):
    query: str = ""
    top_k: int = Field(default=10, ge=1, le=50)


# ---------------------------------------------------------------------------
# Static Frontend & Media Serving
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise StudioError("Không tìm thấy giao diện web static/index.html.", status_code=500)
    return FileResponse(index_path, headers={"Cache-Control": "no-store"})


@app.get("/static/{filename}")
async def serve_static(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise InputValidationError("Đường dẫn tệp tĩnh không hợp lệ.")
    path = (STATIC_DIR / filename).resolve()
    if not path.exists() or path.parent != STATIC_DIR.resolve():
        raise InputValidationError("Không tìm thấy tài nguyên giao diện.", code="not_found")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.get("/media/sessions/{session_id}/{filename}")
async def serve_session_media(session_id: str, filename: str) -> FileResponse:
    if any(bad in session_id or bad in filename for bad in ("/", "\\", "..")):
        raise InputValidationError("Đường dẫn media không hợp lệ.")
    target = (SESSIONS_DIR / session_id / filename).resolve()
    root = SESSIONS_DIR.resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise InputValidationError("Đường dẫn media bị từ chối.") from exc
    if not target.exists():
        raise InputValidationError("Ảnh phiên làm việc không tồn tại.", code="media_not_found")
    return FileResponse(target, headers={"Cache-Control": "no-store"})


@app.get("/media/archive/{item_id}/{filename}")
async def serve_archive_media(item_id: str, filename: str) -> FileResponse:
    if filename not in ("restored.png", "depth_effect.png") or any(bad in item_id for bad in ("/", "\\", "..")):
        raise InputValidationError("Đường dẫn ảnh lưu trữ không hợp lệ.")
    target = (ARCHIVE_DIR / "items" / item_id / filename).resolve()
    root = ARCHIVE_DIR.resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise InputValidationError("Đường dẫn ảnh lưu trữ bị từ chối.") from exc
    if not target.exists():
        raise InputValidationError("Không tìm thấy ảnh trong kho lưu trữ.", code="archive_media_not_found")
    return FileResponse(target, headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Status & Step 1: Alignment
# ---------------------------------------------------------------------------

@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return {
        "device": get_device_info(),
        "models": {
            "dncnn": is_dncnn_available(),
            "depth_anything": is_depth_model_cached(),
            "siglip_multilingual": is_siglip_cached(),
        },
        "model_ids": {
            "restoration_baseline": "OpenCV Non-Local Means / Bilateral Filter",
            "restoration_deep": "DnCNN Color Blind (20 layers, cszn/KAIR)",
            "depth": DEPTH_MODEL_ID,
            "semantic": SIGLIP_MODEL_ID,
        },
        "supported_languages": list(SUPPORTED_QUERY_LANGUAGES),
        "archive_count": _ARCHIVE.count(),
        "archive_indexed": _ARCHIVE.has_valid_index(),
        "samples": _load_samples_manifest(),
    }


@app.post("/api/session/start")
async def api_session_start(
    sample_id: str | None = Form(None),
    detector: str = Form("sift"),
    ratio_thresh: float = Form(0.75),
    ransac_thresh: float = Form(4.0),
    files: list[UploadFile] | None = File(None),
    clean_gt: UploadFile | None = File(None),
) -> dict[str, Any]:
    images: list[np.ndarray] = []
    gt_img: np.ndarray | None = None
    source_label = "Ảnh người dùng tải lên"

    if sample_id and sample_id.strip():
        samples = {s["id"]: s for s in _load_samples_manifest()}
        sample = samples.get(sample_id.strip())
        if sample is None:
            raise InputValidationError(
                f"Không tìm thấy bộ ảnh mẫu '{sample_id}'.",
                code="unknown_sample",
            )
        source_label = str(sample["title"])
        for rel_view in sample["views"]:
            images.append(load_rgb_image(SAMPLES_DIR / rel_view))
        if sample.get("clean_gt"):
            gt_img = load_rgb_image(SAMPLES_DIR / sample["clean_gt"])
    else:
        valid_uploads = [f for f in (files or []) if f is not None and (f.filename or "").strip()]
        if len(valid_uploads) < 1 or len(valid_uploads) > 3:
            raise InputValidationError(
                f"Vui lòng tải lên từ 1 đến 3 ảnh cho mỗi cảnh (nhận được {len(valid_uploads)} ảnh).",
                code="invalid_image_count",
            )
        for uf in valid_uploads:
            raw = await uf.read()
            images.append(decode_image_bytes(raw, filename=uf.filename or "image"))
        if clean_gt is not None and (clean_gt.filename or "").strip():
            gt_raw = await clean_gt.read()
            if gt_raw:
                gt_img = decode_image_bytes(gt_raw, filename=clean_gt.filename or "clean_gt")

    ratio = float(np.clip(ratio_thresh, 0.4, 0.95))
    ransac = float(np.clip(ransac_thresh, 1.0, 15.0))
    alignment = align_and_stitch(images, detector=detector, ratio_thresh=ratio, ransac_thresh=ransac)

    session_id = uuid.uuid4().hex[:12]
    session_dir = SESSIONS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    input_urls: list[str] = []
    for idx, img in enumerate(images):
        fname = f"step1_input_{idx + 1}.png"
        save_rgb_image(img, session_dir / fname)
        input_urls.append(_session_url(session_id, fname))

    save_rgb_image(alignment.reference_image, session_dir / "step1_reference.png")
    ref_url = _session_url(session_id, "step1_reference.png")

    merged_url: str | None = None
    if alignment.merged_image is not None:
        save_rgb_image(alignment.merged_image, session_dir / "step1_merged.png")
        merged_url = _session_url(session_id, "step1_merged.png")

    visual_urls: dict[str, str] = {}
    for key, arr in alignment.visuals.items():
        fname = f"step1_{key}.png"
        save_rgb_image(arr, session_dir / fname)
        visual_urls[key] = _session_url(session_id, fname)

    step2_input = alignment.merged_image if alignment.status in ("accepted", "single_passthrough") else None
    sess = SessionState(
        session_id=session_id,
        session_dir=session_dir,
        source_label=source_label,
        input_images=images,
        clean_gt_image=gt_img,
        alignment=alignment,
        step2_input_image=step2_input,
    )
    _SESSIONS[session_id] = sess

    return {
        "session_id": session_id,
        "source_label": source_label,
        "status": alignment.status,
        "reason": alignment.reason,
        "reference_index": alignment.reference_index,
        "stats": alignment.stats,
        "input_urls": input_urls,
        "reference_image_url": ref_url,
        "merged_image_url": merged_url,
        "visuals": visual_urls,
        "has_clean_gt": gt_img is not None,
        "ready_for_restore": step2_input is not None,
    }


@app.post("/api/session/{session_id}/use-reference")
async def api_use_reference(session_id: str) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.alignment is None:
        raise InputValidationError("Phiên làm việc chưa hoàn tất Bước 1.")
    sess.step2_input_image = sess.alignment.reference_image.copy()
    sess.used_reference_fallback = True
    return {
        "session_id": session_id,
        "ready_for_restore": True,
        "used_reference_fallback": True,
        "active_input_url": _session_url(session_id, "step1_reference.png"),
        "message": f"Đã chọn xử lý riêng ảnh tham chiếu (#{sess.alignment.reference_index + 1}) cho Bước 2.",
    }


# ---------------------------------------------------------------------------
# Step 2: Restoration (Denoising) + Fast ROI Re-crop
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/restore")
async def api_session_restore(session_id: str, req: RestoreRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.step2_input_image is None:
        raise InputValidationError(
            "Bước 1 đang ở trạng thái từ chối (rejected). Hãy nhấn 'Tiếp tục Bước 2 với ảnh tham chiếu' trước khi phục hồi ảnh.",
            code="alignment_rejected",
        )

    roi_tuple: tuple[int, int, int, int] | None = None
    if req.roi is not None and len(req.roi) == 4:
        roi_tuple = (int(req.roi[0]), int(req.roi[1]), int(req.roi[2]), int(req.roi[3]))

    res = restore_image(
        sess.step2_input_image,
        clean_gt=sess.clean_gt_image,
        baseline_method=req.baseline_method,
        baseline_strength=req.baseline_strength,
        roi=roi_tuple,
        synthetic_noise_sigma=req.synthetic_noise_sigma,
    )

    sess.degraded_image = res.degraded_image
    sess.baseline_image = res.baseline_image
    sess.deep_image = res.deep_image
    sess.clean_aligned_image = res.clean_aligned
    sess.roi = res.roi
    sess.restoration_metrics = res.metrics
    sess.gt_alignment_note = res.gt_alignment_note
    sess.baseline_method = res.baseline_method
    sess.depth_maps.clear()  # Invalidate cached depth maps when restoration changes
    sess.restored_selected_image = res.deep_image.copy()

    sdir = sess.session_dir
    save_rgb_image(res.degraded_image, sdir / "step2_degraded.png")
    save_rgb_image(res.baseline_image, sdir / "step2_baseline.png")
    save_rgb_image(res.deep_image, sdir / "step2_deep.png")
    save_rgb_image(res.deep_image, sdir / "step2_restored.png")

    crop_urls: dict[str, str] = {}
    for key, arr in res.crops.items():
        fname = f"step2_{key}.png"
        save_rgb_image(arr, sdir / fname)
        crop_urls[key] = _session_url(session_id, fname, bust=True)

    error_urls: dict[str, str] | None = None
    if res.error_maps is not None:
        error_urls = {}
        for key, arr in res.error_maps.items():
            fname = f"step2_{key}.png"
            save_rgb_image(arr, sdir / fname)
            error_urls[key] = _session_url(session_id, fname, bust=True)

    clean_url: str | None = None
    if res.clean_aligned is not None:
        save_rgb_image(res.clean_aligned, sdir / "step2_clean_aligned.png")
        clean_url = _session_url(session_id, "step2_clean_aligned.png", bust=True)

    h, w = res.degraded_image.shape[:2]
    return {
        "session_id": session_id,
        "baseline_method": res.baseline_method,
        "image_size": [w, h],
        "roi": list(res.roi),
        "degraded_url": _session_url(session_id, "step2_degraded.png", bust=True),
        "baseline_url": _session_url(session_id, "step2_baseline.png", bust=True),
        "deep_url": _session_url(session_id, "step2_deep.png", bust=True),
        "clean_aligned_url": clean_url,
        "crops": crop_urls,
        "error_maps": error_urls,
        "metrics": res.metrics,
        "gt_alignment_note": res.gt_alignment_note,
    }


@app.post("/api/session/{session_id}/roi")
async def api_session_roi(session_id: str, req: RoiRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.degraded_image is None or sess.baseline_image is None or sess.deep_image is None:
        raise InputValidationError("Cần chạy Bước 2 (Phục hồi ảnh) trước khi đổi vùng zoom chi tiết.")

    clamped, crops = build_roi_crops(
        sess.degraded_image,
        sess.baseline_image,
        sess.deep_image,
        (req.x, req.y, req.w, req.h),
        clean_aligned=sess.clean_aligned_image,
    )
    sess.roi = clamped
    crop_urls: dict[str, str] = {}
    for key, arr in crops.items():
        fname = f"step2_{key}.png"
        save_rgb_image(arr, sess.session_dir / fname)
        crop_urls[key] = _session_url(session_id, fname, bust=True)

    return {
        "session_id": session_id,
        "roi": list(clamped),
        "crops": crop_urls,
    }


# ---------------------------------------------------------------------------
# Step 3: Depth-Aware Portrait Processing
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/depth")
async def api_session_depth(session_id: str, req: DepthRequest) -> dict[str, Any]:
    sess = _get_session(session_id)
    if sess.deep_image is None or sess.baseline_image is None:
        raise InputValidationError("Cần hoàn tất Bước 2 (Phục hồi ảnh) trước khi sang Bước 3 (Xử lý theo chiều sâu).")

    src_key = req.source.strip().lower()
    if src_key not in ("deep", "baseline"):
        raise InputValidationError("Nguồn ảnh Bước 3 phải là 'deep' (DnCNN) hoặc 'baseline'.")

    restored_img = sess.deep_image if src_key == "deep" else sess.baseline_image
    sess.selected_restored_source = src_key
    sess.restored_selected_image = restored_img.copy()

    if src_key not in sess.depth_maps:
        sess.depth_maps[src_key] = estimate_depth(restored_img)
    depth_map = sess.depth_maps[src_key]

    effect = apply_depth_effect(
        restored_img,
        depth_map,
        blur_strength=req.blur_strength,
        focus_threshold=req.focus_threshold,
        feather_width=req.feather_width,
        invert_focus=req.invert_focus,
        bg_desaturate=req.bg_desaturate,
    )
    sess.depth_effect_image = effect.effect_image.copy()
    sess.depth_params = req.model_dump()

    # Persist restored image AND depth-effect image separately (PDF §3.3)
    sdir = sess.session_dir
    save_rgb_image(restored_img, sdir / "step2_restored.png")
    save_rgb_image(effect.depth_vis, sdir / "step3_depth_vis.png")
    save_rgb_image(effect.soft_mask_vis, sdir / "step3_soft_mask.png")
    save_rgb_image(effect.boundary_vis, sdir / "step3_boundary.png")
    save_rgb_image(effect.effect_image, sdir / "step3_depth_effect.png")

    return {
        "session_id": session_id,
        "source": src_key,
        "params": sess.depth_params,
        "restored_url": _session_url(session_id, "step2_restored.png", bust=True),
        "depth_vis_url": _session_url(session_id, "step3_depth_vis.png", bust=True),
        "soft_mask_vis_url": _session_url(session_id, "step3_soft_mask.png", bust=True),
        "boundary_vis_url": _session_url(session_id, "step3_boundary.png", bust=True),
        "depth_effect_url": _session_url(session_id, "step3_depth_effect.png", bust=True),
    }


@app.get("/api/session/{session_id}/export")
async def api_session_export(session_id: str) -> Response:
    sess = _get_session(session_id)
    buf = io.BytesIO()
    report = {
        "session_id": session_id,
        "source_label": sess.source_label,
        "step1_alignment": {
            "status": sess.alignment.status if sess.alignment else None,
            "reason": sess.alignment.reason if sess.alignment else None,
            "stats": sess.alignment.stats if sess.alignment else None,
            "used_reference_fallback": sess.used_reference_fallback,
        },
        "step2_restoration": {
            "baseline_method": sess.baseline_method,
            "roi": list(sess.roi) if sess.roi else None,
            "metrics": sess.restoration_metrics,
            "gt_alignment_note": sess.gt_alignment_note,
        },
        "step3_depth": {
            "source": sess.selected_restored_source,
            "params": sess.depth_params,
        },
    }
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.json", json.dumps(report, ensure_ascii=False, indent=2))
        for png in sorted(sess.session_dir.glob("*.png")):
            zf.write(png, arcname=png.name)

    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="studio_session_{session_id}.zip"'},
    )


# ---------------------------------------------------------------------------
# Step 4: Semantic Archive, Multilingual Search, Export/Import & Rebuild
# ---------------------------------------------------------------------------

@app.post("/api/archive/add")
async def api_archive_add(req: ArchiveAddRequest) -> dict[str, Any]:
    sess = _get_session(req.session_id)
    if sess.restored_selected_image is None or sess.depth_effect_image is None:
        raise InputValidationError(
            "Hãy hoàn tất Bước 2 và Bước 3 để có đủ cả ảnh đã phục hồi và ảnh hiệu ứng chiều sâu trước khi lưu vào bộ sưu tập.",
            code="incomplete_pipeline",
        )
    title = req.title.strip() or sess.source_label
    meta = {
        "note": req.note.strip(),
        "source_label": sess.source_label,
        "alignment_status": sess.alignment.status if sess.alignment else None,
        "restoration_source": sess.selected_restored_source,
        "metrics": sess.restoration_metrics,
        "depth_params": sess.depth_params,
    }
    item = _ARCHIVE.add_item(
        restored_img=sess.restored_selected_image,
        depth_effect_img=sess.depth_effect_image,
        title=title,
        metadata=meta,
        index_source=req.index_source,
    )
    return {
        "item": _serialize_archive_item(item),
        "archive_count": _ARCHIVE.count(),
    }


@app.post("/api/archive/seed-samples")
async def api_archive_seed_samples() -> dict[str, Any]:
    """Populate the archive with the 4 non-error built-in sample scenes for instant semantic search."""
    samples = _load_samples_manifest()
    added: list[str] = []
    existing_ids = {it.item_id for it in _ARCHIVE.list_items()}

    for sample in samples:
        if sample.get("category") == "error_case":
            continue
        item_id = f"sample_{sample['id']}"
        if item_id in existing_ids:
            continue
        gt_rel = sample.get("clean_gt") or sample["views"][0]
        restored = load_rgb_image(SAMPLES_DIR / gt_rel)
        depth = estimate_depth(restored)
        eff = apply_depth_effect(restored, depth, blur_strength=16.0, focus_threshold=0.50, feather_width=0.18)
        _ARCHIVE.add_item(
            restored_img=restored,
            depth_effect_img=eff.effect_image,
            title=str(sample["title"]),
            metadata={
                "source_credit": sample.get("source_credit", ""),
                "suggested_queries": sample.get("suggested_queries", []),
                "seeded_sample": sample["id"],
            },
            index_source="restored",
            item_id=item_id,
        )
        added.append(item_id)

    return {
        "added_ids": added,
        "archive_count": _ARCHIVE.count(),
        "items": [_serialize_archive_item(it) for it in _ARCHIVE.list_items()],
    }


@app.get("/api/archive/items")
async def api_archive_items() -> dict[str, Any]:
    return {
        "archive_count": _ARCHIVE.count(),
        "archive_indexed": _ARCHIVE.has_valid_index(),
        "model_id": _ARCHIVE.embedder.model_id,
        "supported_languages": list(_ARCHIVE.embedder.supported_languages),
        "items": [_serialize_archive_item(it) for it in _ARCHIVE.list_items()],
    }


@app.post("/api/archive/search")
async def api_archive_search(req: SearchRequest) -> dict[str, Any]:
    hits = _ARCHIVE.search(req.query, top_k=req.top_k)
    return {
        "query": req.query.strip(),
        "model_id": _ARCHIVE.embedder.model_id,
        "supported_languages": list(_ARCHIVE.embedder.supported_languages),
        "total_archive_items": _ARCHIVE.count(),
        "results": [
            {
                "item": _serialize_archive_item(h.item),
                "cosine_similarity": h.cosine_similarity,
                "match_score": h.match_score,
            }
            for h in hits
        ],
    }


@app.get("/api/archive/export")
async def api_archive_export() -> Response:
    if _ARCHIVE.count() == 0:
        raise InputValidationError(
            "Bộ sưu tập hiện đang trống, chưa có cảnh nào để xuất.",
            code="empty_archive",
        )
    with tempfile.TemporaryDirectory(prefix="studio_exp_") as tmp_dir:
        zip_path = Path(tmp_dir) / "semantic_archive_bundle.zip"
        _ARCHIVE.export_zip(zip_path)
        payload = zip_path.read_bytes()
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="semantic_archive_bundle.zip"'},
    )


@app.post("/api/archive/import")
async def api_archive_import(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise InputValidationError("Tệp ZIP tải lên rỗng.", code="empty_zip")
    if len(raw) > MAX_UPLOAD_BYTES * 5:
        raise InputValidationError("Tệp ZIP vượt quá giới hạn dung lượng (100 MB).", code="zip_too_large")

    with tempfile.TemporaryDirectory(prefix="studio_imp_") as tmp_dir:
        tmp_zip = Path(tmp_dir) / "upload.zip"
        tmp_zip.write_bytes(raw)
        imported = _ARCHIVE.import_zip(tmp_zip, rebuild=True)

    return {
        "imported_count": imported,
        "total_items": _ARCHIVE.count(),
        "indexed_count": _ARCHIVE.count(),
        "items": [_serialize_archive_item(it) for it in _ARCHIVE.list_items()],
    }


@app.post("/api/archive/rebuild")
async def api_archive_rebuild() -> dict[str, Any]:
    indexed = _ARCHIVE.rebuild_index()
    return {
        "indexed_count": indexed,
        "total_items": _ARCHIVE.count(),
        "message": f"Đã dựng lại chỉ mục tìm kiếm cho {indexed} cảnh từ ổ đĩa.",
    }
