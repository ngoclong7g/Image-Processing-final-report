"""Step 4: Unified Multilingual-SigLIP vision-language archive, search, export & rebuild."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from studio.config import (
    InputValidationError,
    ModelMissingError,
    SIGLIP_MODEL_ID,
    SUPPORTED_QUERY_LANGUAGES,
    get_device,
)
from studio.image_io import load_rgb_image, save_rgb_image


class EmbedderProtocol(Protocol):
    model_id: str
    supported_languages: list[str]

    def encode_image(self, image: np.ndarray) -> np.ndarray: ...

    def encode_text(self, query: str) -> np.ndarray: ...


_SIGLIP_CACHE: dict[str, tuple[Any, Any]] = {}


def is_siglip_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(SIGLIP_MODEL_ID, "model.safetensors")
        return isinstance(found, str)
    except Exception:  # noqa: BLE001
        return False


def _extract_feature_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    raise TypeError(f"Unsupported feature output type from SiglipModel: {type(output)}")


class SiglipEmbedder:
    """Unified vision-language encoder using one SiglipModel for both images and text."""

    model_id: str = SIGLIP_MODEL_ID
    supported_languages: list[str] = list(SUPPORTED_QUERY_LANGUAGES)

    def _load(self, device: str) -> tuple[Any, Any]:
        if device in _SIGLIP_CACHE:
            return _SIGLIP_CACHE[device]
        try:
            from transformers import AutoModel, AutoProcessor

            processor = AutoProcessor.from_pretrained(self.model_id)
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = AutoModel.from_pretrained(self.model_id, torch_dtype=dtype)
            model.eval()
            model.to(device)
            _SIGLIP_CACHE[device] = (processor, model)
            return processor, model
        except Exception as exc:  # noqa: BLE001
            raise ModelMissingError(
                f"Không thể nạp mô hình tìm kiếm ảnh-văn bản '{self.model_id}': {exc}",
                code="siglip_model_missing",
            ) from exc

    def _normalize(self, feat: torch.Tensor) -> np.ndarray:
        vec = feat.float()
        vec = vec / vec.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        return vec.squeeze(0).cpu().numpy().astype(np.float32)

    def encode_image(self, image: np.ndarray) -> np.ndarray:
        pil_img = Image.fromarray(image, mode="RGB")
        device = get_device()

        def _run_on(dev: str) -> np.ndarray:
            processor, model = self._load(dev)
            inputs = processor(images=pil_img, return_tensors="pt")
            dtype = torch.float16 if dev == "cuda" else torch.float32
            pixel_values = inputs["pixel_values"].to(device=dev, dtype=dtype)
            with torch.inference_mode():
                out = model.get_image_features(pixel_values=pixel_values)
                feat = _extract_feature_tensor(out)
            return self._normalize(feat)

        try:
            return _run_on(device)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return _run_on("cpu")

    def encode_text(self, query: str) -> np.ndarray:
        cleaned = query.strip()
        if not cleaned:
            raise InputValidationError(
                "Vui lòng nhập câu mô tả cần tìm kiếm (không được để trống).",
                code="empty_query",
            )
        device = get_device()

        def _run_on(dev: str) -> np.ndarray:
            processor, model = self._load(dev)
            # SigLIP was trained with padding="max_length" (64 tokens)
            inputs = processor(text=[cleaned], padding="max_length", truncation=True, return_tensors="pt")
            input_ids = inputs["input_ids"].to(device=dev)
            kwargs: dict[str, Any] = {"input_ids": input_ids}
            if "attention_mask" in inputs:
                kwargs["attention_mask"] = inputs["attention_mask"].to(device=dev)
            with torch.inference_mode():
                out = model.get_text_features(**kwargs)
                feat = _extract_feature_tensor(out)
            return self._normalize(feat)

        try:
            return _run_on(device)
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return _run_on("cpu")


@dataclass
class ArchiveItem:
    item_id: str
    title: str
    created_at: str
    index_source: str  # "restored" (default) | "depth_effect"
    restored_rel: str
    depth_effect_rel: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "title": self.title,
            "created_at": self.created_at,
            "index_source": self.index_source,
            "restored_rel": self.restored_rel,
            "depth_effect_rel": self.depth_effect_rel,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArchiveItem":
        return cls(
            item_id=str(data["item_id"]),
            title=str(data.get("title", "Untitled Scene")),
            created_at=str(data.get("created_at", "")),
            index_source=str(data.get("index_source", "restored")),
            restored_rel=str(data.get("restored_rel", "restored.png")),
            depth_effect_rel=str(data.get("depth_effect_rel", "depth_effect.png")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class SearchHit:
    item: ArchiveItem
    cosine_similarity: float
    match_score: float  # Calibrated 0..100 display score


class SemanticArchive:
    """Disk-backed collection storing restored + depth-effect images and vector search index."""

    def __init__(self, archive_dir: Path, embedder: EmbedderProtocol | None = None) -> None:
        self.archive_dir = Path(archive_dir)
        self.items_dir = self.archive_dir / "items"
        self.index_path = self.archive_dir / "index.npz"
        self.embedder: EmbedderProtocol = embedder if embedder is not None else SiglipEmbedder()

        self.items_dir.mkdir(parents=True, exist_ok=True)
        self._items: dict[str, ArchiveItem] = {}
        self._index_ids: list[str] = []
        self._embeddings: np.ndarray | None = None

        self._load_items_from_disk()
        self._load_index_from_disk()

    def _load_items_from_disk(self) -> None:
        self._items.clear()
        if not self.items_dir.exists():
            return
        for meta_file in sorted(self.items_dir.glob("*/meta.json")):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                item = ArchiveItem.from_dict(data)
                item_dir = self.items_dir / item.item_id
                if (item_dir / item.restored_rel).exists() and (item_dir / item.depth_effect_rel).exists():
                    self._items[item.item_id] = item
            except (OSError, ValueError, KeyError):
                continue

    def _load_index_from_disk(self) -> None:
        self._index_ids = []
        self._embeddings = None
        if not self.index_path.exists():
            return
        try:
            with np.load(self.index_path, allow_pickle=False) as npz:
                saved_model = str(npz["model_id"].item()) if "model_id" in npz else ""
                ids = [str(x) for x in npz["item_ids"].tolist()]
                embs = np.asarray(npz["embeddings"], dtype=np.float32)
            if saved_model != self.embedder.model_id:
                return
            if len(ids) == len(self._items) and set(ids) == set(self._items.keys()) and embs.ndim == 2 and embs.shape[0] == len(ids):
                self._index_ids = ids
                self._embeddings = embs
        except Exception:  # noqa: BLE001
            self._index_ids = []
            self._embeddings = None

    def _save_index_to_disk(self) -> None:
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        if not self._index_ids or self._embeddings is None:
            if self.index_path.exists():
                self.index_path.unlink()
            return
        np.savez(
            self.index_path,
            item_ids=np.array(self._index_ids, dtype="<U64"),
            embeddings=self._embeddings.astype(np.float32),
            model_id=np.array(self.embedder.model_id),
        )

    def list_items(self) -> list[ArchiveItem]:
        return sorted(self._items.values(), key=lambda x: x.created_at, reverse=True)

    def count(self) -> int:
        return len(self._items)

    def has_valid_index(self) -> bool:
        if not self._items:
            return True
        return (
            self._embeddings is not None
            and len(self._index_ids) == len(self._items)
            and set(self._index_ids) == set(self._items.keys())
        )

    def add_item(
        self,
        restored_img: np.ndarray,
        depth_effect_img: np.ndarray,
        title: str,
        metadata: dict[str, Any] | None = None,
        index_source: str = "restored",
        item_id: str | None = None,
    ) -> ArchiveItem:
        if index_source not in ("restored", "depth_effect"):
            raise InputValidationError(
                "Nguồn lập chỉ mục phải là 'restored' (mặc định) hoặc 'depth_effect'.",
                code="invalid_index_source",
            )
        clean_title = (title or "").strip() or f"Scene {datetime.now().strftime('%H:%M:%S')}"
        uid = item_id or uuid.uuid4().hex[:12]
        item_dir = self.items_dir / uid
        item_dir.mkdir(parents=True, exist_ok=True)

        save_rgb_image(restored_img, item_dir / "restored.png")
        save_rgb_image(depth_effect_img, item_dir / "depth_effect.png")

        item = ArchiveItem(
            item_id=uid,
            title=clean_title,
            created_at=datetime.now(timezone.utc).isoformat(),
            index_source=index_source,
            restored_rel="restored.png",
            depth_effect_rel="depth_effect.png",
            metadata=dict(metadata or {}),
        )
        (item_dir / "meta.json").write_text(
            json.dumps(item.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Ensure existing index is aligned before appending
        if self._items and not self.has_valid_index():
            self._items[uid] = item
            self.rebuild_index()
            return item

        vec_img = restored_img if index_source == "restored" else depth_effect_img
        vec = self.embedder.encode_image(vec_img).reshape(1, -1)

        self._items[uid] = item
        if uid in self._index_ids and self._embeddings is not None:
            pos = self._index_ids.index(uid)
            self._embeddings[pos] = vec[0]
        elif self._embeddings is None or not self._index_ids:
            self._index_ids = [uid]
            self._embeddings = vec
        else:
            self._index_ids.append(uid)
            self._embeddings = np.vstack([self._embeddings, vec])

        self._save_index_to_disk()
        return item

    def rebuild_index(self) -> int:
        """Scan archived items on disk and recompute all image vectors from scratch."""
        self._load_items_from_disk()
        ordered_items = sorted(self._items.values(), key=lambda x: (x.created_at, x.item_id))
        if not ordered_items:
            self._index_ids = []
            self._embeddings = None
            self._save_index_to_disk()
            return 0

        ids: list[str] = []
        vecs: list[np.ndarray] = []
        for item in ordered_items:
            img_name = item.restored_rel if item.index_source == "restored" else item.depth_effect_rel
            img_path = self.items_dir / item.item_id / img_name
            img = load_rgb_image(img_path)
            vecs.append(self.embedder.encode_image(img))
            ids.append(item.item_id)

        self._index_ids = ids
        self._embeddings = np.vstack(vecs).astype(np.float32)
        self._save_index_to_disk()
        return len(ids)

    def search(self, query: str, top_k: int = 10) -> list[SearchHit]:
        if not query or not query.strip():
            raise InputValidationError(
                "Vui lòng nhập câu mô tả cần tìm kiếm (không được để trống).",
                code="empty_query",
            )
        if not self._items:
            return []
        if not self.has_valid_index():
            self.rebuild_index()
        if self._embeddings is None or not self._index_ids:
            return []

        q_vec = self.embedder.encode_text(query)
        sims = (self._embeddings @ q_vec).astype(np.float32)
        order = np.argsort(-sims)[: max(1, int(top_k))]

        hits: list[SearchHit] = []
        for idx in order.tolist():
            uid = self._index_ids[idx]
            item = self._items.get(uid)
            if item is None:
                continue
            cos = float(sims[idx])
            # SigLIP multilingual cosine values typically sit in [-0.05, 0.28]; scale cleanly to 0..100 for display
            calibrated = float(np.clip((cos + 0.05) / 0.30, 0.0, 1.0) * 100.0)
            hits.append(
                SearchHit(
                    item=item,
                    cosine_similarity=round(cos, 4),
                    match_score=round(calibrated, 1),
                )
            )
        return hits

    def export_zip(self, dest_zip: Path) -> Path:
        """Export portable collection ZIP (images + meta.json + manifest.json) for restart/rebuild."""
        dest_zip.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": "1.0",
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "model_id": self.embedder.model_id,
            "supported_languages": list(self.embedder.supported_languages),
            "item_count": len(self._items),
            "items": [item.to_dict() for item in self.list_items()],
        }
        with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for item in self.list_items():
                item_dir = self.items_dir / item.item_id
                for fname in ("meta.json", item.restored_rel, item.depth_effect_rel):
                    fpath = item_dir / fname
                    if fpath.exists():
                        zf.write(fpath, arcname=f"items/{item.item_id}/{fname}")
        return dest_zip

    def import_zip(self, zip_path: Path, rebuild: bool = True) -> int:
        """Safely import a collection ZIP (preventing ZIP-slip) and optionally rebuild index."""
        if not zip_path.exists():
            raise InputValidationError("Tệp ZIP bộ sưu tập không tồn tại.", code="zip_not_found")
        try:
            zf_check = zipfile.ZipFile(zip_path, "r")
        except zipfile.BadZipFile as exc:
            raise InputValidationError("Tệp tải lên không phải định dạng .zip hợp lệ.", code="invalid_zip") from exc

        imported = 0
        with tempfile.TemporaryDirectory(prefix="studio_import_") as tmp_str:
            extract_root = Path(tmp_str).resolve()
            with zf_check as zf:
                for info in zf.infolist():
                    member_name = info.filename
                    if not member_name or member_name.endswith("/"):
                        continue
                    member_path = Path(member_name)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise InputValidationError(
                            f"Tệp ZIP chứa đường dẫn không an toàn: '{member_name}'.",
                            code="unsafe_zip_path",
                        )
                    target = (extract_root / member_path).resolve()
                    try:
                        target.relative_to(extract_root)
                    except ValueError as exc:
                        raise InputValidationError(
                            f"Tệp ZIP vi phạm giới hạn thư mục: '{member_name}'.",
                            code="unsafe_zip_path",
                        ) from exc
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_f, open(target, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)

            extracted_items = extract_root / "items"
            if not extracted_items.exists():
                raise InputValidationError(
                    "Tệp ZIP không chứa thư mục 'items/' hợp lệ của bộ sưu tập.",
                    code="invalid_archive_bundle",
                )

            for meta_file in sorted(extracted_items.glob("*/meta.json")):
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                    item = ArchiveItem.from_dict(data)
                except (OSError, ValueError, KeyError) as exc:
                    raise InputValidationError(f"Tệp meta.json không hợp lệ: {exc}", code="invalid_meta") from exc

                # Validate safe item_id
                if "/" in item.item_id or "\\" in item.item_id or ".." in item.item_id:
                    raise InputValidationError(f"Mã mục không hợp lệ: {item.item_id}", code="invalid_item_id")

                src_dir = meta_file.parent
                src_restored = src_dir / item.restored_rel
                src_effect = src_dir / item.depth_effect_rel
                if not src_restored.exists() or not src_effect.exists():
                    continue
                for img_f in (src_restored, src_effect):
                    try:
                        with Image.open(img_f) as im:
                            im.verify()
                    except (UnidentifiedImageError, OSError, ValueError) as exc:
                        raise InputValidationError(
                            f"Ảnh trong gói nhập bị hỏng ({img_f.name}).",
                            code="corrupt_archive_image",
                        ) from exc

                dst_dir = self.items_dir / item.item_id
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(meta_file, dst_dir / "meta.json")
                shutil.copy2(src_restored, dst_dir / "restored.png")
                shutil.copy2(src_effect, dst_dir / "depth_effect.png")
                imported += 1

        if imported == 0:
            raise InputValidationError(
                "Không tìm thấy mục ảnh hợp lệ nào trong tệp ZIP.",
                code="empty_archive_bundle",
            )

        self._load_items_from_disk()
        if rebuild:
            self.rebuild_index()
        return imported
