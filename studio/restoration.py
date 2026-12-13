"""Step 2: Image Restoration (Denoising) — Classical Baseline vs. Color Blind DnCNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from studio.config import (
    DNCNN_MIN_BYTES,
    DNCNN_WEIGHTS_PATH,
    InputValidationError,
    ModelMissingError,
    get_device,
)
from studio.image_io import clamp_roi, crop_roi


class DnCNN(nn.Module):
    """20-layer residual Color Blind DnCNN matching cszn/KAIR dncnn_color_blind.pth."""

    def __init__(self, in_nc: int = 3, out_nc: int = 3, nc: int = 64, nb: int = 20) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_nc, nc, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(nb - 2):
            layers.append(nn.Conv2d(nc, nc, kernel_size=3, stride=1, padding=1, bias=True))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(nc, out_nc, kernel_size=3, stride=1, padding=1, bias=True))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.model(x)


_DNCNN_CACHE: dict[str, DnCNN] = {}


def is_dncnn_available() -> bool:
    return DNCNN_WEIGHTS_PATH.exists() and DNCNN_WEIGHTS_PATH.stat().st_size >= DNCNN_MIN_BYTES


def _load_dncnn(device: str) -> DnCNN:
    if device in _DNCNN_CACHE:
        return _DNCNN_CACHE[device]
    if not is_dncnn_available():
        raise ModelMissingError(
            f"Chưa tìm thấy trọng số mô hình khử nhiễu DnCNN tại '{DNCNN_WEIGHTS_PATH}'.",
            code="dncnn_missing",
        )
    model = DnCNN(in_nc=3, out_nc=3, nc=64, nb=20)
    state = torch.load(DNCNN_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    _DNCNN_CACHE[device] = model
    return model


@dataclass
class RestorationResult:
    degraded_image: np.ndarray
    baseline_image: np.ndarray
    deep_image: np.ndarray
    baseline_method: str
    roi: tuple[int, int, int, int]
    crops: dict[str, np.ndarray]
    error_maps: dict[str, np.ndarray] | None
    metrics: dict[str, dict[str, float]] | None
    clean_aligned: np.ndarray | None
    gt_alignment_note: str


def pick_default_roi(image: np.ndarray) -> tuple[int, int, int, int]:
    """Select a textured detail patch near the central region for synchronized zoom inspection."""
    h, w = image.shape[:2]
    roi_w = min(160, max(48, w // 3))
    roi_h = min(160, max(48, h // 3))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = grad_x * grad_x + grad_y * grad_y

    best_score = -1.0
    best_xy = ((w - roi_w) // 2, (h - roi_h) // 2)
    y_start, y_end = max(0, int(h * 0.12)), max(1, int(h * 0.88) - roi_h + 1)
    x_start, x_end = max(0, int(w * 0.12)), max(1, int(w * 0.88) - roi_w + 1)
    step_y = max(16, roi_h // 3)
    step_x = max(16, roi_w // 3)

    for y in range(y_start, max(y_start + 1, y_end), step_y):
        for x in range(x_start, max(x_start + 1, x_end), step_x):
            patch = energy[y : y + roi_h, x : x + roi_w]
            score = float(patch.mean()) if patch.size else 0.0
            if score > best_score:
                best_score = score
                best_xy = (x, y)

    return clamp_roi(image.shape, best_xy[0], best_xy[1], roi_w, roi_h)


def build_roi_crops(
    degraded: np.ndarray,
    baseline: np.ndarray,
    deep: np.ndarray,
    roi: tuple[int, int, int, int],
    clean_aligned: np.ndarray | None = None,
) -> tuple[tuple[int, int, int, int], dict[str, np.ndarray]]:
    clamped = clamp_roi(degraded.shape, *roi)
    crops = {
        "degraded_crop": crop_roi(degraded, clamped),
        "baseline_crop": crop_roi(baseline, clamped),
        "deep_crop": crop_roi(deep, clamped),
    }
    if clean_aligned is not None and clean_aligned.shape == degraded.shape:
        crops["clean_crop"] = crop_roi(clean_aligned, clamped)
    return clamped, crops


def _denoise_baseline(image: np.ndarray, method: str, strength: float) -> np.ndarray:
    m = method.strip().lower()
    s = float(np.clip(strength, 1.0, 35.0))
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if m == "nlm":
        out_bgr = cv2.fastNlMeansDenoisingColored(bgr, None, h=s, hColor=s, templateWindowSize=7, searchWindowSize=21)
    elif m == "bilateral":
        sigma = float(np.clip(s * 6.0, 15.0, 150.0))
        out_bgr = cv2.bilateralFilter(bgr, d=9, sigmaColor=sigma, sigmaSpace=sigma)
    else:
        raise InputValidationError(
            f"Phương pháp baseline '{method}' không hợp lệ. Chọn 'nlm' (Non-Local Means) hoặc 'bilateral'.",
            code="invalid_baseline_method",
        )
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def _denoise_dncnn(image: np.ndarray) -> np.ndarray:
    device = get_device()
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

    def _run_on(dev: str) -> np.ndarray:
        model = _load_dncnn(dev)
        with torch.inference_mode():
            out = model(tensor.to(dev))
        arr = out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        return np.round(arr * 255.0).astype(np.uint8)

    try:
        return _run_on(device)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _run_on("cpu")


def _align_clean_gt(target_img: np.ndarray, clean_gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Align clean_gt into target_img coordinates if dimensions differ (e.g., after stitching)."""
    th, tw = target_img.shape[:2]
    if clean_gt.shape[:2] == (th, tw):
        valid = np.ones((th, tw), dtype=bool)
        return clean_gt.copy(), valid, "Khớp kích thước trực tiếp với ảnh gốc sạch."

    sift = cv2.SIFT_create(nfeatures=2500)
    kp_gt, des_gt = sift.detectAndCompute(cv2.cvtColor(clean_gt, cv2.COLOR_RGB2GRAY), None)
    kp_tg, des_tg = sift.detectAndCompute(cv2.cvtColor(target_img, cv2.COLOR_RGB2GRAY), None)

    if des_gt is not None and des_tg is not None and len(des_gt) >= 12 and len(des_tg) >= 12:
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        knn = matcher.knnMatch(des_gt, des_tg, k=2)
        good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        if len(good) >= 12:
            pts_gt = np.float32([kp_gt[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            pts_tg = np.float32([kp_tg[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(pts_gt, pts_tg, cv2.RANSAC, 4.0)
            inliers = int(mask.sum()) if mask is not None else 0
            if H is not None and inliers >= 12:
                warped_gt = cv2.warpPerspective(clean_gt, H, (tw, th), flags=cv2.INTER_CUBIC)
                gt_mask = cv2.warpPerspective(
                    np.full(clean_gt.shape[:2], 255, dtype=np.uint8),
                    H,
                    (tw, th),
                    flags=cv2.INTER_NEAREST,
                )
                valid_target = np.any(target_img > 0, axis=2)
                valid_u8 = ((gt_mask > 0) & valid_target).astype(np.uint8) * 255
                valid_u8 = cv2.erode(valid_u8, np.ones((5, 5), dtype=np.uint8), iterations=1)
                valid = valid_u8 > 0
                if int(np.count_nonzero(valid)) >= max(256, int(0.1 * th * tw)):
                    return (
                        warped_gt,
                        valid,
                        f"Đã căn chỉnh ảnh sạch theo hệ tọa độ ảnh ghép (Homography {inliers} inliers) để tính PSNR/SSIM chính xác.",
                    )

    resized = cv2.resize(clean_gt, (tw, th), interpolation=cv2.INTER_CUBIC)
    valid = np.any(target_img > 0, axis=2)
    return (
        resized,
        valid,
        "Ảnh sạch khác kích thước ảnh đầu vào; đã đồng bộ kích thước xấp xỉ để đối chiếu.",
    )


def _compute_metrics(img: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    if bool(np.all(valid_mask)):
        psnr = float(peak_signal_noise_ratio(gt, img, data_range=255))
        ssim = float(structural_similarity(gt, img, channel_axis=2, data_range=255))
        return {"psnr": round(psnr, 2), "ssim": round(ssim, 4)}

    diff = img.astype(np.float64) - gt.astype(np.float64)
    mse = float(np.mean(diff[valid_mask] ** 2))
    psnr = 99.0 if mse < 1e-10 else float(10.0 * np.log10((255.0 ** 2) / mse))

    _, ssim_map = structural_similarity(gt, img, channel_axis=2, data_range=255, full=True)
    ssim = float(np.mean(ssim_map[valid_mask]))
    return {"psnr": round(psnr, 2), "ssim": round(ssim, 4)}


def _make_error_heatmap(img: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray, gain: float = 4.0) -> np.ndarray:
    abs_diff = np.abs(img.astype(np.float32) - gt.astype(np.float32)).mean(axis=2)
    scaled = np.clip(np.round(abs_diff * gain), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    heat_rgb[~valid_mask] = (15, 23, 42)
    return heat_rgb


def restore_image(
    image: np.ndarray,
    clean_gt: np.ndarray | None = None,
    baseline_method: str = "nlm",
    baseline_strength: float = 10.0,
    roi: tuple[int, int, int, int] | None = None,
    synthetic_noise_sigma: float = 0.0,
) -> RestorationResult:
    """Compare degraded input vs. classical baseline vs. pretrained 20-layer Color Blind DnCNN."""
    degraded = image.copy()
    if synthetic_noise_sigma > 0.0:
        sigma = float(np.clip(synthetic_noise_sigma, 1.0, 60.0))
        if clean_gt is None:
            clean_gt = image.copy()
        rng = np.random.default_rng(123)
        noisy = image.astype(np.float32) + rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
        degraded = np.clip(np.round(noisy), 0, 255).astype(np.uint8)

    baseline = _denoise_baseline(degraded, method=baseline_method, strength=baseline_strength)
    deep = _denoise_dncnn(degraded)

    clean_aligned: np.ndarray | None = None
    error_maps: dict[str, np.ndarray] | None = None
    metrics: dict[str, dict[str, float]] | None = None
    gt_note = "Không có ảnh sạch đối chiếu — chỉ hiển thị so sánh trực quan và vùng zoom chi tiết."

    if clean_gt is not None:
        clean_aligned, valid_mask, gt_note = _align_clean_gt(degraded, clean_gt)
        metrics = {
            "degraded": _compute_metrics(degraded, clean_aligned, valid_mask),
            "baseline": _compute_metrics(baseline, clean_aligned, valid_mask),
            "deep": _compute_metrics(deep, clean_aligned, valid_mask),
        }
        error_maps = {
            "degraded_err": _make_error_heatmap(degraded, clean_aligned, valid_mask),
            "baseline_err": _make_error_heatmap(baseline, clean_aligned, valid_mask),
            "deep_err": _make_error_heatmap(deep, clean_aligned, valid_mask),
        }

    chosen_roi = pick_default_roi(degraded) if roi is None else roi
    clamped_roi, crops = build_roi_crops(degraded, baseline, deep, chosen_roi, clean_aligned=clean_aligned)

    return RestorationResult(
        degraded_image=degraded,
        baseline_image=baseline,
        deep_image=deep,
        baseline_method=baseline_method.strip().lower(),
        roi=clamped_roi,
        crops=crops,
        error_maps=error_maps,
        metrics=metrics,
        clean_aligned=clean_aligned,
        gt_alignment_note=gt_note,
    )
