"""Step 1: Multi-view keypoint matching, RANSAC homography validation, and stitching."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from studio.config import InputValidationError, MAX_CANVAS_DIM


@dataclass
class AlignmentResult:
    status: str  # "accepted" | "rejected" | "single_passthrough"
    reason: str
    reference_index: int
    reference_image: np.ndarray
    merged_image: np.ndarray | None
    stats: dict[str, Any] = field(default_factory=dict)
    visuals: dict[str, np.ndarray] = field(default_factory=dict)


def _create_detector(detector: str) -> tuple[Any, int]:
    name = detector.strip().lower()
    if name == "orb":
        return cv2.ORB_create(nfeatures=3000), cv2.NORM_HAMMING
    if name == "sift":
        return cv2.SIFT_create(nfeatures=3000), cv2.NORM_L2
    raise InputValidationError(
        f"Bộ trích xuất đặc trưng '{detector}' không được hỗ trợ. Hãy chọn 'sift' hoặc 'orb'.",
        code="invalid_detector",
    )


def _draw_matches_rgb(
    img_src: np.ndarray,
    kp_src: tuple[cv2.KeyPoint, ...],
    img_ref: np.ndarray,
    kp_ref: tuple[cv2.KeyPoint, ...],
    matches: list[cv2.DMatch],
    color_rgb: tuple[int, int, int],
    max_draw: int = 80,
) -> np.ndarray:
    ordered = sorted(matches, key=lambda m: m.distance)[:max_draw]
    # OpenCV drawMatches writes colors directly in channel order of input arrays (RGB here)
    vis = cv2.drawMatches(
        img_src,
        kp_src,
        img_ref,
        kp_ref,
        ordered,
        None,
        matchColor=color_rgb,
        singlePointColor=(148, 163, 184),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return vis


def _vstack_visuals(panels: list[np.ndarray]) -> np.ndarray:
    if len(panels) == 1:
        return panels[0]
    target_w = max(p.shape[1] for p in panels)
    normalized: list[np.ndarray] = []
    for p in panels:
        if p.shape[1] != target_w:
            scale = target_w / float(p.shape[1])
            new_h = max(1, int(round(p.shape[0] * scale)))
            p = cv2.resize(p, (target_w, new_h), interpolation=cv2.INTER_AREA)
        normalized.append(p)
    sep = np.full((6, target_w, 3), 30, dtype=np.uint8)
    out_parts: list[np.ndarray] = []
    for idx, p in enumerate(normalized):
        if idx > 0:
            out_parts.append(sep)
        out_parts.append(p)
    return np.vstack(out_parts)


def _signed_quad_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _check_homography_geometry(
    H: np.ndarray | None,
    src_shape: tuple[int, int],
    ref_shape: tuple[int, int],
) -> tuple[bool, str, np.ndarray | None, float]:
    if H is None or not np.all(np.isfinite(H)):
        return False, "Không ước lượng được ma trận Homography hợp lệ.", None, 0.0

    det = float(np.linalg.det(H[:2, :2]))
    if abs(det) < 0.05 or abs(det) > 20.0:
        return (
            False,
            f"Biến đổi hình học bị suy biến (det={det:.3f} ngoài ngưỡng ổn định [0.05, 20]).",
            None,
            0.0,
        )

    sh, sw = src_shape
    rh, rw = ref_shape
    src_corners = np.array(
        [[[0, 0]], [[sw - 1, 0]], [[sw - 1, sh - 1]], [[0, sh - 1]]],
        dtype=np.float32,
    )
    warped = cv2.perspectiveTransform(src_corners, H)
    if not np.all(np.isfinite(warped)):
        return False, "Phép chiếu Homography tạo tọa độ vô cực.", None, 0.0

    quad = warped.reshape(4, 2)
    if not cv2.isContourConvex(quad.astype(np.float32)) or _signed_quad_area(quad) <= 0:
        return False, "Phép biến đổi làm lật hoặc tự cắt tứ giác ảnh (không cùng mặt phẳng cảnh).", None, 0.0

    ref_corners = np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
    all_pts = np.vstack([ref_corners, quad])
    min_xy = np.floor(all_pts.min(axis=0)).astype(int)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(int)
    cand_w = int(max_xy[0] - min_xy[0] + 1)
    cand_h = int(max_xy[1] - min_xy[1] + 1)
    if cand_w > MAX_CANVAS_DIM or cand_h > MAX_CANVAS_DIM or cand_w * cand_h > 4 * rw * rh * 3:
        return (
            False,
            f"Khung ảnh sau biến đổi phình quá lớn ({cand_w}x{cand_h}px), dấu hiệu ảnh không chồng lấp hợp lệ.",
            None,
            0.0,
        )

    # Measure real overlap ratio on reference canvas
    ref_mask = np.ones((rh, rw), dtype=np.uint8)
    src_mask = np.ones((sh, sw), dtype=np.uint8)
    warped_mask = cv2.warpPerspective(src_mask, H, (rw, rh), flags=cv2.INTER_NEAREST)
    inter = int(np.count_nonzero((warped_mask > 0) & (ref_mask > 0)))
    denom = max(1, min(rh * rw, sh * sw))
    overlap_ratio = inter / float(denom)
    if overlap_ratio < 0.12:
        return (
            False,
            f"Vùng chồng lấp giữa hai ảnh quá nhỏ ({overlap_ratio * 100:.1f}% < 12%).",
            None,
            overlap_ratio,
        )
    return True, "", quad, overlap_ratio


def _build_valid_mask_vis(count_map: np.ndarray) -> np.ndarray:
    h, w = count_map.shape
    vis = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)  # Dark slate for invalid pixels
    vis[count_map == 1] = (56, 189, 248)  # Sky blue: single-view valid pixel
    vis[count_map == 2] = (34, 197, 94)   # Emerald: 2-view overlap
    vis[count_map >= 3] = (250, 204, 21)  # Gold: 3-view overlap
    return vis


def _build_warp_overlay_vis(warped_images: list[np.ndarray], warped_masks: list[np.ndarray]) -> np.ndarray:
    tints = [
        np.array([1.00, 0.88, 0.88], dtype=np.float32),
        np.array([0.88, 1.00, 0.88], dtype=np.float32),
        np.array([0.88, 0.92, 1.00], dtype=np.float32),
    ]
    h, w = warped_masks[0].shape
    acc = np.zeros((h, w, 3), dtype=np.float32)
    cnt = np.zeros((h, w, 1), dtype=np.float32)
    for idx, (wimg, wmask) in enumerate(zip(warped_images, warped_masks)):
        m = (wmask > 0).astype(np.float32)[..., None]
        acc += (wimg.astype(np.float32) * tints[idx % len(tints)]) * m
        cnt += m
    out = np.divide(acc, np.maximum(cnt, 1.0))
    out[cnt[..., 0] == 0] = (15, 23, 42)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _gain_compensate(
    src_warped: np.ndarray,
    src_mask: np.ndarray,
    ref_warped: np.ndarray,
    ref_mask: np.ndarray,
) -> np.ndarray:
    overlap = (src_mask > 0) & (ref_mask > 0)
    if int(np.count_nonzero(overlap)) < 100:
        return src_warped
    src_gray = cv2.cvtColor(src_warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ref_gray = cv2.cvtColor(ref_warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
    src_med = float(np.median(src_gray[overlap]))
    ref_med = float(np.median(ref_gray[overlap]))
    if src_med < 5.0:
        return src_warped
    gain = float(np.clip(ref_med / src_med, 0.82, 1.22))
    return np.clip(np.round(src_warped.astype(np.float32) * gain), 0, 255).astype(np.uint8)


def align_and_stitch(
    images: list[np.ndarray],
    detector: str = "sift",
    ratio_thresh: float = 0.75,
    ransac_thresh: float = 4.0,
) -> AlignmentResult:
    """Align and stitch 1..3 RGB uint8 images with geometric acceptance gate & visuals."""
    if not images or len(images) > 3:
        raise InputValidationError(
            f"Ứng dụng nhận từ 1 đến 3 ảnh cho mỗi lượt xử lý (nhận được {len(images)} ảnh).",
            code="invalid_image_count",
        )

    if len(images) == 1:
        ref = images[0].copy()
        return AlignmentResult(
            status="single_passthrough",
            reason="Chế độ ảnh đơn: bỏ qua bước ghép ảnh và chuyển thẳng sang Bước 2 (Phục hồi ảnh).",
            reference_index=0,
            reference_image=ref,
            merged_image=ref.copy(),
            stats={"keypoints_per_image": [], "raw_matches": 0, "filtered_matches": 0, "inliers": 0, "inlier_ratio": 1.0, "overlap_ratio": 1.0, "detector": detector},
            visuals={},
        )

    feat_extractor, norm_type = _create_detector(detector)
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)

    ref_idx = 1 if len(images) == 3 else 0
    ref_img = images[ref_idx]
    rh, rw = ref_img.shape[:2]

    keypoints: list[tuple[cv2.KeyPoint, ...]] = []
    descriptors: list[np.ndarray | None] = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        kp, des = feat_extractor.detectAndCompute(gray, None)
        keypoints.append(kp or ())
        descriptors.append(des)

    kp_counts = [len(k) for k in keypoints]
    raw_panels: list[np.ndarray] = []
    filtered_panels: list[np.ndarray] = []
    inlier_panels: list[np.ndarray] = []

    homographies: dict[int, np.ndarray] = {ref_idx: np.eye(3, dtype=np.float64)}
    warped_quads: list[np.ndarray] = [
        np.array([[0, 0], [rw - 1, 0], [rw - 1, rh - 1], [0, rh - 1]], dtype=np.float32)
    ]

    total_raw = 0
    total_filtered = 0
    total_inliers = 0
    overlaps: list[float] = []
    pair_details: list[dict[str, Any]] = []
    reject_reasons: list[str] = []

    for idx, src_img in enumerate(images):
        if idx == ref_idx:
            continue

        des_src = descriptors[idx]
        des_ref = descriptors[ref_idx]
        if des_src is None or des_ref is None or len(des_src) < 12 or len(des_ref) < 12:
            raw_panels.append(_draw_matches_rgb(src_img, keypoints[idx], ref_img, keypoints[ref_idx], [], (255, 165, 0)))
            filtered_panels.append(_draw_matches_rgb(src_img, keypoints[idx], ref_img, keypoints[ref_idx], [], (56, 189, 248)))
            reject_reasons.append(f"Ảnh #{idx + 1} hoặc ảnh tham chiếu #{ref_idx + 1} có quá ít điểm đặc trưng để ghép.")
            continue

        knn = matcher.knnMatch(des_src, des_ref, k=2)
        raw_top1 = [pair[0] for pair in knn if len(pair) >= 1]
        filtered = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < ratio_thresh * n.distance]

        total_raw += len(raw_top1)
        total_filtered += len(filtered)
        raw_panels.append(_draw_matches_rgb(src_img, keypoints[idx], ref_img, keypoints[ref_idx], raw_top1, (251, 146, 60)))
        filtered_panels.append(_draw_matches_rgb(src_img, keypoints[idx], ref_img, keypoints[ref_idx], filtered, (56, 189, 248)))

        if len(filtered) < 12:
            inlier_panels.append(_draw_matches_rgb(src_img, keypoints[idx], ref_img, keypoints[ref_idx], [], (34, 197, 94)))
            reject_reasons.append(
                f"Cặp ảnh #{idx + 1}→#{ref_idx + 1} chỉ có {len(filtered)} cặp điểm sau lọc tỷ lệ Lowe (cần tối thiểu 12)."
            )
            pair_details.append({"pair": f"{idx + 1}->{ref_idx + 1}", "raw": len(raw_top1), "filtered": len(filtered), "inliers": 0, "inlier_ratio": 0.0, "overlap": 0.0})
            continue

        pts_src = np.float32([keypoints[idx][m.queryIdx].pt for m in filtered]).reshape(-1, 1, 2)
        pts_ref = np.float32([keypoints[ref_idx][m.trainIdx].pt for m in filtered]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(pts_src, pts_ref, cv2.RANSAC, ransac_thresh)

        inlier_matches = (
            [m for m, flag in zip(filtered, mask.ravel().tolist()) if flag]
            if mask is not None
            else []
        )
        n_inliers = len(inlier_matches)
        inlier_ratio = n_inliers / float(max(1, len(filtered)))
        total_inliers += n_inliers
        inlier_panels.append(_draw_matches_rgb(src_img, keypoints[idx], ref_img, keypoints[ref_idx], inlier_matches, (34, 197, 94)))

        if n_inliers < 10 or inlier_ratio < 0.22:
            reject_reasons.append(
                f"Cặp ảnh #{idx + 1}→#{ref_idx + 1} không khớp hình học (inliers={n_inliers}, tỷ lệ={inlier_ratio * 100:.1f}%; yêu cầu >=10 và >=22%). Hai ảnh có thể thuộc hai cảnh khác nhau."
            )
            pair_details.append({"pair": f"{idx + 1}->{ref_idx + 1}", "raw": len(raw_top1), "filtered": len(filtered), "inliers": n_inliers, "inlier_ratio": round(inlier_ratio, 3), "overlap": 0.0})
            continue

        ok_geom, geom_reason, quad, overlap_ratio = _check_homography_geometry(H, src_img.shape[:2], ref_img.shape[:2])
        pair_details.append(
            {
                "pair": f"{idx + 1}->{ref_idx + 1}",
                "raw": len(raw_top1),
                "filtered": len(filtered),
                "inliers": n_inliers,
                "inlier_ratio": round(inlier_ratio, 3),
                "overlap": round(overlap_ratio, 3),
            }
        )
        if not ok_geom or quad is None or H is None:
            reject_reasons.append(f"Cặp ảnh #{idx + 1}→#{ref_idx + 1}: {geom_reason}")
            continue

        homographies[idx] = H
        warped_quads.append(quad)
        overlaps.append(overlap_ratio)

    mean_inlier_ratio = total_inliers / float(max(1, total_filtered))
    min_overlap = min(overlaps) if overlaps else 0.0
    stats = {
        "keypoints_per_image": kp_counts,
        "raw_matches": total_raw,
        "filtered_matches": total_filtered,
        "inliers": total_inliers,
        "inlier_ratio": round(mean_inlier_ratio, 4),
        "overlap_ratio": round(min_overlap, 4),
        "detector": detector.upper(),
        "pairs": pair_details,
    }

    visuals: dict[str, np.ndarray] = {}
    if raw_panels:
        visuals["raw_matches"] = _vstack_visuals(raw_panels)
    if filtered_panels:
        visuals["filtered_matches"] = _vstack_visuals(filtered_panels)
    if inlier_panels:
        visuals["inliers"] = _vstack_visuals(inlier_panels)

    if reject_reasons:
        return AlignmentResult(
            status="rejected",
            reason=" ".join(reject_reasons) + f" Bạn có thể chọn tiếp tục Bước 2 chỉ với ảnh tham chiếu (#{ref_idx + 1}).",
            reference_index=ref_idx,
            reference_image=ref_img.copy(),
            merged_image=None,
            stats=stats,
            visuals=visuals,
        )

    # Compute shared bounding canvas
    all_corners = np.vstack(warped_quads)
    min_x, min_y = np.floor(all_corners.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(all_corners.max(axis=0)).astype(int)
    canvas_w = int(max_x - min_x + 1)
    canvas_h = int(max_y - min_y + 1)
    if canvas_w > MAX_CANVAS_DIM or canvas_h > MAX_CANVAS_DIM:
        return AlignmentResult(
            status="rejected",
            reason=f"Khung ghép tổng hợp ({canvas_w}x{canvas_h}px) vượt ngưỡng an toàn {MAX_CANVAS_DIM}px.",
            reference_index=ref_idx,
            reference_image=ref_img.copy(),
            merged_image=None,
            stats=stats,
            visuals=visuals,
        )

    offset_T = np.array([[1.0, 0.0, float(-min_x)], [0.0, 1.0, float(-min_y)], [0.0, 0.0, 1.0]], dtype=np.float64)

    warped_images: list[np.ndarray] = []
    warped_masks: list[np.ndarray] = []
    for idx, img in enumerate(images):
        M = offset_T @ homographies[idx]
        w_img = cv2.warpPerspective(img, M, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        src_mask = np.full(img.shape[:2], 255, dtype=np.uint8)
        w_mask = cv2.warpPerspective(src_mask, M, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # Erode 1px on non-reference warped boundaries to eliminate bilinear dark fringe
        if idx != ref_idx:
            w_mask = cv2.erode(w_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        warped_images.append(w_img)
        warped_masks.append(w_mask)

    # Gain-compensate non-reference views against reference in overlap area
    ref_warped = warped_images[ref_idx]
    ref_mask = warped_masks[ref_idx]
    for idx in range(len(images)):
        if idx != ref_idx:
            warped_images[idx] = _gain_compensate(warped_images[idx], warped_masks[idx], ref_warped, ref_mask)

    count_map = np.sum([(m > 0).astype(np.uint8) for m in warped_masks], axis=0)
    visuals["warp_overlay"] = _build_warp_overlay_vis(warped_images, warped_masks)
    visuals["valid_mask"] = _build_valid_mask_vis(count_map)

    # Distance-transform feather blending
    blended = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    weight_sum = np.zeros((canvas_h, canvas_w, 1), dtype=np.float32)
    for w_img, w_mask in zip(warped_images, warped_masks):
        valid = (w_mask > 0).astype(np.uint8)
        dist = cv2.distanceTransform(valid, cv2.DIST_L2, 5).astype(np.float32)
        w = np.where(valid > 0, (dist ** 1.5) + 1e-4, 0.0)[..., None]
        blended += w_img.astype(np.float32) * w
        weight_sum += w

    valid_union = count_map > 0
    merged = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    merged[valid_union] = np.clip(np.round(blended[valid_union] / weight_sum[valid_union]), 0, 255).astype(np.uint8)

    # Crop tightly to bounding box of valid pixels
    ys, xs = np.where(valid_union)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    merged_cropped = merged[y0:y1, x0:x1].copy()

    return AlignmentResult(
        status="accepted",
        reason=(
            f"Căn chỉnh và ghép thành công {len(images)} ảnh quanh ảnh tham chiếu #{ref_idx + 1} "
            f"({total_inliers} cặp inlier, tỷ lệ giữ lại {mean_inlier_ratio * 100:.1f}%, vùng chồng lấp tối thiểu {min_overlap * 100:.1f}%)."
        ),
        reference_index=ref_idx,
        reference_image=ref_img.copy(),
        merged_image=merged_cropped,
        stats=stats,
        visuals=visuals,
    )
