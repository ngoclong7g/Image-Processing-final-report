"""Generate curated, royalty-free sample scenes from skimage.data photographs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage import data as skdata

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


def _save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").save(path, format="PNG")


def _add_sensor_noise(
    img: np.ndarray,
    rng: np.random.Generator,
    sigma: float = 22.0,
    gain: float = 1.0,
) -> np.ndarray:
    f = img.astype(np.float32) * gain
    noisy = f + rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def _extract_perspective_view(
    full_img: np.ndarray,
    src_quad: np.ndarray,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    dst_rect = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_quad.astype(np.float32), dst_rect)
    return cv2.warpPerspective(
        full_img,
        H,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def generate_all() -> dict:
    rng = np.random.default_rng(42)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    manifest_items = []

    # 1. Flagship 3-view overlapping scene: Astronaut portrait (NASA Public Domain)
    astro_raw = skdata.astronaut()  # 512x512 RGB
    astro_hi = cv2.resize(astro_raw, (768, 768), interpolation=cv2.INTER_CUBIC)
    view_w, view_h = 520, 620

    # Left, Center (reference), Right overlapping quads (~65-75% overlap, slight tilt)
    q_left = np.array([[22, 68], [548, 56], [534, 694], [12, 680]], dtype=np.float32)
    q_center = np.array([[124, 74], [644, 74], [644, 694], [124, 694]], dtype=np.float32)
    q_right = np.array([[224, 58], [748, 72], [754, 684], [238, 698]], dtype=np.float32)

    v1 = _add_sensor_noise(_extract_perspective_view(astro_hi, q_left, view_w, view_h), rng, sigma=22.0, gain=0.96)
    v2 = _add_sensor_noise(_extract_perspective_view(astro_hi, q_center, view_w, view_h), rng, sigma=22.0, gain=1.00)
    v3 = _add_sensor_noise(_extract_perspective_view(astro_hi, q_right, view_w, view_h), rng, sigma=22.0, gain=1.03)

    d_astro = SAMPLES_DIR / "astronaut_3view"
    _save_png(v1, d_astro / "view_1.png")
    _save_png(v2, d_astro / "view_2.png")
    _save_png(v3, d_astro / "view_3.png")
    _save_png(astro_hi, d_astro / "clean_gt.png")
    manifest_items.append(
        {
            "id": "astronaut_3view",
            "title": "Bộ 3 ảnh: Nữ phi hành gia (Full 4 bước)",
            "description": "3 góc chụp chồng lấp có lệch phối cảnh & nhiễu cảm biến (sigma=22) kèm ảnh sạch đối chiếu.",
            "category": "multi_view",
            "views": ["astronaut_3view/view_1.png", "astronaut_3view/view_2.png", "astronaut_3view/view_3.png"],
            "clean_gt": "astronaut_3view/clean_gt.png",
            "expected_alignment": "accepted",
            "source_credit": "NASA Public Domain (Eileen Collins via scikit-image.data.astronaut)",
            "suggested_queries": [
                "nữ phi hành gia mặc đồ bảo hộ màu cam",
                "portrait of an astronaut in an orange spacesuit",
            ],
        }
    )

    # 2. 2-view overlapping scene: Coffee cup on table (CC0)
    coffee_raw = skdata.coffee()  # 400x600 RGB
    coffee_hi = cv2.resize(coffee_raw, (900, 600), interpolation=cv2.INTER_CUBIC)
    cw, ch = 600, 500
    cq_1 = np.array([[28, 42], [634, 52], [622, 554], [20, 544]], dtype=np.float32)
    cq_2 = np.array([[268, 52], [872, 40], [880, 544], [278, 554]], dtype=np.float32)
    coffee_v1 = _add_sensor_noise(_extract_perspective_view(coffee_hi, cq_1, cw, ch), rng, sigma=22.0, gain=0.98)
    coffee_v2 = _add_sensor_noise(_extract_perspective_view(coffee_hi, cq_2, cw, ch), rng, sigma=22.0, gain=1.02)

    d_coffee = SAMPLES_DIR / "coffee_2view"
    _save_png(coffee_v1, d_coffee / "view_1.png")
    _save_png(coffee_v2, d_coffee / "view_2.png")
    _save_png(coffee_hi, d_coffee / "clean_gt.png")
    manifest_items.append(
        {
            "id": "coffee_2view",
            "title": "Bộ 2 ảnh: Tách cà phê espresso",
            "description": "2 ảnh chồng lấp vùng tách cà phê trên đĩa kèm nhiễu (sigma=22) và ảnh sạch.",
            "category": "multi_view",
            "views": ["coffee_2view/view_1.png", "coffee_2view/view_2.png"],
            "clean_gt": "coffee_2view/clean_gt.png",
            "expected_alignment": "accepted",
            "source_credit": "Rachel Michetti, CC0 Public Domain (via scikit-image.data.coffee)",
            "suggested_queries": [
                "tách cà phê espresso đặt trên đĩa",
                "a cup of coffee on a saucer",
            ],
        }
    )

    # 3. Single image + Clean GT: SpaceX Rocket at night (CC0)
    rocket_clean = skdata.rocket()  # 427x640 RGB
    rocket_noisy = _add_sensor_noise(rocket_clean, rng, sigma=25.0)
    d_rocket = SAMPLES_DIR / "rocket_single"
    _save_png(rocket_noisy, d_rocket / "view_1.png")
    _save_png(rocket_clean, d_rocket / "clean_gt.png")
    manifest_items.append(
        {
            "id": "rocket_single",
            "title": "Ảnh đơn: Tên lửa trên bệ phóng ban đêm",
            "description": "1 ảnh nhiễu cao (sigma=25) kèm ảnh gốc sạch để đo PSNR/SSIM và bản đồ sai khác.",
            "category": "single_image",
            "views": ["rocket_single/view_1.png"],
            "clean_gt": "rocket_single/clean_gt.png",
            "expected_alignment": "single_passthrough",
            "source_credit": "SpaceX, CC0 Public Domain (via scikit-image.data.rocket)",
            "suggested_queries": [
                "tên lửa trên bệ phóng vào ban đêm",
                "a rocket standing on a launchpad at night",
            ],
        }
    )

    # 4. Single image + Clean GT: Ginger Cat close-up (CC0)
    cat_clean = skdata.chelsea()  # 300x451 RGB
    cat_hi = cv2.resize(cat_clean, (676, 450), interpolation=cv2.INTER_CUBIC)
    cat_noisy = _add_sensor_noise(cat_hi, rng, sigma=24.0)
    d_cat = SAMPLES_DIR / "cat_single"
    _save_png(cat_noisy, d_cat / "view_1.png")
    _save_png(cat_hi, d_cat / "clean_gt.png")
    manifest_items.append(
        {
            "id": "cat_single",
            "title": "Ảnh đơn: Chân dung chú mèo lông cam",
            "description": "Ảnh cận cảnh mèo có nhiễu (sigma=24) kèm ảnh gốc sạch — minh họa hiệu ứng xóa phông & tìm ảnh.",
            "category": "single_image",
            "views": ["cat_single/view_1.png"],
            "clean_gt": "cat_single/clean_gt.png",
            "expected_alignment": "single_passthrough",
            "source_credit": "Stefan van der Walt, CC0 Public Domain (via scikit-image.data.chelsea)",
            "suggested_queries": [
                "chú mèo lông màu cam nhìn gần",
                "close-up portrait of an orange cat",
            ],
        }
    )

    # 5. Error case: Two completely unrelated scenes (should REJECT alignment!)
    d_err = SAMPLES_DIR / "error_different_scenes"
    _save_png(cat_hi, d_err / "view_1.png")
    _save_png(rocket_clean, d_err / "view_2.png")
    manifest_items.append(
        {
            "id": "error_different_scenes",
            "title": "Tình huống lỗi: 2 ảnh khác cảnh (Mèo + Tên lửa)",
            "description": "Kiểm thử từ chối căn chỉnh (rejected) khi ảnh không cùng cảnh và khôi phục bằng ảnh tham chiếu.",
            "category": "error_case",
            "views": ["error_different_scenes/view_1.png", "error_different_scenes/view_2.png"],
            "clean_gt": None,
            "expected_alignment": "rejected",
            "source_credit": "Combined CC0 samples (chelsea + rocket via scikit-image)",
            "suggested_queries": [],
        }
    )

    manifest = {
        "version": "1.0",
        "license_note": "All sample images are derived from Public Domain / CC0 standard scientific photographs shipped with scikit-image.",
        "samples": manifest_items,
    }
    (SAMPLES_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    manifest = generate_all()
    print(f"Generated {len(manifest['samples'])} sample sets in {SAMPLES_DIR}")
    for s in manifest["samples"]:
        print(f"  - {s['id']} ({len(s['views'])} view(s), expected={s['expected_alignment']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
