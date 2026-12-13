# Intelligent Media Restoration & Semantic Archiving Studio

Đồ án cuối kỳ học phần **Nhập môn Xử lý Ảnh và Video** — ứng dụng web 4 bước nối tiếp trên trình duyệt cho phép căn chỉnh & ghép ảnh cùng cảnh, phục hồi ảnh khử nhiễu (so sánh cổ điển vs. học sâu), xử lý hiệu ứng theo chiều sâu (chế độ chân dung) và lưu trữ/tìm kiếm cảnh bằng câu mô tả đa ngôn ngữ (Tiếng Việt & Tiếng Anh).

---

## 1. Kiến trúc hệ thống & Lựa chọn kỹ thuật

Ứng dụng gồm backend **FastAPI** phục vụ REST API và giao diện web **Studio SPA** (HTML/CSS/JS thuần, không cần Node.js):

| Bước | Module | Phương pháp / Mô hình | Đầu ra & Trực quan hóa |
|---|---|---|---|
| **Bước 1: Căn chỉnh & Hợp nhất** | `studio/alignment.py` | OpenCV SIFT (tùy chọn ORB) + `BFMatcher` (Lowe ratio) + `RANSAC` Homography + cổng kiểm tra hình học + bù sáng & distance-transform feather blending | Trạng thái `accepted`/`rejected`/`single_passthrough` kèm lý do; hiển thị cặp điểm trước lọc, sau lọc, `inliers`, ảnh chồng sau warp, vùng pixel hợp lệ; hỗ trợ tiếp tục bằng ảnh tham chiếu nếu ghép thất bại |
| **Bước 2: Phục hồi ảnh (Khử nhiễu)** | `studio/restoration.py` | **Kiểu hỏng chính: Nhiễu ảnh (Denoising)**.<br>• **Baseline cổ điển:** Non-Local Means (`fastNlMeansDenoisingColored`) hoặc Bilateral Filter.<br>• **Nhóm chọn:** Mô hình học sâu **20-layer Color Blind DnCNN** (`cszn/KAIR`, `dncnn_color_blind.pth`, 2.55 MB) | So sánh 3 cột (Nhiễu / Baseline / DnCNN), vùng zoom chi tiết ROI đồng bộ (click trực tiếp lên ảnh để dời khung), bảng **PSNR/SSIM** và bản đồ sai khác **Inferno Error Heatmap** khi có ảnh sạch |
| **Bước 3: Xử lý theo chiều sâu** | `studio/depth_effects.py` | **Depth-Anything-V2-Small** (`depth-anything/Depth-Anything-V2-Small-hf`, 94.6 MB) + Soft Feathered Mask (edge-preserving bilateral) + Multi-strata Portrait Bokeh | Bản đồ độ sâu, vùng chọn mềm, biên đối tượng, ảnh có hiệu ứng (chỉnh trực tiếp cường độ mờ, ngưỡng nét, độ mềm mép chuyển, giảm bão hòa nền); **lưu riêng** `restored.png` và `depth_effect.png` |
| **Bước 4: Lưu trữ & Tìm kiếm ngữ nghĩa** | `studio/semantic_archive.py` | **Multilingual SigLIP** (`google/siglip-base-patch16-256-multilingual`) — **một mô hình ảnh–văn bản đồng nhất** cho cả Image Encoder và Text Encoder | Mặc định lập chỉ mục từ **ảnh đã phục hồi** (`restored.png`); trả về danh sách cảnh kèm điểm tương đồng; xuất/nhập gói `.zip` và dựng lại chỉ mục (`rebuild_index`) sau khi khởi động lại app |

### Ngôn ngữ truy vấn hỗ trợ ở Bước 4
- **Tiếng Việt (`vi`)** — ví dụ: *"nữ phi hành gia mặc đồ bảo hộ màu cam"*, *"tách cà phê espresso đặt trên đĩa"*, *"chú mèo lông màu cam"*.
- **English (`en`)** — ví dụ: *"portrait of an astronaut in an orange suit"*, *"a rocket standing on a launchpad at night"*.

---

## 2. Hướng dẫn cài đặt & chạy local

### Yêu cầu môi trường
- Python **3.12** (khuyến nghị dùng Conda environment `xulianh`).
- RAM `>= 8 GB` (chạy mượt trên CPU, hoặc tự động tăng tốc nếu cài PyTorch CUDA cho GPU NVIDIA như GTX 1650 4 GB VRAM).

### Bước 1: Cài đặt thư viện
```powershell
conda activate xulianh
pip install -r requirements.txt
```

*(Tùy chọn tăng tốc GPU NVIDIA GTX 1650 — ứng dụng tự động nhận diện CUDA và fallback sang CPU nếu tràn VRAM):*
```powershell
pip install --upgrade --force-reinstall torch==2.7.1+cu126 torchvision==0.22.1+cu126 --index-url https://download.pytorch.org/whl/cu126 --retries 20 --timeout 120
```

### Bước 2: Tải trước trọng số 3 mô hình AI
```powershell
python scripts/download_models.py
```
Script sẽ tự động tải và kiểm tra 3 mô hình:
1. `models_cache/dncnn_color_blind.pth` (2.68 MB, nguồn `cszn/KAIR` v1.0 release).
2. `depth-anything/Depth-Anything-V2-Small-hf` (~95 MB, cache tự động bởi HuggingFace Hub).
3. `google/siglip-base-patch16-256-multilingual` (~1.4 GB, cache tự động bởi HuggingFace Hub).

### Bước 3: Sinh bộ dữ liệu mẫu (nếu chưa có trong `data/samples/`)
```powershell
python scripts/generate_samples.py
```

### Bước 4: Khởi chạy ứng dụng web
```powershell
uvicorn studio.app:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại địa chỉ: **http://127.0.0.1:8000**

---

## 3. Bộ dữ liệu mẫu & Nguồn ảnh (Attribution)

Toàn bộ 5 bộ dữ liệu mẫu trong `data/samples/` (mô tả tại `data/samples/manifest.json`) được tạo có kiểm soát từ các ảnh khoa học chuẩn **Public Domain / CC0** đi kèm thư viện `scikit-image`:
- **`astronaut_3view`** (3 góc chụp chồng lấp + nhiễu $\sigma=22$ + ảnh sạch): NASA Public Domain (Eileen Collins, `skimage.data.astronaut`).
- **`coffee_2view`** (2 góc chụp chồng lấp + nhiễu $\sigma=22$ + ảnh sạch): Rachel Michetti, CC0 (`skimage.data.coffee`).
- **`rocket_single`** (ảnh đơn + nhiễu $\sigma=25$ + ảnh sạch): SpaceX, CC0 (`skimage.data.rocket`).
- **`cat_single`** (ảnh đơn + nhiễu $\sigma=24$ + ảnh sạch): Stefan van der Walt, CC0 (`skimage.data.chelsea`).
- **`error_different_scenes`** (2 ảnh khác cảnh: Mèo + Tên lửa): dùng để kiểm thử trạng thái `rejected` và luồng khôi phục bằng ảnh tham chiếu.

---

## 4. Kiểm thử tự động (Automated Tests)

Chạy toàn bộ bộ kiểm thử đơn vị và End-to-End API:
```powershell
python -m pytest tests -v
```
Bộ test kiểm tra:
- `tests/test_alignment.py`: ghép 3 ảnh, ghép 2 ảnh, từ chối 2 ảnh khác cảnh + fallback, chế độ ảnh đơn, lỗi số lượng ảnh.
- `tests/test_restoration.py`: nạp trọng số DnCNN (`strict=True`), cải thiện PSNR/SSIM trên ảnh nhiễu, đồng bộ ROI crop, căn chỉnh ảnh sạch khác kích thước sau khi ghép.
- `tests/test_depth_effects.py`: chuẩn hóa bản đồ độ sâu `[0, 1]`, kiểm chứng mép chuyển mềm (soft mask feathering), làm mờ hậu cảnh giữ nét chủ thể.
- `tests/test_semantic_archive.py`: mặc định lập chỉ mục từ ảnh phục hồi, từ chối truy vấn trống, chặn ZIP-Slip traversal, tìm kiếm Tiếng Việt & Tiếng Anh bằng SigLIP đồng nhất, xuất `.zip` và dựng lại chỉ mục sau khi xóa `index.npz`.
- `tests/test_api_e2e.py`: chạy trọn vẹn 4 bước qua HTTP API + các tình huống lỗi và khôi phục.

---

## 5. Hạn chế quan sát được (Observed Limitations)

1. **Giới hạn Homography phẳng (Bước 1):** Phép biến đổi Homography hoạt động tốt nhất khi cảnh có độ sâu tương đối xa hoặc camera chủ yếu xoay quanh tâm quang học; nếu camera dịch chuyển tịnh tiến mạnh với vật thể rất gần (thị sai lớn), vùng biên ghép có thể xuất hiện bóng mờ nhẹ (ghosting).
2. **Độ sâu tương đối đơn ảnh (Bước 3):** `Depth-Anything-V2-Small` ước lượng độ sâu tương đối từ 1 ảnh nên với các vùng trong suốt (kính), bề mặt phản chiếu hoặc chi tiết tóc mảnh, người dùng cần tinh chỉnh nhẹ thanh trượt *Ngưỡng chủ thể* và *Độ mềm mép chuyển*.
3. **Chênh lệch độ sáng và tải mô hình lần đầu:** Lần tải mô hình `google/siglip-base-patch16-256-multilingual` đầu tiên cần dung lượng ~1.4 GB và mạng ổn định; trên CPU thời gian xử lý mỗi lượt khử nhiễu/độ sâu khoảng 0.5–2 giây cho ảnh `<= 1280px` (nhanh hơn đáng kể khi dùng GPU CUDA).
4. **Kho ảnh quy mô lớn:** Chỉ mục vector hiện lưu bằng `NumPy` (`index.npz`) và nhân ma trận trực tiếp — tối ưu cho bộ sưu tập đồ án hàng trăm đến vài nghìn ảnh; với quy mô hàng triệu ảnh cần chuyển sang FAISS/ANN index.

---

## 6. Bảng đóng góp thành viên (Nhóm 3 sinh viên)

| STT | Họ và tên | MSSV | Phân công công việc | Tỷ lệ đóng góp |
|---|---|---|---|---|
| 1 | *(Điền tên TV 1)* | *(MSSV)* | Bước 1 (Căn chỉnh & ghép ảnh), Bộ dữ liệu mẫu & Kiểm thử | 33.3% |
| 2 | *(Điền tên TV 2)* | *(MSSV)* | Bước 2 (Phục hồi ảnh DnCNN vs. Baseline) & Bước 3 (Depth Bokeh) | 33.3% |
| 3 | *(Điền tên TV 3)* | *(MSSV)* | Bước 4 (Semantic Archive SigLIP), Giao diện Web FastAPI, Báo cáo & Slides | 33.3% |
