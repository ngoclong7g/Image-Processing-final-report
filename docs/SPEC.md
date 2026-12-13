# V1 Specification — Intelligent Media Restoration & Semantic Archiving Studio

## 1. Problem & Why
Users capture 1 to 3 overlapping photographs of a scene under sensor noise and slight camera pose shifts. They need a single browser-operated studio to stitch overlapping views, remove noise while comparing classical vs. deep restoration quantitatively, apply portrait-style depth effects while preserving the clean restored image, and archive/retrieve scenes later using Vietnamese or English natural-language descriptions.

## 2. Goals, Non-Goals & Out of Scope
- **Goals (V1):**
  - Sequential 4-stage pipeline operated 100% in the browser (`Step 1 -> Step 2 -> Step 3 -> Step 4`), where the output of step $N$ feeds step $N+1$.
  - Built-in royalty-free sample scenes enabling 1-click end-to-end runs and explicit error-case demonstrations.
  - GPU acceleration on NVIDIA GTX 1650 (4 GB VRAM) via PyTorch CUDA with automatic CPU fallback.
  - Persistent disk archive with ZIP export, ZIP import, and full vector index rebuild after restart.
- **Out of Scope (Deferred):**
  - Multi-user authentication, cloud database backends, video stream restoration, and training models from scratch.

## 3. Observable Behavior / User Stories
1. **Single-Image & Multi-View Alignment (Step 1):** Upload 1–3 images (or pick a built-in sample). Single images pass cleanly to Step 2. Multi-view uploads (2–3 images) run SIFT/ORB matching, Lowe ratio filtering, RANSAC Homography, geometric validation (`accepted` / `rejected` + Vietnamese reason), and feather-blended stitching. Visual diagnostics render raw matches, filtered matches, RANSAC inliers, warp overlay, and valid pixel mask. When `rejected`, the user can continue Step 2 using only the reference image.
2. **Image Denoising Restoration (Step 2):** Focuses on **Image Denoising**. Compares degraded input vs. Classical Baseline (Non-Local Means / Bilateral Filter) vs. Pretrained 20-layer Color Blind DnCNN. Supports clicking/selecting an ROI detail crop synced across all three views. When a clean ground-truth reference (`clean_gt`) is provided (or synthetic noise is injected), computes PSNR/SSIM and colorized amplified error maps.
3. **Depth-Aware Portrait Processing (Step 3):** Estimates relative depth via `Depth-Anything-V2-Small-hf`, generates an edge-refined soft feathered foreground mask and object boundary overlay, and composites variable-strength portrait bokeh + optional background desaturation. Saves `restored.png` and `depth_effect.png` separately.
4. **Multilingual Semantic Archive & Search (Step 4):** Uses one unified dual-encoder vision–language model (`google/siglip-base-patch16-256-multilingual`) for both image and text vectors, supporting **Tiếng Việt (`vi`)** and **English (`en`)**. Defaults indexing to `restored.png`, returns ranked scenes with similarity scores, rejects empty queries cleanly, exports session/collection ZIPs, and rebuilds `index.npz` on import or after server restart.

## 4. Highest Test Seams
- **Core pipeline seams:** `studio.alignment.align_and_stitch`, `studio.restoration.restore_image`, `studio.depth_effects.estimate_depth` + `apply_depth_effect`, `studio.semantic_archive.SemanticArchive`.
- **HTTP API seam:** FastAPI `TestClient(studio.app.app)` exercising all 4 steps, error responses, and ZIP export/import.

## 5. 3-Tier Boundaries
- **Always:** Preserve `final-project (2).pdf`; keep internal numpy arrays RGB `uint8`; validate upload count (`1..3`), empty queries, and ZIP entry paths; stay within 4 GB VRAM via `float16` + OOM CPU fallback.
- **Ask first:** Changing primary degradation focus or adding external cloud hosting dependencies.
- **Never:** Delete uncommitted user files; mix two unrelated models for image vs. text embeddings; silently bypass geometric rejection checks.

## 6. Verifiable Acceptance Criteria
- `pytest tests -v` passes with `0` failures across all 5 test suites (`test_alignment`, `test_restoration`, `test_depth_effects`, `test_semantic_archive`, `test_api_e2e`).
- Built-in 3-view sample (`astronaut_3view`) runs start-to-finish across all 4 steps in the browser with live interactive controls.
- Error scenarios (`error_different_scenes` -> `rejected` + reference fallback; empty query -> HTTP `422`) surface clear Vietnamese recovery guidance.
- Deleting `data/archive/index.npz` and calling rebuild restores identical semantic search rankings.
