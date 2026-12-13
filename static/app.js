/* Interactive 4-Step Studio SPA Controller */

const state = {
  sessionId: null,
  step1: null,
  step2: null,
  step3: null,
  step1ActiveTab: "merged",
  depthTimer: null,
};

const $ = (id) => document.getElementById(id);

function showLoading(msg = "Đang xử lý...") {
  $("loading-text").textContent = msg;
  $("loading-overlay").classList.remove("hidden");
}

function hideLoading() {
  $("loading-overlay").classList.add("hidden");
}

function showAlert(title, message, type = "info", hint = "") {
  const box = $("alert-box");
  box.className = `alert ${type}`;
  $("alert-title").textContent = title;
  $("alert-message").textContent = message;
  $("alert-hint").textContent = hint || "";
  box.classList.remove("hidden");
}

function hideAlert() {
  $("alert-box").classList.add("hidden");
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  const contentType = res.headers.get("content-type") || "";
  let data = null;
  if (contentType.includes("application/json")) {
    data = await res.json();
  }
  if (!res.ok) {
    const msg = (data && (data.message || data.detail)) || `Lỗi HTTP ${res.status}`;
    const hint = (data && data.hint) || "";
    const err = new Error(msg);
    err.hint = hint;
    throw err;
  }
  return data;
}

function switchStep(stepNum) {
  for (let i = 1; i <= 4; i++) {
    $(`tab-step-${i}`).classList.toggle("active", i === stepNum);
    $(`panel-step-${i}`).classList.toggle("active", i === stepNum);
  }
}

/* ======================== STATUS & SAMPLES ======================== */
async function refreshStatus() {
  try {
    const st = await apiFetch("/api/status");
    const dev = st.device;
    const devPill = $("pill-device");
    devPill.textContent =
      dev.device === "cuda"
        ? `GPU: ${dev.name} (${dev.vram_mb} MB)`
        : `Thiết bị: ${dev.name}`;
    devPill.className = `pill ${dev.device === "cuda" ? "pill-ok" : ""}`;

    const m = st.models;
    const readyCount = [m.dncnn, m.depth_anything, m.siglip_multilingual].filter(Boolean).length;
    const modPill = $("pill-models");
    modPill.textContent = `Mô hình: ${readyCount}/3 sẵn sàng`;
    modPill.className = `pill ${readyCount === 3 ? "pill-ok" : "pill-warn"}`;

    $("pill-langs").textContent = `Tìm kiếm: ${st.supported_languages.join(" & ")}`;
    $("pill-archive").textContent = `Kho ảnh: ${st.archive_count} cảnh`;

    const bar = $("sample-bar");
    bar.innerHTML = "";
    (st.samples || []).forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `sample-btn ${s.category === "error_case" ? "sample-error" : ""}`;
      btn.dataset.sampleId = s.id;
      btn.innerHTML = `<strong>${escapeHtml(s.title)}</strong><span>${escapeHtml(s.description)}</span>`;
      btn.addEventListener("click", () => startSessionFromSample(s.id));
      bar.appendChild(btn);
    });
  } catch (err) {
    showAlert("Lỗi kết nối hệ thống", err.message, "error", err.hint);
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

/* ======================== STEP 1: ALIGNMENT ======================== */
async function startSessionFromSample(sampleId) {
  hideAlert();
  const fd = new FormData();
  fd.append("sample_id", sampleId);
  fd.append("detector", $("detector-select").value);
  fd.append("ratio_thresh", $("ratio-input").value);
  fd.append("ransac_thresh", $("ransac-input").value);
  await runStep1(fd, `Đang nạp và căn chỉnh bộ mẫu "${sampleId}"...`);
}

async function runStep1(formData, loadingText) {
  showLoading(loadingText);
  try {
    const data = await apiFetch("/api/session/start", { method: "POST", body: formData });
    state.sessionId = data.session_id;
    state.step1 = data;
    state.step2 = null;
    state.step3 = null;

    $("step2-results").classList.add("hidden");
    $("step3-results").classList.add("hidden");
    $("tab-step-3").disabled = true;
    $("btn-archive-save").disabled = true;
    $("archive-title").value = data.source_label || "";

    renderStep1(data);
    if (data.status === "rejected") {
      showAlert(
        "Bước 1 bị từ chối (Rejected)",
        data.reason,
        "error",
        "Bạn có thể xem cặp điểm chẩn đoán bên dưới hoặc nhấn nút 'Tiếp tục Bước 2 chỉ với ảnh tham chiếu' để tiếp tục quy trình."
      );
    } else {
      showAlert("Bước 1 hoàn tất", data.reason, "success");
    }
  } catch (err) {
    showAlert("Lỗi đầu vào Bước 1", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

function renderStep1(data) {
  $("step1-results").classList.remove("hidden");
  const badge = $("step1-badge");
  badge.className = `badge ${data.status}`;
  badge.textContent =
    data.status === "accepted"
      ? "ACCEPTED"
      : data.status === "rejected"
      ? "REJECTED"
      : "ẢNH ĐƠN";

  $("step1-reason").textContent = data.reason;

  const st = data.stats || {};
  const statsItems = [
    ["Trạng thái", data.status.toUpperCase()],
    ["Ảnh tham chiếu", `#${(data.reference_index || 0) + 1}`],
    ["Matches trước lọc", st.raw_matches ?? 0],
    ["Matches sau lọc", st.filtered_matches ?? 0],
    ["RANSAC Inliers", st.inliers ?? 0],
    ["Tỷ lệ Inlier", `${((st.inlier_ratio || 0) * 100).toFixed(1)}%`],
    ["Vùng chồng lấp", `${((st.overlap_ratio || 0) * 100).toFixed(1)}%`],
    ["Ảnh sạch GT", data.has_clean_gt ? "Có" : "Không"],
  ];
  $("step1-stats").innerHTML = statsItems
    .map(([k, v]) => `<div class="stat-box"><div class="k">${k}</div><div class="v">${v}</div></div>`)
    .join("");

  $("btn-use-reference").classList.toggle("hidden", data.status !== "rejected");
  $("btn-goto-step2").classList.toggle("hidden", !data.ready_for_restore);
  $("tab-step-2").disabled = !data.ready_for_restore;

  // Enable/disable visual tabs based on available visuals
  document.querySelectorAll("#step1-visual-tabs .vtab").forEach((btn) => {
    const key = btn.dataset.target;
    const hasImg = key === "merged" ? Boolean(data.merged_image_url || data.reference_image_url) : Boolean(data.visuals && data.visuals[key]);
    btn.disabled = !hasImg;
    btn.style.opacity = hasImg ? "1" : "0.4";
  });

  selectStep1Visual(data.status === "rejected" && data.visuals?.raw_matches ? "raw_matches" : "merged");
}

function selectStep1Visual(key) {
  if (!state.step1) return;
  state.step1ActiveTab = key;
  document.querySelectorAll("#step1-visual-tabs .vtab").forEach((b) => {
    b.classList.toggle("active", b.dataset.target === key);
  });

  const url =
    key === "merged"
      ? state.step1.merged_image_url || state.step1.reference_image_url
      : state.step1.visuals?.[key];
  if (url) {
    $("step1-main-img").src = url;
  }
  $("step1-mask-legend").classList.toggle("hidden", key !== "valid_mask");
}

async function handleUseReference() {
  if (!state.sessionId) return;
  showLoading("Đang chuyển sang chế độ ảnh tham chiếu...");
  try {
    const res = await apiFetch(`/api/session/${state.sessionId}/use-reference`, { method: "POST" });
    state.step1.ready_for_restore = true;
    $("tab-step-2").disabled = false;
    $("btn-goto-step2").classList.remove("hidden");
    $("btn-use-reference").classList.add("hidden");
    showAlert("Đã kích hoạt ảnh tham chiếu", res.message, "success");
    switchStep(2);
    await runStep2();
  } catch (err) {
    showAlert("Lỗi chuyển ảnh tham chiếu", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

/* ======================== STEP 2: RESTORATION ======================== */
async function runStep2() {
  if (!state.sessionId) return;
  hideAlert();
  showLoading("Đang khử nhiễu (Baseline cổ điển + DnCNN 20 lớp)...");
  try {
    const body = {
      baseline_method: $("baseline-method").value,
      baseline_strength: parseFloat($("baseline-strength").value),
      synthetic_noise_sigma: parseFloat($("synthetic-sigma").value),
    };
    const data = await apiFetch(`/api/session/${state.sessionId}/restore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    state.step2 = data;
    renderStep2(data);
    $("tab-step-3").disabled = false;
    $("btn-goto-step3").classList.remove("hidden");
    showAlert("Bước 2 hoàn tất", "Đã khử nhiễu và đồng bộ vùng soi chi tiết ROI giữa ảnh hỏng, Baseline cổ điển và DnCNN.", "success");
  } catch (err) {
    showAlert("Lỗi Bước 2 (Phục hồi ảnh)", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

function renderStep2(data) {
  $("step2-results").classList.remove("hidden");
  $("cap-s2-baseline").textContent =
    data.baseline_method === "bilateral" ? "2. Baseline cổ điển (Bilateral Filter)" : "2. Baseline cổ điển (Non-Local Means)";

  $("img-s2-degraded").src = data.degraded_url;
  $("img-s2-baseline").src = data.baseline_url;
  $("img-s2-deep").src = data.deep_url;

  updateRoiUI(data.roi, data.image_size, data.crops);

  $("gt-alignment-note").textContent = data.gt_alignment_note || "";
  if (data.metrics && data.error_maps) {
    $("step2-metrics-wrap").classList.remove("hidden");
    const rows = [
      { label: "Ảnh đầu vào (Nhiễu)", m: data.metrics.degraded, best: false },
      { label: `Baseline cổ điển (${data.baseline_method.toUpperCase()})`, m: data.metrics.baseline, best: false },
      { label: "DnCNN 20 lớp (Nhóm chọn)", m: data.metrics.deep, best: data.metrics.deep.psnr >= data.metrics.baseline.psnr },
    ];
    $("step2-metrics-body").innerHTML = rows
      .map(
        (r) =>
          `<tr class="${r.best ? "best-row" : ""}"><td>${r.label}</td><td>${r.m.psnr.toFixed(2)} dB</td><td>${r.m.ssim.toFixed(4)}</td></tr>`
      )
      .join("");
    $("err-degraded").src = data.error_maps.degraded_err;
    $("err-baseline").src = data.error_maps.baseline_err;
    $("err-deep").src = data.error_maps.deep_err;
  } else {
    $("step2-metrics-wrap").classList.add("hidden");
  }
}

function updateRoiUI(roi, imgSize, crops) {
  const [x, y, w, h] = roi;
  const [imgW, imgH] = imgSize;
  $("roi-coords-label").textContent = `ROI: x=${x}, y=${y}, ${w}×${h}px`;

  const box = $("roi-box-overlay");
  box.style.left = `${(x / imgW) * 100}%`;
  box.style.top = `${(y / imgH) * 100}%`;
  box.style.width = `${(w / imgW) * 100}%`;
  box.style.height = `${(h / imgH) * 100}%`;

  $("crop-degraded").src = crops.degraded_crop;
  $("crop-baseline").src = crops.baseline_crop;
  $("crop-deep").src = crops.deep_crop;

  if (crops.clean_crop) {
    $("crop-clean-wrap").classList.remove("hidden");
    $("crop-clean").src = crops.clean_crop;
  } else {
    $("crop-clean-wrap").classList.add("hidden");
  }
}

async function handleRoiClick(ev) {
  if (!state.sessionId || !state.step2) return;
  const imgEl = $("img-s2-degraded");
  const rect = imgEl.getBoundingClientRect();
  if (!rect.width || !rect.height) return;

  const [imgW, imgH] = state.step2.image_size;
  const [, , roiW, roiH] = state.step2.roi;
  const clickX = ((ev.clientX - rect.left) / rect.width) * imgW;
  const clickY = ((ev.clientY - rect.top) / rect.height) * imgH;
  const newX = Math.max(0, Math.round(clickX - roiW / 2));
  const newY = Math.max(0, Math.round(clickY - roiH / 2));

  try {
    const res = await apiFetch(`/api/session/${state.sessionId}/roi`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x: newX, y: newY, w: roiW, h: roiH }),
    });
    state.step2.roi = res.roi;
    updateRoiUI(res.roi, state.step2.image_size, res.crops);
  } catch (err) {
    showAlert("Lỗi cập nhật vùng ROI", err.message, "error");
  }
}

/* ======================== STEP 3: DEPTH EFFECTS ======================== */
async function runStep3(silent = false) {
  if (!state.sessionId) return;
  if (!silent) showLoading("Đang ước lượng độ sâu (Depth-Anything-V2-Small) và áp hiệu ứng...");
  try {
    const body = {
      source: $("step2-forward-source").value,
      blur_strength: parseFloat($("depth-blur").value),
      focus_threshold: parseFloat($("depth-thresh").value),
      feather_width: parseFloat($("depth-feather").value),
      bg_desaturate: parseFloat($("depth-desat").value) / 100.0,
      invert_focus: $("depth-invert").checked,
    };
    const data = await apiFetch(`/api/session/${state.sessionId}/depth`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    state.step3 = data;
    $("step3-results").classList.remove("hidden");
    $("img-s3-effect").src = data.depth_effect_url;
    $("img-s3-depth").src = data.depth_vis_url;
    $("img-s3-mask").src = data.soft_mask_vis_url;
    $("img-s3-boundary").src = data.boundary_vis_url;

    $("dl-restored").href = data.restored_url;
    $("dl-effect").href = data.depth_effect_url;
    $("dl-session-zip").href = `/api/session/${state.sessionId}/export`;

    $("btn-goto-step4").classList.remove("hidden");
    $("btn-archive-save").disabled = false;
    if (!silent) {
      showAlert("Bước 3 hoàn tất", "Đã tạo bản đồ độ sâu, vùng chọn mềm, biên đối tượng và lưu tách biệt ảnh phục hồi + ảnh có hiệu ứng.", "success");
    }
  } catch (err) {
    showAlert("Lỗi Bước 3 (Chiều sâu)", err.message, "error", err.hint);
  } finally {
    if (!silent) hideLoading();
  }
}

function scheduleDepthUpdate() {
  if (!state.step3) return;
  clearTimeout(state.depthTimer);
  state.depthTimer = setTimeout(() => runStep3(true), 140);
}

/* ======================== STEP 4: ARCHIVE & SEARCH ======================== */
async function refreshArchiveGallery() {
  try {
    const data = await apiFetch("/api/archive/items");
    $("gallery-count").textContent = data.archive_count;
    $("pill-archive").textContent = `Kho ảnh: ${data.archive_count} cảnh`;
    $("index-status-text").textContent = data.archive_indexed
      ? `Chỉ mục: đồng bộ (${data.archive_count} vector)`
      : "Chỉ mục: cần dựng lại (Rebuild)";

    const grid = $("archive-gallery");
    if (!data.items || data.items.length === 0) {
      grid.innerHTML = `<p class="muted">Kho ảnh đang trống. Hãy lưu phiên hiện tại hoặc nhấn 'Nạp sẵn 4 cảnh mẫu vào kho'.</p>`;
      return;
    }
    grid.innerHTML = data.items
      .map(
        (it) => `
      <div class="gallery-card">
        <div class="gallery-thumbs">
          <img src="${it.restored_url}" alt="Phục hồi" title="Ảnh đã phục hồi" />
          <img src="${it.depth_effect_url}" alt="Hiệu ứng" title="Ảnh hiệu ứng chiều sâu" />
        </div>
        <strong>${escapeHtml(it.title)}</strong>
        <span class="muted">Chỉ mục từ: ${it.index_source === "restored" ? "Ảnh phục hồi" : "Ảnh hiệu ứng"}</span>
      </div>`
      )
      .join("");
  } catch (err) {
    showAlert("Lỗi tải bộ sưu tập", err.message, "error");
  }
}

async function handleSaveToArchive(ev) {
  ev.preventDefault();
  if (!state.sessionId) return;
  showLoading("Đang lập chỉ mục vector (Multilingual-SigLIP) và lưu vào bộ sưu tập...");
  try {
    const res = await apiFetch("/api/archive/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        title: $("archive-title").value.trim(),
        index_source: $("archive-index-source").value,
      }),
    });
    showAlert("Đã lưu vào Bộ sưu tập", `Cảnh "${res.item.title}" đã được lưu và lập chỉ mục tìm kiếm.`, "success");
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Không thể lưu bộ sưu tập", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleSeedSamples() {
  showLoading("Đang nạp và lập chỉ mục 4 cảnh mẫu vào bộ sưu tập...");
  try {
    const res = await apiFetch("/api/archive/seed-samples", { method: "POST" });
    showAlert(
      "Đã nạp cảnh mẫu",
      `Kho hiện có ${res.archive_count} cảnh sẵn sàng cho tìm kiếm ngữ nghĩa Tiếng Việt & English.`,
      "success"
    );
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Lỗi nạp cảnh mẫu", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleSearch(ev) {
  if (ev) ev.preventDefault();
  hideAlert();
  const query = $("search-query").value;
  showLoading("Đang mã hóa câu mô tả và tìm kiếm ngữ nghĩa...");
  try {
    const data = await apiFetch("/api/archive/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 8 }),
    });
    const wrap = $("search-results-wrap");
    if (!data.results || data.results.length === 0) {
      wrap.innerHTML = `<p class="muted">Kho ảnh hiện chưa có cảnh nào. Hãy lưu phiên hiện tại hoặc nhấn 'Nạp sẵn 4 cảnh mẫu vào kho'.</p>`;
      return;
    }
    wrap.innerHTML = data.results
      .map(
        (hit, idx) => `
      <div class="hit-card">
        <div class="hit-thumb">
          <img src="${hit.item.restored_url}" alt="Ảnh phục hồi" />
          <span>Ảnh phục hồi</span>
        </div>
        <div class="hit-thumb">
          <img src="${hit.item.depth_effect_url}" alt="Ảnh hiệu ứng" />
          <span>Hiệu ứng chiều sâu</span>
        </div>
        <div>
          <strong>#${idx + 1} · ${escapeHtml(hit.item.title)}</strong>
          <div class="score-bar-track"><div class="score-bar-fill" style="width:${hit.match_score}%"></div></div>
          <div class="muted">
            Điểm tương đồng (Cosine): <strong>${hit.cosine_similarity.toFixed(4)}</strong>
            · Độ phù hợp: <strong>${hit.match_score.toFixed(1)}%</strong>
            · Lập chỉ mục: ${hit.item.index_source === "restored" ? "Ảnh phục hồi" : "Ảnh hiệu ứng"}
          </div>
        </div>
      </div>`
      )
      .join("");
  } catch (err) {
    showAlert("Lỗi tìm kiếm ngữ nghĩa", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleRebuildIndex() {
  showLoading("Đang dựng lại toàn bộ chỉ mục vector từ ảnh trên ổ đĩa...");
  try {
    const res = await apiFetch("/api/archive/rebuild", { method: "POST" });
    showAlert("Dựng lại chỉ mục thành công", res.message, "success");
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Lỗi dựng lại chỉ mục", err.message, "error", err.hint);
  } finally {
    hideLoading();
  }
}

async function handleImportZip(ev) {
  const file = ev.target.files?.[0];
  if (!file) return;
  showLoading("Đang giải nén an toàn và dựng lại chỉ mục tìm kiếm...");
  try {
    const fd = new FormData();
    fd.append("file", file);
    const res = await apiFetch("/api/archive/import", { method: "POST", body: fd });
    showAlert(
      "Nhập bộ sưu tập thành công",
      `Đã nhập ${res.imported_count} cảnh và dựng lại chỉ mục cho tổng cộng ${res.total_items} cảnh.`,
      "success"
    );
    await refreshArchiveGallery();
  } catch (err) {
    showAlert("Lỗi nhập tệp ZIP", err.message, "error", err.hint);
  } finally {
    ev.target.value = "";
    hideLoading();
  }
}

/* ======================== EVENT BINDINGS ======================== */
document.addEventListener("DOMContentLoaded", () => {
  $("alert-close").addEventListener("click", hideAlert);

  for (let i = 1; i <= 4; i++) {
    $(`tab-step-${i}`).addEventListener("click", () => switchStep(i));
  }

  $("input-files").addEventListener("change", (e) => {
    const n = e.target.files ? e.target.files.length : 0;
    $("file-count-hint").textContent = n === 0 ? "Chưa chọn tệp nào." : `Đã chọn ${n} tệp ảnh.`;
  });

  $("ratio-input").addEventListener("input", (e) => ($("ratio-val").textContent = parseFloat(e.target.value).toFixed(2)));
  $("ransac-input").addEventListener("input", (e) => ($("ransac-val").textContent = parseFloat(e.target.value).toFixed(1)));
  $("baseline-strength").addEventListener("input", (e) => ($("baseline-strength-val").textContent = e.target.value));
  $("synthetic-sigma").addEventListener("input", (e) => ($("synthetic-sigma-val").textContent = e.target.value));

  $("depth-blur").addEventListener("input", (e) => {
    $("depth-blur-val").textContent = e.target.value;
    scheduleDepthUpdate();
  });
  $("depth-thresh").addEventListener("input", (e) => {
    $("depth-thresh-val").textContent = parseFloat(e.target.value).toFixed(2);
    scheduleDepthUpdate();
  });
  $("depth-feather").addEventListener("input", (e) => {
    $("depth-feather-val").textContent = parseFloat(e.target.value).toFixed(2);
    scheduleDepthUpdate();
  });
  $("depth-desat").addEventListener("input", (e) => {
    $("depth-desat-val").textContent = `${e.target.value}%`;
    scheduleDepthUpdate();
  });
  $("depth-invert").addEventListener("change", () => scheduleDepthUpdate());

  $("upload-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const files = $("input-files").files;
    if (!files || files.length < 1 || files.length > 3) {
      showAlert("Số lượng ảnh không hợp lệ", "Vui lòng chọn từ 1 đến 3 ảnh đầu vào (hoặc chọn 1 bộ mẫu ở trên).", "error");
      return;
    }
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    const gt = $("input-clean-gt").files?.[0];
    if (gt) fd.append("clean_gt", gt);
    fd.append("detector", $("detector-select").value);
    fd.append("ratio_thresh", $("ratio-input").value);
    fd.append("ransac_thresh", $("ransac-input").value);
    await runStep1(fd, "Đang căn chỉnh và ghép ảnh...");
  });

  document.querySelectorAll("#step1-visual-tabs .vtab").forEach((btn) => {
    btn.addEventListener("click", () => selectStep1Visual(btn.dataset.target));
  });

  $("btn-use-reference").addEventListener("click", handleUseReference);
  $("btn-goto-step2").addEventListener("click", async () => {
    switchStep(2);
    if (!state.step2) await runStep2();
  });
  $("btn-run-step2").addEventListener("click", runStep2);
  $("roi-click-target").addEventListener("click", handleRoiClick);
  $("btn-goto-step3").addEventListener("click", async () => {
    switchStep(3);
    if (!state.step3) await runStep3(false);
  });
  $("btn-run-step3").addEventListener("click", () => runStep3(false));
  $("btn-goto-step4").addEventListener("click", async () => {
    switchStep(4);
    await refreshArchiveGallery();
  });

  $("archive-add-form").addEventListener("submit", handleSaveToArchive);
  $("btn-seed-samples").addEventListener("click", handleSeedSamples);
  $("search-form").addEventListener("submit", handleSearch);
  $("btn-rebuild-index").addEventListener("click", handleRebuildIndex);
  $("input-import-zip").addEventListener("change", handleImportZip);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("search-query").value = chip.dataset.q;
      handleSearch();
    });
  });

  refreshStatus();
  refreshArchiveGallery();
});
