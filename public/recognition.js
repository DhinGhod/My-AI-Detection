"use strict";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const TARGET_NAME = "Vinyo Daniel";
const $ = (id) => document.getElementById(id);
const el = {
  statusDot: $("status-dot"), statusText: $("status-text"), dropzone: $("dropzone"),
  browse: $("browse-btn"), input: $("file-input"),
  cameraBtn: $("camera-btn"), cameraInput: $("camera-input"), previewPanel: $("preview-panel"),
  fileName: $("file-name"), imageSize: $("image-size"), image: $("preview-image"),
  canvas: $("result-canvas"), loading: $("image-loading"), analyze: $("analyze-btn"),
  change: $("change-btn"), result: $("result-panel"), indicator: $("result-indicator"),
  title: $("result-title"), detail: $("result-detail"), stats: $("result-stats"),
  confidence: $("result-confidence"), count: $("result-count"), error: $("error-message"),
};
const state = { file: null, blob: null, imageUrl: null, busy: false };

function normalizeName(value) {
  return String(value || "").toLowerCase().replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim();
}
function showError(message) {
  el.error.textContent = message || "";
  el.error.hidden = !message;
}
async function readJsonResponse(response) {
  try {
    const body = await response.text();
    if (!body) return null;
    const data = JSON.parse(body);
    return data && typeof data === "object" && !Array.isArray(data) ? data : null;
  } catch (_error) {
    return null;
  }
}
function responseError(response, data) {
  if (data && typeof data.error === "string" && data.error.trim()) {
    const message = data.error.trim();
    const sensitiveText = /traceback|stack trace|\bbearer\s+\S+|ul_[a-z0-9_-]{12,}|(?:api[_ -]?key)\s*[:=]/i;
    if (message.length <= 280 && !sensitiveText.test(message)) return message;
  }
  if (response.status === 401) return "Ultralytics rejected the API key. Check that the active key is bound to this deployment.";
  if (response.status === 403) return "The request was forbidden. Check the Flask service, deployment access, and the key bound to this endpoint.";
  if (response.status === 404) return "The prediction endpoint was not found. Verify the deployment URL in backend/.env.";
  if (response.status === 429) return "The deployment is busy. Wait a moment, then try again.";
  if (response.status === 504) return "The model took too long to respond. Wait briefly and try again.";
  if (response.status >= 500) return "The recognition service is temporarily unavailable. Check Flask and deployment status.";
  return "The recognition service returned an unexpected response. Please try again.";
}
function clearResult() {
  el.canvas.getContext("2d").clearRect(0, 0, el.canvas.width, el.canvas.height);
  el.result.hidden = true;
  el.stats.hidden = true;
  showError("");
}
function drawPreview(blob) {
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = URL.createObjectURL(blob);
  el.image.onload = () => {
    el.canvas.width = el.image.naturalWidth;
    el.canvas.height = el.image.naturalHeight;
    el.canvas.style.width = `${el.image.clientWidth}px`;
    el.canvas.style.height = `${el.image.clientHeight}px`;
    el.analyze.disabled = false;
  };
  el.image.src = state.imageUrl;
}
async function prepareImage(file) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const maxEdge = isMobile ? 1280 : 1600;
  const quality = isMobile ? 0.82 : 0.88;
  const scale = Math.min(1, maxEdge / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  if (!blob) throw new Error("This photo could not be prepared for analysis.");
  state.blob = blob;
  drawPreview(blob);
}
async function selectFile(file) {
  clearResult();
  if (!file) return;
  state.file = null;
  state.blob = null;
  el.analyze.disabled = true;
  el.previewPanel.hidden = true;
  const extensionAllowed = /\.(jpe?g|png|webp)$/i.test(file.name || "");
  if (!ALLOWED_TYPES.has(file.type) && !extensionAllowed) {
    showError("Choose a JPG, JPEG, PNG or WEBP image.");
    return;
  }
  if (file.size > MAX_FILE_BYTES) {
    showError("This image is larger than 10 MB. Choose a smaller file.");
    return;
  }
  state.file = file;
  state.blob = null;
  el.analyze.disabled = true;
  el.previewPanel.hidden = false;
  el.fileName.textContent = file.name || "Selected image";
  el.imageSize.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
  try {
    await prepareImage(file);
  } catch (error) {
    state.file = null;
    el.previewPanel.hidden = true;
    showError(error instanceof Error ? error.message : "This image could not be opened.");
  }
}
function validDetections(data) {
  if (
    !data
    || typeof data.detected !== "boolean"
    || !Array.isArray(data.detections)
    || !Number.isInteger(data.count)
    || data.count !== data.detections.length
    || data.detected !== (data.count > 0)
  ) {
    throw new Error("The recognition server returned an unexpected prediction response.");
  }
  const detections = data.detections.filter((item) => {
    const box = item && item.box;
    if (!box || normalizeName(item.name) !== normalizeName(TARGET_NAME)) return false;
    const values = [box.x1, box.y1, box.x2, box.y2].map(Number);
    return values.every(Number.isFinite) && values[2] > values[0] && values[3] > values[1]
      && Number.isFinite(Number(item.confidence));
  });
  if (detections.length !== data.detections.length) {
    throw new Error("The recognition server returned invalid detection details.");
  }
  return detections;
}
function drawDetections(detections, data) {
  const canvas = el.canvas;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  const sourceWidth = data.normalized ? 1 : Number(data.width) || canvas.width;
  const sourceHeight = data.normalized ? 1 : Number(data.height) || canvas.height;
  const scaleX = canvas.width / sourceWidth;
  const scaleY = canvas.height / sourceHeight;
  const lineWidth = Math.max(3, canvas.width / 400);
  const fontSize = Math.max(15, canvas.width / 52);
  context.lineWidth = lineWidth;
  context.font = `600 ${fontSize}px "DM Sans", sans-serif`;
  context.textBaseline = "middle";
  detections.forEach((detection) => {
    const box = detection.box;
    const x = Number(box.x1) * scaleX;
    const y = Number(box.y1) * scaleY;
    const width = (Number(box.x2) - Number(box.x1)) * scaleX;
    const height = (Number(box.y2) - Number(box.y1)) * scaleY;
    const label = `${detection.name}  ${(Number(detection.confidence) * 100).toFixed(1)}%`;
    const padding = Math.max(8, fontSize * 0.55);
    const labelWidth = context.measureText(label).width + padding * 2;
    const labelHeight = fontSize + padding * 1.4;
    const labelY = Math.max(0, y - labelHeight);
    context.strokeStyle = "#35ed9b";
    context.strokeRect(x, y, width, height);
    context.fillStyle = "#35ed9b";
    context.fillRect(x, labelY, labelWidth, labelHeight);
    context.fillStyle = "#062117";
    context.fillText(label, x + padding, labelY + labelHeight / 2);
  });
}
function showResult(detections, data) {
  const found = detections.length > 0;
  el.result.hidden = false;
  el.result.classList.toggle("found", found);
  el.result.classList.toggle("not-found", !found);
  el.indicator.textContent = found ? "✓" : "–";
  el.title.textContent = found ? "Vinyo Daniel Found in This Picture!" : "Vinyo Daniel Not Found in This Picture.";
  el.detail.textContent = found ? "The model found the trained class in this photo." : "No matching detections were returned for this photo.";
  el.stats.hidden = !found;
  if (found) {
    el.confidence.textContent = `${(Number(detections[0].confidence) * 100).toFixed(1)}%`;
    el.count.textContent = String(detections.length);
  }
  drawDetections(detections, data);
}
async function analyzeImage() {
  if (!state.file || !state.blob || state.busy) return;
  if (location.protocol === "file:") {
    showError("This page was opened from disk. Start Flask, then open http://127.0.0.1:5000 to use recognition.");
    return;
  }
  state.busy = true;
  el.analyze.disabled = true;
  el.loading.hidden = false;
  clearResult();
  try {
    const form = new FormData();
    form.append("image", state.blob, "photo.jpg");
    form.append("conf", "0.25");
    form.append("iou", "0.50");
    const response = await fetch("/api/detect", {
      method: "POST", headers: { "X-Vinyo-Client": "1" }, body: form,
    });
    const data = await readJsonResponse(response);
    if (!response.ok) throw new Error(responseError(response, data));
    if (!data || data.ok !== true) throw new Error(responseError(response, data));
    showResult(validDetections(data), data);
  } catch (error) {
    showError(error instanceof Error ? error.message : "Could not reach Flask. Start the server and reload http://127.0.0.1:5000.");
  } finally {
    state.busy = false;
    el.loading.hidden = true;
    el.analyze.disabled = !state.blob;
  }
}
async function checkHealth() {
  if (location.protocol === "file:") {
    el.statusText.textContent = "Open through Flask";
    el.statusDot.classList.add("offline");
    showError("Open this app through Flask at http://127.0.0.1:5000. Opening the HTML file directly cannot reach the recognition API.");
    return;
  }
  try {
    const response = await fetch("/api/health");
    const data = await readJsonResponse(response);
    if (!response.ok || !data) throw new Error("The server returned an invalid health response.");
    if (data.deployment_configured === true) {
      el.statusText.textContent = "Endpoint configured";
      el.statusDot.classList.add("ready");
    } else {
      el.statusText.textContent = "Model setup required";
      el.statusDot.classList.add("offline");
      showError(data.message || "Set ULTRALYTICS_API_KEY and ULTRALYTICS_ENDPOINT_URL in backend/.env, then restart Flask.");
    }
  } catch (_error) {
    el.statusText.textContent = "Server unavailable";
    el.statusDot.classList.add("offline");
    showError("The recognition server is not responding. Start Flask and reload this page.");
  }
}
function bindEvents() {
  el.browse.addEventListener("click", () => el.input.click());
  if (el.cameraBtn && el.cameraInput) {
    el.cameraBtn.addEventListener("click", () => el.cameraInput.click());
    el.cameraInput.addEventListener("change", () => {
      const file = el.cameraInput.files && el.cameraInput.files[0];
      if (file) selectFile(file);
      el.cameraInput.value = "";
    });
  }
  el.change.addEventListener("click", () => el.input.click());
  el.dropzone.addEventListener("click", (event) => {
    if (!event.target.closest("button")) el.input.click();
  });
  el.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); el.input.click(); }
  });
  el.input.addEventListener("change", () => {
    const file = el.input.files && el.input.files[0];
    if (file) selectFile(file);
    el.input.value = "";
  });
  ["dragenter", "dragover"].forEach((type) => el.dropzone.addEventListener(type, (event) => {
    event.preventDefault(); el.dropzone.classList.add("dragover");
  }));
  ["dragleave", "drop"].forEach((type) => el.dropzone.addEventListener(type, (event) => {
    event.preventDefault(); el.dropzone.classList.remove("dragover");
  }));
  el.dropzone.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) selectFile(file);
  });
  el.analyze.addEventListener("click", analyzeImage);
  window.addEventListener("resize", () => {
    if (!el.previewPanel.hidden && el.image.naturalWidth) {
      el.canvas.style.width = `${el.image.clientWidth}px`;
      el.canvas.style.height = `${el.image.clientHeight}px`;
    }
  });
}

bindEvents();
checkHealth();
