const $ = (sel) => document.querySelector(sel);

const state = {
  file: null,
  resultMode: "overlay", // overlay | mask
  lastResult: null, // { overlay, mask, meta }
};

function setDisabled(el, disabled) {
  if (!el) return;
  el.disabled = !!disabled;
}

function show(el) {
  if (!el) return;
  el.style.display = "grid";
}

function hide(el) {
  if (!el) return;
  el.style.display = "none";
}

function showImg(imgEl, src) {
  imgEl.src = src;
  imgEl.style.display = "block";
}

function hideImg(imgEl) {
  imgEl.removeAttribute("src");
  imgEl.style.display = "none";
}

function setText(el, text) {
  if (!el) return;
  el.textContent = text;
}

function dataUrlFromBase64Png(b64) {
  return `data:image/png;base64,${b64}`;
}

function setTab(mode) {
  state.resultMode = mode;
  document.querySelectorAll(".tab").forEach((t) => {
    const isActive = t.getAttribute("data-tab") === mode;
    t.classList.toggle("tab-active", isActive);
  });

  if (state.lastResult) {
    const src = mode === "mask" ? state.lastResult.mask : state.lastResult.overlay;
    showImg($("#imgResult"), src);
    hide($("#resultPlaceholder"));
  }
}

function resetAll() {
  state.file = null;
  state.lastResult = null;
  setText($("#fileName"), "No image");
  setText($("#predMeta"), "Waiting…");

  hideImg($("#imgOriginal"));
  show($("#imgPlaceholder"));

  hideImg($("#imgResult"));
  show($("#resultPlaceholder"));

  hide($("#spinner"));
  setDisabled($("#btnPredict"), true);
  setDisabled($("#btnReset"), true);

  const input = $("#fileInput");
  if (input) input.value = "";
}

function setFile(file) {
  state.file = file;
  setText($("#fileName"), file?.name || "No image");
  setText($("#predMeta"), "Ready to predict");

  // preview
  const reader = new FileReader();
  reader.onload = () => {
    showImg($("#imgOriginal"), reader.result);
    hide($("#imgPlaceholder"));
  };
  reader.readAsDataURL(file);

  hideImg($("#imgResult"));
  show($("#resultPlaceholder"));

  setDisabled($("#btnPredict"), !window.__APP__?.modelOk);
  setDisabled($("#btnReset"), false);
}

async function runPredict() {
  if (!state.file) return;
  setDisabled($("#btnPredict"), true);
  setDisabled($("#btnLoad"), true);
  setDisabled($("#btnReset"), true);
  show($("#spinner"));
  setText($("#predMeta"), "Running inference…");

  try {
    const form = new FormData();
    form.append("image", state.file);

    const res = await fetch(window.__APP__.predictUrl, { method: "POST", body: form });
    const json = await res.json();
    if (!json.ok) throw new Error(json.error || "Prediction failed");

    const overlay = dataUrlFromBase64Png(json.overlay_png_base64);
    const mask = dataUrlFromBase64Png(json.mask_png_base64);
    state.lastResult = { overlay, mask, meta: json };

    setText($("#predMeta"), `Tumor area: ${json.tumor_area_percent}%`);
    hide($("#spinner"));
    hide($("#resultPlaceholder"));

    setTab(state.resultMode);
  } catch (e) {
    hide($("#spinner"));
    setText($("#predMeta"), "Error");
    alert(e?.message || String(e));
  } finally {
    setDisabled($("#btnLoad"), false);
    setDisabled($("#btnReset"), !state.file);
    setDisabled($("#btnPredict"), !state.file || !window.__APP__?.modelOk);
  }
}

function setupDropzone() {
  const dz = $("#dropzone");
  const input = $("#fileInput");
  if (!dz || !input) return;

  const accept = (file) => file && /image\/(png|jpeg)/.test(file.type);

  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") input.click();
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dz.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dz.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.remove("dragover");
    });
  });

  dz.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (!accept(file)) {
      alert("Please drop a PNG or JPG image.");
      return;
    }
    setFile(file);
  });

  input.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!accept(file)) {
      resetAll();
      alert("Please select a PNG or JPG image.");
      return;
    }
    setFile(file);
  });
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((t) => {
    t.addEventListener("click", () => setTab(t.getAttribute("data-tab")));
  });
}

function setupButtons() {
  $("#btnLoad")?.addEventListener("click", () => $("#fileInput")?.click());
  $("#btnPredict")?.addEventListener("click", runPredict);
  $("#btnReset")?.addEventListener("click", resetAll);
}

function boot() {
  setupDropzone();
  setupTabs();
  setupButtons();
  resetAll();

  if (!window.__APP__?.modelOk) {
    setText($("#predMeta"), "Model not loaded");
  }
}

document.addEventListener("DOMContentLoaded", boot);

