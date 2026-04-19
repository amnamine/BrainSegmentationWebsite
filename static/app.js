const $ = (sel) => document.querySelector(sel);

function getConfig() {
  const defaults = { predictUrl: "/predict", modelOk: false };

  // If user opened templates/index.html directly, Jinja isn't rendered.
  if (window.location.protocol === "file:") return { ...defaults, openedAsFile: true };

  try {
    const el = document.getElementById("app-config");
    if (!el) return defaults;
    const parsed = JSON.parse(el.textContent || "{}");
    return { ...defaults, ...parsed, openedAsFile: false };
  } catch {
    return defaults;
  }
}

const CONFIG = getConfig();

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

  // Simplest logic: if an image is loaded, allow Predict.
  // If the model/server has an issue, the /predict response will show the error.
  setDisabled($("#btnPredict"), false);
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

    const res = await fetch(CONFIG.predictUrl, { method: "POST", body: form });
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
    setDisabled($("#btnPredict"), !state.file);
  }
}

function setupDropzone() {
  const dz = $("#dropzone");
  const input = $("#fileInput");
  if (!dz || !input) return;

  const accept = (file) => {
    if (!file) return false;
    // Some browsers report JPG as image/jpg or even empty; accept by extension too.
    if (/image\/(png|jpeg|jpg)/.test(file.type)) return true;
    return /\.(png|jpe?g)$/i.test(file.name || "");
  };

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
  if (CONFIG.openedAsFile) {
    document.body.innerHTML = `
      <div style="min-height:100vh;display:grid;place-items:center;padding:24px;background:linear-gradient(180deg,#0b1020,#0f1730);color:#eaf0ff;font-family:Inter,system-ui,Segoe UI,Roboto,Arial,sans-serif;">
        <div style="max-width:720px;width:100%;border:1px solid rgba(255,255,255,.12);background:rgba(255,255,255,.06);border-radius:18px;padding:18px;box-shadow:0 16px 50px rgba(0,0,0,.45);">
          <div style="font-weight:800;font-size:20px;letter-spacing:-.02em;">Open this website through Flask</div>
          <div style="margin-top:10px;color:rgba(234,240,255,.78);line-height:1.5;">
            You opened <code style="background:rgba(255,255,255,.08);padding:2px 6px;border-radius:8px;">templates/index.html</code> directly, so Jinja variables like <code style="background:rgba(255,255,255,.08);padding:2px 6px;border-radius:8px;">{{ img_size }}</code> cannot render and the UI breaks.
          </div>
          <div style="margin-top:12px;color:rgba(234,240,255,.78);">
            Start the server:
            <pre style="margin:10px 0 0;background:rgba(0,0,0,.25);padding:12px;border-radius:14px;overflow:auto;border:1px solid rgba(255,255,255,.10);">python app.py</pre>
            Then open:
            <div style="margin-top:10px;">
              <a href="http://127.0.0.1:5000" style="display:inline-block;padding:10px 12px;border-radius:14px;text-decoration:none;color:#eaf0ff;border:1px solid rgba(96,165,250,.38);background:rgba(96,165,250,.16);font-weight:700;">http://127.0.0.1:5000</a>
            </div>
          </div>
        </div>
      </div>
    `;
    return;
  }

  setupDropzone();
  setupTabs();
  setupButtons();
  resetAll();

  if (!CONFIG.modelOk) {
    setText($("#predMeta"), "Model not loaded (check /health)");
  }
}

document.addEventListener("DOMContentLoaded", boot);

