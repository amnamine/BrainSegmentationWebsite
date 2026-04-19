import base64
import io
import os
import time
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from PIL import Image


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

MODEL_PATH = os.environ.get("MODEL_PATH", "unet_brain_tumor.tflite")
IMG_SIZE = int(os.environ.get("IMG_SIZE", "256"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))


@dataclass(frozen=True)
class ModelBundle:
    interpreter: tf.lite.Interpreter
    input_details: list
    output_details: list


def load_tflite_model(model_path: str) -> ModelBundle:
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return ModelBundle(
        interpreter=interpreter,
        input_details=interpreter.get_input_details(),
        output_details=interpreter.get_output_details(),
    )


def preprocess_image(file_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    pil_resized = pil.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
    arr = np.asarray(pil_resized).astype(np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # (1, 256, 256, 3)
    return arr, pil_resized


def predict_mask(model: ModelBundle, input_tensor: np.ndarray) -> np.ndarray:
    model.interpreter.set_tensor(model.input_details[0]["index"], input_tensor)
    model.interpreter.invoke()
    pred = model.interpreter.get_tensor(model.output_details[0]["index"])[0]
    # Typical UNet output: (256, 256, 1) with sigmoid
    pred2d = np.squeeze(pred)
    mask = (pred2d > 0.5).astype(np.uint8) * 255
    return mask


def encode_png_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_overlay(original_rgb: Image.Image, mask_255: np.ndarray) -> Image.Image:
    base = original_rgb.convert("RGBA")
    mask_pil = Image.fromarray(mask_255, mode="L")
    color = Image.new("RGBA", base.size, (239, 68, 68, 0))  # red
    # Alpha from mask but softened
    alpha = mask_pil.point(lambda p: 140 if p > 0 else 0)
    color.putalpha(alpha)
    return Image.alpha_composite(base, color)


app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

MODEL: ModelBundle | None = None
MODEL_ERROR: str | None = None


def _init_model() -> None:
    global MODEL, MODEL_ERROR
    try:
        MODEL = load_tflite_model(MODEL_PATH)
        MODEL_ERROR = None
    except Exception as e:
        MODEL = None
        MODEL_ERROR = f"Failed to load model '{MODEL_PATH}': {e}"


_init_model()


@app.get("/health")
def health():
    return jsonify(
        {
            "ok": MODEL is not None,
            "model_path": MODEL_PATH,
            "img_size": IMG_SIZE,
            "error": MODEL_ERROR,
        }
    )


@app.get("/")
def index():
    # Cache-bust static assets so browser doesn't keep old JS/CSS
    try:
        css_m = os.path.getmtime(os.path.join(app.static_folder or "static", "styles.css"))
        js_m = os.path.getmtime(os.path.join(app.static_folder or "static", "app.js"))
        asset_v = int(max(css_m, js_m))
    except Exception:
        asset_v = int(time.time())

    return render_template(
        "index.html",
        model_path=MODEL_PATH,
        img_size=IMG_SIZE,
        model_ok=MODEL is not None,
        model_error=MODEL_ERROR,
        asset_v=asset_v,
    )


@app.post("/predict")
def predict():
    if MODEL is None:
        return jsonify({"ok": False, "error": MODEL_ERROR or "Model is not loaded"}), 500

    if "image" not in request.files:
        return jsonify({"ok": False, "error": "No file field 'image' found"}), 400

    f = request.files["image"]
    file_bytes = f.read()
    if not file_bytes:
        return jsonify({"ok": False, "error": "Empty file"}), 400

    try:
        input_tensor, original_resized = preprocess_image(file_bytes)
        mask = predict_mask(MODEL, input_tensor)

        mask_pil = Image.fromarray(mask, mode="L")
        overlay = make_overlay(original_resized, mask)

        tumor_pct = float((mask > 0).mean() * 100.0)

        return jsonify(
            {
                "ok": True,
                "mask_png_base64": encode_png_base64(mask_pil),
                "overlay_png_base64": encode_png_base64(overlay),
                "tumor_area_percent": round(tumor_pct, 3),
                "img_size": IMG_SIZE,
            }
        )
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)

