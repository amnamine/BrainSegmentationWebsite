# Brain Tumor Segmentation Web App (Flask + TFLite)

This folder contains a **Flask** website for your **Brain Tumor Segmentation** model (`unet_brain_tumor.tflite`).

## Run

From this folder:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000`.

## Notes

- The server loads `unet_brain_tumor.tflite` at startup.
- Preprocess matches your `tkitner_app.py` logic:
  - resize to **256×256**
  - normalize to **[0, 1]**
  - mask threshold **> 0.5**

## Config (optional)

- `MODEL_PATH`: path to the `.tflite` file (default `unet_brain_tumor.tflite`)
- `IMG_SIZE`: input size (default `256`)
- `MAX_UPLOAD_MB`: max upload size (default `10`)
- `PORT`: server port (default `5000`)

