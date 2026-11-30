"""Local Flask server for the MIT-BIH-trained ECG CNN dashboard."""
from pathlib import Path
import json
import numpy as np
import wfdb
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from io import BytesIO
from scipy.signal import butter, sosfiltfilt, find_peaks, resample_poly
from math import gcd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mitdb"
MODEL_PATH = ROOT / "model" / "ecg_1d_cnn.keras"
METRICS_PATH = ROOT / "model" / "metrics.json"
IMAGE_MODEL_PATH = ROOT / "model" / "ecg_2d_image_cnn.keras"
IMAGE_METRICS_PATH = ROOT / "model" / "image_metrics.json"
IMAGE_WIDTH, IMAGE_HEIGHT = 216, 96
FS_TARGET = 360
LEFT, RIGHT = 72, 144
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_DESCRIPTIONS = {
    "N": "Normal beat",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular ectopic beat",
    "F": "Fusion beat",
    "Q": "Unknown / paced beat"
}
SYMBOL_TO_CLASS = {
    "N":"N", "L":"N", "R":"N", "e":"N", "j":"N",
    "A":"S", "a":"S", "J":"S", "S":"S",
    "V":"V", "E":"V", "F":"F", "/":"Q", "f":"Q", "Q":"Q"
}
app = Flask(__name__, static_folder=None)
MODEL = None
IMAGE_MODEL = None

def load_model():
    global MODEL
    if MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Trained model not found. Run download_dataset.py, prepare_dataset.py and train_model.py first.")
        MODEL = tf.keras.models.load_model(MODEL_PATH)
    return MODEL

def load_image_model():
    global IMAGE_MODEL
    if IMAGE_MODEL is None:
        if not IMAGE_MODEL_PATH.exists():
            raise FileNotFoundError("2D image model not found. Run train_image_model.py first.")
        IMAGE_MODEL = tf.keras.models.load_model(IMAGE_MODEL_PATH)
    return IMAGE_MODEL


def read_image_metrics():
    if IMAGE_METRICS_PATH.exists():
        return json.loads(IMAGE_METRICS_PATH.read_text(encoding="utf-8"))
    return None


def read_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None

def filter_resample(values, sample_rate):
    values = np.asarray(values, dtype=np.float32)
    if len(values) < 300:
        raise ValueError("Please provide at least 300 ECG samples for beat analysis.")
    if not np.all(np.isfinite(values)):
        raise ValueError("The signal contains missing or non-numeric values.")
    if sample_rate < 100 or sample_rate > 2000:
        raise ValueError("Sampling frequency must be between 100 and 2000 Hz.")
    if sample_rate != FS_TARGET:
        g = gcd(int(sample_rate), FS_TARGET)
        values = resample_poly(values, FS_TARGET // g, int(sample_rate) // g).astype(np.float32)
    sos = butter(3, [0.5, 40.0], btype="bandpass", fs=FS_TARGET, output="sos")
    filtered = sosfiltfilt(sos, values).astype(np.float32)
    return filtered

def normalize(segment):
    segment = np.asarray(segment, dtype=np.float32)
    std = float(segment.std())
    if std < 1e-6:
        return None
    return np.clip((segment - float(segment.mean())) / std, -5, 5)

def predict_centers(filtered, centers, actual_classes=None):
    model = load_model()
    segments, kept_centers, kept_actual = [], [], []
    for i, center in enumerate(centers):
        start, end = int(center) - LEFT, int(center) + RIGHT
        if start < 0 or end > len(filtered):
            continue
        seg = normalize(filtered[start:end])
        if seg is None:
            continue
        segments.append(seg)
        kept_centers.append(int(center))
        kept_actual.append(actual_classes[i] if actual_classes is not None else None)
    if not segments:
        return []
    probs = model.predict(np.asarray(segments)[..., np.newaxis], batch_size=512, verbose=0)
    output = []
    for center, p, actual in zip(kept_centers, probs, kept_actual):
        idx = int(np.argmax(p))
        predicted = CLASS_NAMES[idx]
        item = {
            "sample": center,
            "time": round(center / FS_TARGET, 3),
            "predicted_class": predicted,
            "description": CLASS_DESCRIPTIONS[predicted],
            "confidence": float(p[idx]),
            "probabilities": {CLASS_NAMES[j]: float(p[j]) for j in range(5)}
        }
        if actual is not None:
            item["actual_class"] = actual
        output.append(item)
    return output

def detect_r_peaks(filtered):
    # Positive and negative QRS peaks are both considered for varied lead polarity.
    distance = int(0.25 * FS_TARGET)
    prominence = max(float(np.std(filtered)) * 0.45, 1e-5)
    pos, _ = find_peaks(filtered, distance=distance, prominence=prominence)
    neg, _ = find_peaks(-filtered, distance=distance, prominence=prominence)
    peaks = pos if len(pos) >= len(neg) else neg
    return peaks.tolist()

@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")

@app.get("/<path:path>")
def static_files(path):
    return send_from_directory(ROOT, path)

@app.get("/api/status")
def status():
    metrics = read_metrics()
    if not MODEL_PATH.exists() or metrics is None:
        return jsonify({"trained": False, "message": "Trained MIT-BIH model not found."})
    image_metrics = read_image_metrics()
    return jsonify({
        "trained": True, "dataset": metrics["dataset"], "model": metrics["model"],
        "accuracy": metrics["accuracy"], "test_beats": metrics["test_beats"],
        "classes": metrics["classes"], "test_records": metrics["test_records"],
        "note": metrics["note"],
        "image_trained": IMAGE_MODEL_PATH.exists() and image_metrics is not None,
        "image_accuracy": image_metrics.get("accuracy") if image_metrics else None
    })

@app.get("/api/records")
def records():
    metrics = read_metrics()
    if not metrics:
        return jsonify({"error": "Train the model first."}), 400
    return jsonify({"records": metrics["test_records"]})

@app.get("/api/record/<record_id>")
def mitbih_record(record_id):
    metrics = read_metrics()
    if not metrics or record_id not in metrics["test_records"]:
        return jsonify({"error": "Choose a held-out test record from the dropdown."}), 400
    base = DATA_DIR / record_id
    if not all((DATA_DIR / f"{record_id}.{ext}").exists() for ext in ("hea","dat","atr")):
        return jsonify({"error": f"Record {record_id} is missing. Re-run download_dataset.py."}), 404
    rec = wfdb.rdrecord(str(base))
    ann = wfdb.rdann(str(base), "atr")
    channel = 0
    for i, name in enumerate(rec.sig_name or []):
        if "MLII" in str(name).upper() or str(name).upper() == "II":
            channel = i
            break
    raw = rec.p_signal[:, channel].astype(np.float32)
    # Show a 20-second segment so the browser chart remains responsive.
    display_seconds = 20
    count = min(len(raw), display_seconds * int(rec.fs))
    raw = raw[:count]
    filtered = filter_resample(raw, int(rec.fs))
    # Map annotation sample positions to the resampled signal.
    scale = FS_TARGET / float(rec.fs)
    centers, actual = [], []
    for sample, symbol in zip(ann.sample, ann.symbol):
        if sample >= count:
            break
        cls = SYMBOL_TO_CLASS.get(symbol)
        if cls is not None:
            centers.append(int(round(int(sample) * scale)))
            actual.append(cls)
    beats = predict_centers(filtered, centers, actual)
    # Chart is downsampled only for display; predictions retain original positions.
    stride = max(1, len(filtered) // 5000)
    return jsonify({
        "record": record_id, "sample_rate": FS_TARGET, "lead": rec.sig_name[channel],
        "values": filtered[::stride].tolist(), "display_stride": stride,
        "original_points": int(len(filtered)), "beats": beats,
        "source": "MIT-BIH held-out test record",
        "annotations_in_view": len(beats)
    })

@app.post("/api/predict")
def predict_csv():
    body = request.get_json(force=True)
    values = body.get("values", [])
    sample_rate = int(body.get("sample_rate", FS_TARGET))
    filtered = filter_resample(values, sample_rate)
    peaks = detect_r_peaks(filtered)
    beats = predict_centers(filtered, peaks)
    stride = max(1, len(filtered) // 5000)
    return jsonify({
        "sample_rate": FS_TARGET, "values": filtered[::stride].tolist(),
        "display_stride": stride, "original_points": int(len(filtered)),
        "beats": beats, "source": "Uploaded ECG CSV (unannotated)"
    })

@app.post("/api/predict-image")
def predict_image():
    """Classify a single-heartbeat ECG image crop with the separately trained 2D CNN."""
    if "image" not in request.files:
        return jsonify({"error": "Choose a PNG, JPG or JPEG ECG image."}), 400
    uploaded = request.files["image"]
    if not uploaded.filename:
        return jsonify({"error": "No image file was selected."}), 400
    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        return jsonify({"error": "Supported image formats are PNG, JPG and JPEG."}), 400
    try:
        raw = uploaded.read()
        if len(raw) > 8 * 1024 * 1024:
            return jsonify({"error": "Image must be smaller than 8 MB."}), 413
        image = Image.open(BytesIO(raw)).convert("L")
        if image.width < 80 or image.height < 30:
            return jsonify({"error": "Image is too small. Upload a clear crop of one ECG heartbeat."}), 400
        # Keep the full crop and normalize contrast; the training images use a light grid and dark trace.
        image = ImageOps.autocontrast(image)
        image = ImageOps.fit(image, (IMAGE_WIDTH, IMAGE_HEIGHT), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        array = np.asarray(image, dtype=np.float32) / 255.0
        batch = array[np.newaxis, ..., np.newaxis]
        model = load_image_model()
        probabilities = model.predict(batch, verbose=0)[0]
        index = int(np.argmax(probabilities))
        return jsonify({
            "predicted_class": CLASS_NAMES[index],
            "description": CLASS_DESCRIPTIONS[CLASS_NAMES[index]],
            "confidence": float(probabilities[index]),
            "probabilities": {CLASS_NAMES[i]: float(probabilities[i]) for i in range(5)},
            "image_size": [IMAGE_WIDTH, IMAGE_HEIGHT],
            "source": "Uploaded ECG image crop",
            "note": "Research prototype trained on rendered MIT-BIH beat images. Not clinically validated; not for diagnosis."
        })
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return jsonify({"error": f"Could not read this image: {exc}"}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503


@app.get("/api/metrics")
def metrics():
    data = read_metrics()
    if data is None:
        return jsonify({"error": "Model has not been trained."}), 404
    return jsonify(data)

if __name__ == "__main__":
    print("ECG MIT-BIH dashboard: http://127.0.0.1:5000")
    print("Press CTRL+C to stop the server.")
    app.run(host="127.0.0.1", port=5000, debug=False)
