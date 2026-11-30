"""Train a separate 2D CNN on ECG beat images rendered from MIT-BIH beats.

The image examples are generated from the real, expert-labelled digital signals.
This is not a model trained on photographs/scans of full clinical ECG reports.
"""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)
CLASS_NAMES = ["N - Normal", "S - Supraventricular ectopic", "V - Ventricular ectopic",
               "F - Fusion", "Q - Unknown / paced"]
CLASS_CODES = ["N", "S", "V", "F", "Q"]
WIDTH, HEIGHT = 216, 96
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def render_beat_image(segment, width=WIDTH, height=HEIGHT):
    """Render one normalized 216-sample beat as a simple ECG strip image."""
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    # Pale ECG grid, similar to common printed ECG paper.
    for x in range(0, width, 12):
        draw.line((x, 0, x, height), fill=238, width=1)
    for y in range(0, height, 12):
        draw.line((0, y, width, y), fill=238, width=1)
    values = np.asarray(segment, dtype=np.float32).reshape(-1)
    # Use a fixed vertical scale after per-beat normalization.
    points = []
    for i, value in enumerate(values):
        x = int(round(3 + i * (width - 7) / max(1, len(values) - 1)))
        y = int(round(height / 2 - np.clip(value, -3.5, 3.5) * 11.5))
        points.append((x, int(np.clip(y, 2, height - 3))))
    draw.line(points, fill=25, width=2)
    return np.asarray(img, dtype=np.uint8)


class ECGImageSequence(tf.keras.utils.Sequence):
    """Render images batch-by-batch to avoid storing a huge image dataset."""
    def __init__(self, X, y, batch_size=64, shuffle=False):
        super().__init__()
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(y))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / self.batch_size))

    def __getitem__(self, index):
        batch_ids = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        images = np.empty((len(batch_ids), HEIGHT, WIDTH, 1), dtype=np.float32)
        for j, sample_id in enumerate(batch_ids):
            images[j, :, :, 0] = render_beat_image(self.X[sample_id]) / 255.0
        return images, self.y[batch_ids]

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


def split_groups(y, groups):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    trainval_idx, test_idx = next(outer.split(np.zeros(len(y)), y, groups))
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    train_rel, val_rel = next(inner.split(np.zeros(len(trainval_idx)), y[trainval_idx], groups[trainval_idx]))
    return trainval_idx[train_rel], trainval_idx[val_rel], test_idx


def build_model():
    inputs = tf.keras.layers.Input(shape=(HEIGHT, WIDTH, 1))
    x = tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.Conv2D(96, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(5, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="mitbih_ecg_image_2d_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    npz_path = ARTIFACTS / "mitbih_beats.npz"
    if not npz_path.exists():
        raise FileNotFoundError("Run prepare_dataset.py first to create artifacts/mitbih_beats.npz")
    data = np.load(npz_path, allow_pickle=False)
    X, y, groups = data["X"], data["y"], data["groups"]
    train_idx, val_idx, test_idx = split_groups(y, groups)
    print(f"Image-CNN split: train={len(train_idx):,}, validation={len(val_idx):,}, test={len(test_idx):,}")
    present = np.unique(y[train_idx])
    weights = compute_class_weight(class_weight="balanced", classes=present, y=y[train_idx])
    class_weights = {int(c): float(w) for c, w in zip(present, weights)}
    train_seq = ECGImageSequence(X[train_idx], y[train_idx], batch_size=64, shuffle=True)
    val_seq = ECGImageSequence(X[val_idx], y[val_idx], batch_size=64, shuffle=False)
    test_seq = ECGImageSequence(X[test_idx], y[test_idx], batch_size=64, shuffle=False)

    # Save a clearly labelled example image that can be used to test the upload UI.
    demo_candidates = np.where(y == 0)[0]
    if len(demo_candidates):
        Image.fromarray(render_beat_image(X[int(demo_candidates[0])])).save(ARTIFACTS / "sample_ecg_beat.png")
        print("Saved example ECG beat image:", ARTIFACTS / "sample_ecg_beat.png")

    model = build_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_DIR / "best_image_model.keras"),
                                           monitor="val_loss", save_best_only=True)
    ]
    history = model.fit(train_seq, validation_data=val_seq, epochs=20,
                        class_weight=class_weights, callbacks=callbacks, verbose=1)
    best_path = MODEL_DIR / "best_image_model.keras"
    if best_path.exists():
        model = tf.keras.models.load_model(best_path)
    model.save(MODEL_DIR / "ecg_2d_image_cnn.keras")

    probs = model.predict(test_seq, verbose=1)
    predictions = probs.argmax(axis=1)
    y_test = y[test_idx]
    labels = list(range(5))
    report = classification_report(y_test, predictions, labels=labels,
                                   target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    metrics = {
        "model": "2D CNN image classifier",
        "training_image_source": "ECG beat plots rendered from MIT-BIH digital signals",
        "input_shape": [HEIGHT, WIDTH, 1],
        "classes": CLASS_CODES,
        "total_beats": int(len(y)),
        "train_beats": int(len(train_idx)),
        "validation_beats": int(len(val_idx)),
        "test_beats": int(len(test_idx)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "note": "Educational prototype. Training images are rendered beat crops, not scanned full clinical ECG reports. Not for diagnosis."
    }
    (MODEL_DIR / "image_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("2D CNN held-out test accuracy:", f"{metrics['accuracy']*100:.2f}%")
    print(classification_report(y_test, predictions, labels=labels, target_names=CLASS_NAMES, zero_division=0))
    print("Saved model:", MODEL_DIR / "ecg_2d_image_cnn.keras")
    print("Saved metrics:", MODEL_DIR / "image_metrics.json")


if __name__ == "__main__":
    main()
