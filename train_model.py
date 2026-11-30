"""Train and evaluate a five-class 1D CNN with subject-wise separation."""
from pathlib import Path
import json
import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)
CLASS_NAMES = ["N - Normal", "S - Supraventricular ectopic", "V - Ventricular ectopic",
               "F - Fusion", "Q - Unknown / paced"]
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

def build_model(input_length=216, n_classes=5):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_length, 1)),
        tf.keras.layers.Conv1D(32, 7, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(64, 5, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Conv1D(96, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(n_classes, activation="softmax")
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def split_groups(X, y, groups):
    # GroupShuffle is not used: StratifiedGroupKFold approximately preserves class mix
    # while ensuring beats from one subject/record cannot cross partitions.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    trainval_idx, test_idx = next(outer.split(X, y, groups))
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    train_rel, val_rel = next(inner.split(X[trainval_idx], y[trainval_idx], groups[trainval_idx]))
    return trainval_idx[train_rel], trainval_idx[val_rel], test_idx

def record_list(records, indices):
    return sorted(set(records[indices].tolist()))

def main():
    dataset_path = ARTIFACTS / "mitbih_beats.npz"
    if not dataset_path.exists():
        raise FileNotFoundError("Run prepare_dataset.py before train_model.py")
    data = np.load(dataset_path, allow_pickle=False)
    X, y, groups, records = data["X"], data["y"], data["groups"], data["records"]
    X = X[..., np.newaxis]
    train_idx, val_idx, test_idx = split_groups(X, y, groups)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    present = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=present, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(present, weights)}
    print(f"Beats: train={len(train_idx):,}, validation={len(val_idx):,}, test={len(test_idx):,}")
    print("Train records:", record_list(records, train_idx))
    print("Validation records:", record_list(records, val_idx))
    print("Held-out test records:", record_list(records, test_idx))
    print("Training class weights:", class_weights)

    model = build_model(X.shape[1], len(CLASS_NAMES))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        tf.keras.callbacks.ModelCheckpoint(str(MODEL_DIR / "best_model.keras"), monitor="val_loss",
                                           save_best_only=True)
    ]
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=30, batch_size=256, class_weight=class_weights,
                        callbacks=callbacks, verbose=1)
    best_path = MODEL_DIR / "best_model.keras"
    if best_path.exists():
        model = tf.keras.models.load_model(best_path)
    model.save(MODEL_DIR / "ecg_1d_cnn.keras")

    probabilities = model.predict(X_test, batch_size=512, verbose=1)
    predictions = probabilities.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))
    report = classification_report(y_test, predictions, labels=labels, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=labels).tolist()
    metrics = {
        "dataset": "MIT-BIH Arrhythmia Database v1.0.0",
        "model": "1D CNN",
        "classes": CLASS_NAMES,
        "total_beats": int(len(y)),
        "train_beats": int(len(train_idx)),
        "validation_beats": int(len(val_idx)),
        "test_beats": int(len(test_idx)),
        "train_records": record_list(records, train_idx),
        "validation_records": record_list(records, val_idx),
        "test_records": record_list(records, test_idx),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": report,
        "confusion_matrix": matrix,
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "note": "Subject-wise held-out evaluation on MIT-BIH annotations. Educational research prototype; not clinical validation."
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez_compressed(MODEL_DIR / "test_predictions.npz", y_true=y_test, y_pred=predictions,
                        probabilities=probabilities)
    print("\nHeld-out test accuracy:", f"{metrics['accuracy']*100:.2f}%")
    print("Classification report:")
    print(classification_report(y_test, predictions, labels=labels, target_names=CLASS_NAMES, zero_division=0))
    print("Saved model:", MODEL_DIR / "ecg_1d_cnn.keras")
    print("Saved evaluation:", MODEL_DIR / "metrics.json")

if __name__ == "__main__":
    main()
