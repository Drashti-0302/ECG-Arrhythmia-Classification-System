"""Convert all MIT-BIH WFDB records into labeled, normalized heartbeat segments."""
from pathlib import Path
import json
import warnings
import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "mitdb"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

RECORDS = [
    "100","101","102","103","104","105","106","107","108","109","111","112",
    "113","114","115","116","117","118","119","121","122","123","124","200",
    "201","202","203","205","207","208","209","210","212","213","214","215",
    "217","219","220","221","222","223","228","230","231","232","233","234"
]

# AAMI-style five-class beat grouping.
CLASS_TO_ID = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}
SYMBOL_TO_CLASS = {
    "N":"N", "L":"N", "R":"N", "e":"N", "j":"N",
    "A":"S", "a":"S", "J":"S", "S":"S",
    "V":"V", "E":"V",
    "F":"F",
    "/":"Q", "f":"Q", "Q":"Q"
}
CLASS_NAMES = ["N - Normal", "S - Supraventricular ectopic", "V - Ventricular ectopic",
               "F - Fusion", "Q - Unknown / paced"]
FS = 360
LEFT = 72   # 0.20 seconds before annotated beat
RIGHT = 144 # 0.40 seconds after annotated beat
WINDOW = LEFT + RIGHT

def subject_group(record_id):
    # PhysioNet notes that 201 and 202 are from the same person.
    return "subject_201_202" if record_id in ("201", "202") else f"record_{record_id}"

def choose_channel(record):
    descriptions = [str(x).upper() for x in (record.sig_name or [])]
    for preferred in ("MLII", "II"):
        for i, name in enumerate(descriptions):
            if preferred in name:
                return i
    return 0

def filter_signal(signal):
    sos = butter(3, [0.5, 40.0], btype="bandpass", fs=FS, output="sos")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        filtered = sosfiltfilt(sos, signal.astype(np.float64))
    return filtered.astype(np.float32)

def normalize(segment):
    segment = np.asarray(segment, dtype=np.float32)
    mean = float(segment.mean())
    std = float(segment.std())
    if std < 1e-6:
        return None
    return np.clip((segment - mean) / std, -5, 5).astype(np.float32)

def main():
    X, y, groups, record_ids, sample_indices = [], [], [], [], []
    summary = {"records_processed": [], "records_skipped": [], "ignored_symbols": {},
               "class_counts": {name: 0 for name in CLASS_TO_ID}}
    for rec_id in RECORDS:
        base = DATA_DIR / rec_id
        try:
            rec = wfdb.rdrecord(str(base))
            ann = wfdb.rdann(str(base), "atr")
            channel = choose_channel(rec)
            signal = filter_signal(rec.p_signal[:, channel])
            symbols = ann.symbol
            samples = ann.sample
            kept = 0
            for sample, symbol in zip(samples, symbols):
                class_name = SYMBOL_TO_CLASS.get(symbol)
                if class_name is None:
                    summary["ignored_symbols"][symbol] = summary["ignored_symbols"].get(symbol, 0) + 1
                    continue
                start, end = int(sample) - LEFT, int(sample) + RIGHT
                if start < 0 or end > len(signal):
                    continue
                segment = normalize(signal[start:end])
                if segment is None:
                    continue
                X.append(segment)
                y.append(CLASS_TO_ID[class_name])
                groups.append(subject_group(rec_id))
                record_ids.append(rec_id)
                sample_indices.append(int(sample))
                summary["class_counts"][class_name] += 1
                kept += 1
            summary["records_processed"].append({"record": rec_id, "channel": rec.sig_name[channel], "beats": kept})
            print(f"[{rec_id}] extracted {kept:,} labeled beats")
        except Exception as exc:
            summary["records_skipped"].append({"record": rec_id, "error": str(exc)})
            print(f"[{rec_id}] SKIPPED: {exc}")

    if len(X) == 0:
        raise RuntimeError("No beats were extracted. Run download_dataset.py first.")
    X_arr = np.stack(X).astype(np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    groups_arr = np.asarray(groups)
    records_arr = np.asarray(record_ids)
    samples_arr = np.asarray(sample_indices, dtype=np.int64)
    np.savez_compressed(ARTIFACTS / "mitbih_beats.npz", X=X_arr, y=y_arr, groups=groups_arr,
                        records=records_arr, samples=samples_arr)
    summary["total_beats"] = int(len(y_arr))
    summary["window_samples"] = WINDOW
    summary["sampling_frequency_hz"] = FS
    summary["class_names"] = CLASS_NAMES
    (ARTIFACTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {len(y_arr):,} beats, shape={X_arr.shape}")
    print("Class counts:", summary["class_counts"])
    print("Dataset summary:", ARTIFACTS / "dataset_summary.json")

if __name__ == "__main__":
    main()
