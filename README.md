# ECG Anomaly Detection — Real MIT-BIH Deep Learning Version

A student Deep Learning project with two separate models: a **1D CNN for numerical ECG signals** and a **2D CNN for ECG heartbeat images**, both trained using expert-labelled MIT-BIH beat data. The dashboard keeps the original dark medical-tech design and uses a local Flask API for predictions.

## What this version does

- Downloads all 48 MIT-BIH recordings and expert `.atr` beat annotations.
- Preprocesses annotated heartbeats from all recordings.
- Maps beat symbols into five AAMI-style groups: N, S, V, F, Q.
- Trains a 1D CNN with class weighting for numerical ECG signals.
- Renders individual heartbeat segments from the real MIT-BIH signals as ECG strip images and trains a separate 2D CNN image classifier.
- Uses stratified, subject/record-group-aware train/validation/test partitions. Records 201 and 202 are kept in the same group because they belong to the same subject.
- Reports held-out accuracy, per-class precision/recall/F1 and a confusion matrix.
- Serves the trained model through Flask.
- Lets the dashboard load held-out MIT-BIH records, upload a numeric ECG CSV, or upload a PNG/JPG image crop containing one heartbeat.
- Exports beat-level predictions as CSV.

## Requirements

- Windows 10/11, 64-bit.
- **Python 3.11 (64-bit)** recommended. TensorFlow 2.16.1 supports Python versions through 3.12; avoid Python 3.13 for this pinned setup.
- Internet connection for the one-time dataset download and Python packages.
- At least 3–4 GB free disk space recommended for packages, dataset, processed beats and models.
- CPU training may take several minutes or longer depending on the computer. A GPU is optional.

## Step-by-step setup (Windows / VS Code)

Open this folder in VS Code. Open **Terminal → New Terminal** and run each command separately.

### 1. Check Python

```powershell
py -3.11 --version
```

If this command is not recognized, install Python 3.11 (64-bit), enable **Add Python to PATH**, then reopen VS Code.

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the complete MIT-BIH database

```powershell
python download_dataset.py
```

This downloads all 48 records, including `.hea`, `.dat` and `.atr` files, from PhysioNet. The dataset is approximately 73.5 MB compressed and 104.3 MB uncompressed. Keep the internet connection active until it completes.

### 5. Preprocess the real ECG beats

```powershell
python prepare_dataset.py
```

This creates:
- `artifacts/mitbih_beats.npz`
- `artifacts/dataset_summary.json`

It filters the ECG, extracts 216-sample beat segments (0.20 seconds before and 0.40 seconds after each reference beat), normalizes them and maps annotations into N/S/V/F/Q classes.

### 6. Train and evaluate the 1D CNN

```powershell
python train_model.py
```

This trains up to 30 epochs with early stopping, class weights and a subject-wise held-out test partition. Outputs:
- `model/ecg_1d_cnn.keras`
- `model/metrics.json`
- `model/test_predictions.npz`
- `model/best_model.keras`

The training output prints the held-out classification report. **Use the actual numbers generated on your computer in your report; do not invent or promise an accuracy.**

### 7. Train the separate 2D CNN image model

```powershell
python train_image_model.py
```

This script uses the same subject/record-group split strategy as the 1D model. It converts each normalized 216-sample heartbeat into a small grayscale ECG strip image **on the fly**, so it does not create tens of thousands of separate image files. It trains a separate 2D CNN and saves:
- `model/ecg_2d_image_cnn.keras`
- `model/image_metrics.json`
- `model/best_image_model.keras`
- `artifacts/sample_ecg_beat.png` (a sample image for testing the upload feature)

The image model's test accuracy is measured on a held-out partition. It is a separate metric from the 1D model's accuracy. Since these training images are rendered from digital MIT-BIH beats, this experiment does **not** establish performance on arbitrary photographs, scanned ECG sheets, multiple-lead reports or images from other devices.

### 8. Start the dashboard

```powershell
python app.py
```

Open Chrome at:

`http://127.0.0.1:5000`

Do not use `python -m http.server` for this real-model version; the dashboard needs the Flask API.

### 9. Demonstrate the hybrid dashboard

1. Open Dashboard.
2. Confirm that the model status says the MIT-BIH CNN is loaded.
3. Select one of the **held-out test records** in the dropdown.
4. Click **Load real MIT-BIH record**.
5. Review the filtered ECG waveform and predicted beat classes.
6. For the selected real record, the dashboard also compares the predictions in the preview against its reference annotations.
7. Upload a numeric ECG CSV to use the 1D CNN, or upload a PNG/JPG crop of a **single heartbeat** to use the separate 2D CNN.
8. To test the image upload, use `artifacts/sample_ecg_beat.png` generated by `train_image_model.py`.
9. Click Download Report CSV to export 1D beat-level predictions.

## Model details

- Input segment: 216 samples, single ECG lead.
- Sampling rate: 360 Hz.
- Preprocessing: third-order 0.5–40 Hz Butterworth bandpass filter; per-beat z-score normalization.
- Classes: N (normal), S (supraventricular ectopic), V (ventricular ectopic), F (fusion), Q (unknown/paced).
- Architecture: Conv1D(32) → BatchNorm → MaxPool → Conv1D(64) → BatchNorm → MaxPool → Conv1D(96) → GlobalAveragePooling → Dense(64) → Dropout → Softmax(5).
- Optimizer: Adam.
- Loss: sparse categorical cross-entropy.
- Class imbalance: balanced class weights calculated from training beats.
- Split: StratifiedGroupKFold. Beats from one record group are kept together; 201 and 202 are grouped because PhysioNet identifies them as the same subject.

## 2D CNN image model details

- Input: grayscale ECG beat crop resized to 216 × 96 pixels.
- Training images: generated from normalized, expert-labelled MIT-BIH digital beat segments. A pale ECG grid and dark waveform are rendered consistently for model training.
- Architecture: Conv2D(16) → BatchNorm → MaxPool → Conv2D(32) → BatchNorm → MaxPool → Conv2D(64) → BatchNorm → MaxPool → Conv2D(96) → GlobalAveragePooling → Dense(64) → Dropout → Softmax(5).
- Optimizer: Adam; loss: sparse categorical cross-entropy; class weights and early stopping are used.
- Upload input: a clear crop containing one heartbeat. The backend converts it to grayscale, applies contrast normalization and resizes it to the model input dimensions.
- Important domain limitation: rendered beat plots are not the same as photographs/scans of clinical ECG printouts. This prototype does not yet segment full ECG pages, detect leads, calibrate paper speed/gain or handle multiple beats in one uploaded image. Do not describe it as validated on real-world scanned ECG images.

## Important methodology notes

The dataset includes 48 half-hour two-channel recordings from 47 subjects, sampled at 360 Hz, with expert-reviewed beat annotations. The database is intentionally enriched with less common arrhythmias, so its class frequencies do not represent population prevalence. This implementation uses one selected ECG lead per record and groups annotation symbols into five broad classes. This is beat classification, not a general diagnosis of every possible ECG abnormality.

For CSV uploads, R peaks are estimated automatically from the filtered signal; these estimates may be inaccurate on noisy signals, inverted leads or unusual morphologies. For the MIT-BIH demo record, the provided reference beat annotations are used to locate beat windows, while the CNN predicts their classes.

## Dataset citation and license

Please cite the MIT-BIH database in your project report:

Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database*. IEEE Engineering in Medicine and Biology Magazine. 2001;20(3):45–50.

Moody G, Mark R. *MIT-BIH Arrhythmia Database*, version 1.0.0. PhysioNet. DOI: 10.13026/C2F305.

Dataset access is subject to the Open Data Commons Attribution License v1.0. Include the dataset attribution in presentations and reports.

Official dataset: https://physionet.org/content/mitdb/1.0.0/

## Limitations and safety

Both models are educational research prototypes, not medical devices. It has not been clinically validated and must not be used for diagnosis, treatment or health decisions. A subject-wise split reduces record/person leakage, but a single benchmark dataset does not establish generalization to other hospitals, devices or populations. Report the measured test results and per-class metrics honestly.
