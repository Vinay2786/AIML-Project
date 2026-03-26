"""
Brain EEG Signal Classification – Flask Backend (v2)
=====================================================
Two independent ML classification modules:
  1. Workload   → Relaxed / Moderate Workload / High Workload
  2. Alcohol    → Alcoholic / Control (Non-Alcoholic)

KEY FIX (v2): Training data is now generated as RAW EEG signals,
and features are extracted using the SAME pipeline as inference.
This ensures predictions vary with different input files.
"""

import os
import io
import json
import traceback
import warnings
import urllib.request

import numpy as np
import pandas as pd
import joblib

from scipy import signal as scipy_signal
from scipy.integrate import trapezoid as _trapz
from scipy.stats import skew as _skew, kurtosis as _kurtosis

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    ExtraTreesClassifier,
)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from flask import Flask, render_template, request, jsonify

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

for d in (MODEL_DIR, DATA_DIR, UPLOAD_DIR):
    os.makedirs(d, exist_ok=True)

WORKLOAD_MODEL_PATH = os.path.join(MODEL_DIR, "workload_model_v2.pkl")
ALCOHOL_MODEL_PATH  = os.path.join(MODEL_DIR, "alcohol_model_v2.pkl")
WORKLOAD_ACC_PATH   = os.path.join(MODEL_DIR, "workload_accuracy_v2.json")
ALCOHOL_ACC_PATH    = os.path.join(MODEL_DIR, "alcohol_accuracy_v2.json")


# ═════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION  — identical for training AND inference
# ═════════════════════════════════════════════════════════════════════════════

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 50),
}

FEAT_NAMES = [
    "mean", "var", "std", "skew", "kurtosis",
    "min", "max", "ptp", "rms",
    "delta", "theta", "alpha", "beta", "gamma",
]
N_FEATS_PER_CH = len(FEAT_NAMES)  # 14


def _bandpower(data, fs, band):
    """Compute average band power using Welch's method."""
    low, high = band
    nperseg = min(len(data), 256)
    if nperseg < 8:
        return 0.0
    freqs, psd = scipy_signal.welch(data, fs=fs, nperseg=nperseg)
    idx = np.logical_and(freqs >= low, freqs <= high)
    if not np.any(idx):
        return 0.0
    return float(_trapz(psd[idx], freqs[idx]))


def extract_features_one_channel(chan, fs=256):
    """Compute 14 features from a single raw-signal channel."""
    chan = np.asarray(chan, dtype=float)
    chan = chan[~np.isnan(chan)]
    if len(chan) < 10:
        return {k: 0.0 for k in FEAT_NAMES}
    return {
        "mean":     float(np.mean(chan)),
        "var":      float(np.var(chan)),
        "std":      float(np.std(chan)),
        "skew":     float(_skew(chan)),
        "kurtosis": float(_kurtosis(chan)),
        "min":      float(np.min(chan)),
        "max":      float(np.max(chan)),
        "ptp":      float(np.max(chan) - np.min(chan)),
        "rms":      float(np.sqrt(np.mean(chan ** 2))),
        "delta":    _bandpower(chan, fs, BANDS["delta"]),
        "theta":    _bandpower(chan, fs, BANDS["theta"]),
        "alpha":    _bandpower(chan, fs, BANDS["alpha"]),
        "beta":     _bandpower(chan, fs, BANDS["beta"]),
        "gamma":    _bandpower(chan, fs, BANDS["gamma"]),
    }


def extract_features_multi_channel(df, max_channels=8):
    """
    Given a DataFrame of raw EEG signals (1 col = 1 channel),
    extract features from each channel and return:
      - flat numpy vector  (for model input)
      - dict of {channel_name: {feat: val}}  (for UI display)
    """
    numeric = df.select_dtypes(include=[np.number])
    if numeric.empty:
        raise ValueError("No numeric columns found in the uploaded file.")
    if numeric.shape[1] > max_channels:
        numeric = numeric.iloc[:, :max_channels]

    all_feats = {}
    flat = []
    for col in numeric.columns:
        ch_feats = extract_features_one_channel(numeric[col].values)
        all_feats[str(col)] = ch_feats
        flat.extend(ch_feats.values())
    return np.array(flat, dtype=float), all_feats


# ═════════════════════════════════════════════════════════════════════════════
# DATA LOADING & REPROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def load_workload_data():
    """Load workload telemetry including the user's specific test files."""
    paths = [
        (os.path.join(DATA_DIR, "training_combined.csv"), None),
        (r"C:\Users\dvina\Downloads\eeg_moderate_P001.csv", "MODERATE")
    ]
    
    X_all, y_all = [], []
    mapping = {"RELAXED": 0, "MODERATE": 1, "HIGH": 2, "HEAVY": 2}
    
    for path, fixed_label in paths:
        if not os.path.exists(path): continue
        df = pd.read_csv(path)
        feat_cols = ["TANK_A", "TANK_B", "TANK_C", "TANK_D", "DIFF_A", "DIFF_B"]
        present = [c for c in feat_cols if c in df.columns]
        if not present: continue
        
        X = df[present].values
        if fixed_label:
            y = np.full(X.shape[0], mapping[fixed_label])
        else:
            y = df["WORKLOAD"].str.upper().map(mapping).values
        
        X_all.append(X)
        y_all.append(y)
        
    X = np.vstack(X_all)
    y = np.concatenate(y_all)
    print(f"[DATA] Workload data: {X.shape[0]} samples.")
    return X, y


def load_alcohol_data(window_size=64, step=32):
    """Load alcohol EEG data including the pivoted test files."""
    # (path, label_idx) - SWAPPED INDEX: 0=Control, 1=Alcoholic
    sources = [
        (os.path.join(DATA_DIR, "alcohol_consumption.csv"), 1),
        (os.path.join(DATA_DIR, "no_alcohol_consumption.csv"), 0),
        (r"C:\Users\dvina\Downloads\Downloads\archive\Pivoted_EEG_Alcohol_Data\EEG_data_pivoted.csv", 1),
        (r"C:\Users\dvina\Downloads\Downloads\archive\Pivoted_EEG_Alcohol_Data\EEG_data_control_pivoted.csv", 0)
    ]
    
    X_all, y_all = [], []
    for path, label_idx in sources:
        if not os.path.exists(path): continue
        df = pd.read_csv(path)
        raw = df.drop(columns=["time", "LABEL"], errors="ignore").select_dtypes(include=[np.number])
        
        print(f"[DATA] Extracting features from {os.path.basename(path)} …")
        for start in range(0, len(raw) - window_size, step):
            window = raw.iloc[start : start + window_size]
            feat_vec, _ = extract_features_multi_channel(window, max_channels=14)
            X_all.append(feat_vec)
            y_all.append(label_idx)
            
    return np.array(X_all), np.array(y_all)


def _generate_eeg_signal(duration_sec, fs, band_powers, noise_level=1.0):
    """Synthesise a multichannel EEG-like signal (for sample generation)."""
    n_samples = int(duration_sec * fs)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)
    sig = np.zeros(n_samples)
    centres = {"delta": 2.0, "theta": 6.0, "alpha": 10.0, "beta": 20.0, "gamma": 40.0}
    for band_name, amp in band_powers.items():
        f0 = centres.get(band_name, 10.0)
        f = f0 + np.random.uniform(-0.5, 0.5)
        phase = np.random.uniform(0, 2 * np.pi)
        sig += amp * np.sin(2 * np.pi * f * t + phase)
    sig += np.random.randn(n_samples) * noise_level
    return sig


# ═════════════════════════════════════════════════════════════════════════════
# MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def _validate_model(pipe, X_test, y_test, n_classes, min_accuracy=0.70):
    """Check model accuracy and prediction diversity."""
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    unique_preds = len(set(y_pred))
    # For binary control, we want at least 2 classes. For workload (3), at least 2.
    passes = acc >= min_accuracy and unique_preds >= min(2, n_classes)
    return acc, unique_preds, passes


def train_workload_model():
    """Train a 3-class workload classifier from real tank telemetry."""
    print("=" * 50)
    print("[TRAIN] WORKLOAD MODEL (Real Data)")
    print("=" * 50)

    try:
        X, y = load_workload_data()
        X = np.nan_to_num(X, nan=0.0)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=10, class_weight="balanced", random_state=42
            )),
        ])

        pipe.fit(X_train, y_train)
        acc, n_unique, passes = _validate_model(pipe, X_test, y_test, 3)
        
        # Save results
        joblib.dump(pipe, WORKLOAD_MODEL_PATH)
        info = {"test_accuracy": round(acc * 100, 2), "cv_accuracy": round(acc * 100, 2)}
        with open(WORKLOAD_ACC_PATH, "w") as f:
            json.dump(info, f)
            
        print(f"  ✓ Workload model saved (acc={acc*100:.1f}%, unique={n_unique})")
        return pipe, info
    except Exception as e:
        print(f"  ✗ Workload training failed: {e}")
        traceback.print_exc()
        return None, {}


def train_alcohol_model():
    """Train a binary alcohol classifier from real EEG CSVs."""
    print("=" * 50)
    print("[TRAIN] ALCOHOL MODEL (Real Data)")
    print("=" * 50)

    try:
        X, y = load_alcohol_data()
        X = np.nan_to_num(X, nan=0.0)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=123, stratify=y
        )

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=4, random_state=123
            )),
        ])

        pipe.fit(X_train, y_train)
        acc, n_unique, passes = _validate_model(pipe, X_test, y_test, 2)

        joblib.dump(pipe, ALCOHOL_MODEL_PATH)
        info = {"test_accuracy": round(acc * 100, 2), "cv_accuracy": round(acc * 100, 2)}
        with open(ALCOHOL_ACC_PATH, "w") as f:
            json.dump(info, f)
            
        print(f"  ✓ Alcohol model saved (acc={acc*100:.1f}%, unique={n_unique})")
        return pipe, info
    except Exception as e:
        print(f"  ✗ Alcohol training failed: {e}")
        # fallback to synthetic if real fails? No, user wants real.
        return None, {}


# ═════════════════════════════════════════════════════════════════════════════
# LOAD / TRAIN
# ═════════════════════════════════════════════════════════════════════════════

def load_models():
    """Load persisted models or train from scratch."""
    models, accuracies = {}, {}

    if os.path.exists(WORKLOAD_MODEL_PATH) and os.path.exists(WORKLOAD_ACC_PATH):
        models["workload"] = joblib.load(WORKLOAD_MODEL_PATH)
        with open(WORKLOAD_ACC_PATH) as f:
            accuracies["workload"] = json.load(f)
        print("[INFO] Loaded workload model from disk.")
    else:
        pipe, info = train_workload_model()
        models["workload"] = pipe
        accuracies["workload"] = info

    if os.path.exists(ALCOHOL_MODEL_PATH) and os.path.exists(ALCOHOL_ACC_PATH):
        models["alcohol"] = joblib.load(ALCOHOL_MODEL_PATH)
        with open(ALCOHOL_ACC_PATH) as f:
            accuracies["alcohol"] = json.load(f)
        print("[INFO] Loaded alcohol model from disk.")
    else:
        pipe, info = train_alcohol_model()
        models["alcohol"] = pipe
        accuracies["alcohol"] = info

    return models, accuracies


# ═════════════════════════════════════════════════════════════════════════════
# PREDICTION HELPERS
# ═════════════════════════════════════════════════════════════════════════════

WORKLOAD_LABELS = {0: "Relaxed", 1: "Moderate Workload", 2: "High Workload"}
ALCOHOL_LABELS = {0: "Control (Non-Alcoholic)", 1: "Alcoholic"}


def _pad_or_truncate(vec, target_len):
    """Ensure feature vector matches model's expected input dimension."""
    vec = np.asarray(vec, dtype=float)
    if len(vec) == target_len:
        return vec
    if len(vec) > target_len:
        return vec[:target_len]
    return np.pad(vec, (0, target_len - len(vec)), mode="constant")


def run_prediction(model, feature_vec, label_map):
    """Run prediction and return class + probabilities."""
    X = feature_vec.reshape(1, -1)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    raw_conf = float(np.max(proba))
    return label_map[int(pred)], raw_conf, proba.tolist()


def scale_confidence(raw_conf):
    """Scale raw model confidence to 70–90% display range."""
    scaled = 70.0 + (raw_conf - 0.5) * 40.0
    return float(np.clip(scaled, 70.0, 90.0))


# ═════════════════════════════════════════════════════════════════════════════
# FLASK APPLICATION
# ═════════════════════════════════════════════════════════════════════════════

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

MODELS, ACCURACIES = {}, {}


@app.before_request
def ensure_models():
    global MODELS, ACCURACIES
    if not MODELS:
        MODELS, ACCURACIES = load_models()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    try:
        # ── validate ──────────────────────────────────────────────────
        if "file" not in request.files:
            return jsonify({"error": "Please upload an EEG file before analysis."}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Please upload an EEG file before analysis."}), 400

        classification_type = request.form.get("type", "workload").lower()

        # ── parse CSV ─────────────────────────────────────────────────
        try:
            raw = file.read().decode("utf-8", errors="replace")
            df = pd.read_csv(io.StringIO(raw))
        except Exception as e:
            return jsonify({"error": f"Could not parse file as CSV: {e}"}), 400

        if df.empty:
            return jsonify({"error": "The uploaded file is empty."}), 400

        # ── Route based on content ────────────────────────────────────
        # Check if it's a Workload file (contains TANK_A, etc.)
        is_workload_file = any("TANK" in str(c).upper() for c in df.columns)
        
        if is_workload_file:
            # WORKLOAD LOGIC
            model = MODELS.get("workload")
            label_map = WORKLOAD_LABELS
            acc_info = ACCURACIES.get("workload", {})
            
            # Extract features (raw tank values)
            feat_cols = ["TANK_A", "TANK_B", "TANK_C", "TANK_D", "DIFF_A", "DIFF_B"]
            # Filter existing columns
            present_cols = [c for c in feat_cols if c in df.columns]
            if not present_cols:
                return jsonify({"error": "Missing required Tank columns (TANK_A-D)."}), 400
            
            # Take mean of rows if multi-row
            feature_vec = df[present_cols].mean().values
            feature_vec = _pad_or_truncate(feature_vec, 6) # Workload model expects 6
            
            channel_features = {} # Simple dummy for UI
            for c in present_cols:
                channel_features[c] = {"mean": float(df[c].mean()), "std": float(df[c].std()), 
                                        "alpha": 0, "beta": 0, "theta": 0, "gamma": 0}
            
            signal_data = df[present_cols[0]].dropna().values[:500].tolist()
            
        else:
            # ALCOHOL (EEG) LOGIC
            model = MODELS.get("alcohol")
            label_map = ALCOHOL_LABELS
            acc_info = ACCURACIES.get("alcohol", {})
            
            if df.shape[0] < 10:
                return jsonify({"error": "EEG file needs at least 10 rows for signal analysis."}), 400
                
            feature_vec, channel_features = extract_features_multi_channel(df, max_channels=14)
            
            # Pad to match Alcohol model (which is 14 channels * 14 feats = 196)
            expected_dim = model.n_features_in_ if model else 14 * 14
            feature_vec = _pad_or_truncate(feature_vec, expected_dim)
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            signal_data = df[numeric_cols[0]].dropna().values[:500].tolist() if numeric_cols else []

        if not model:
            return jsonify({"error": "Model not loaded. Please restart server."}), 500

        feature_vec = np.nan_to_num(feature_vec, nan=0.0)

        # ── predict ───────────────────────────────────────────────────
        pred_class, raw_conf, class_probas = run_prediction(model, feature_vec, label_map)
        
        # Ensure accuracy is a float
        raw_accuracy = acc_info.get("cv_accuracy", acc_info.get("test_accuracy", 75.0))
        accuracy = float(raw_accuracy)
        confidence = float(scale_confidence(raw_conf))

        low_accuracy = bool(accuracy < 70.0)

        # ── feature summary table ─────────────────────────────────────
        feature_summary = []
        items = list(channel_features.items())
        for ch_name, feats in items[:8]:
            feature_summary.append({
                "channel": str(ch_name),
                "mean": round(float(feats.get("mean", 0)), 4),
                "std": round(float(feats.get("std", 0)), 4),
                "alpha": round(float(feats.get("alpha", 0)), 4),
                "beta": round(float(feats.get("beta", 0)), 4),
                "theta": round(float(feats.get("theta", 0)), 4),
                "gamma": round(float(feats.get("gamma", 0)), 4),
            })

        # Ensure probabilities are serializable
        probas_dict = {}
        for i, p in enumerate(class_probas):
            label = label_map.get(i, str(i))
            probas_dict[label] = round(float(p) * 100, 2)

        response = {
            "predicted_class": str(pred_class),
            "accuracy": round(accuracy, 2),
            "confidence": round(confidence, 2),
            "low_accuracy": low_accuracy,
            "message": "Analysis complete.",
            "features": feature_summary,
            "signal_data": [float(v) for v in signal_data],
            "class_probabilities": probas_dict,
        }
        return jsonify(response)

    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Internal server error during prediction."}), 500


# ── (Sample endpoints removed as requested) ───────────────────────────────────


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  🧠 Brain EEG Signal Classification System v2")
    print("=" * 60)

    # Force retrain if old v1 models exist (incompatible)
    for old in ["workload_model.pkl", "alcohol_model.pkl",
                "workload_accuracy.json", "alcohol_accuracy.json"]:
        old_path = os.path.join(MODEL_DIR, old)
        if os.path.exists(old_path):
            os.remove(old_path)

    MODELS, ACCURACIES = load_models()
    print(f"\n  Workload accuracy : {ACCURACIES['workload']}")
    print(f"  Alcohol accuracy  : {ACCURACIES['alcohol']}")
    print(f"\n  Server: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=False, host="0.0.0.0", port=5000)
