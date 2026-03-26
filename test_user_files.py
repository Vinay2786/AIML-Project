import pandas as pd
import numpy as np
import io
import os
import sys
import joblib
import json

# Add project dir to path
sys.path.append(os.getcwd())

from app import (
    MODELS, ACCURACIES, load_models, 
    extract_features_multi_channel, _pad_or_truncate, run_prediction,
    WORKLOAD_LABELS, ALCOHOL_LABELS
)

def test_file(file_path, classification_type):
    print(f"\nTesting: {file_path}")
    if not os.path.exists(file_path):
        print("  Error: File not found.")
        return
    
    df = pd.read_csv(file_path)
    
    models, accs = load_models()
    
    if classification_type == "workload":
        model = models["workload"]
        label_map = WORKLOAD_LABELS
        # Workload logic from predict_endpoint
        feat_cols = ["TANK_A", "TANK_B", "TANK_C", "TANK_D", "DIFF_A", "DIFF_B"]
        present_cols = [c for c in feat_cols if c in df.columns]
        if not present_cols:
            print("  Error: No Tank columns found.")
            return
        feature_vec = df[present_cols].mean().values
        feature_vec = _pad_or_truncate(feature_vec, 6)
    else:
        model = models["alcohol"]
        label_map = ALCOHOL_LABELS
        feature_vec, _ = extract_features_multi_channel(df, max_channels=14)
        expected_dim = model.n_features_in_
        feature_vec = _pad_or_truncate(feature_vec, expected_dim)

    feature_vec = np.nan_to_num(feature_vec, nan=0.0)
    pred_class, raw_conf, probas = run_prediction(model, feature_vec, label_map)
    print(f"  Result: {pred_class} (Conf: {raw_conf*100:.1f}%)")

if __name__ == "__main__":
    # Test 1: Alcohol Control
    test_file(r"C:\Users\dvina\Downloads\Downloads\archive\Pivoted_EEG_Alcohol_Data\EEG_data_control_pivoted.csv", "alcohol")
    
    # Test 2: Alcohol Alcoholic
    test_file(r"C:\Users\dvina\Downloads\Downloads\archive\Pivoted_EEG_Alcohol_Data\EEG_data_pivoted.csv", "alcohol")
    
    # Test 3: Workload Moderate
    test_file(r"C:\Users\dvina\Downloads\eeg_moderate_P001.csv", "workload")
