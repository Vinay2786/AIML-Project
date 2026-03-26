import pandas as pd
import numpy as np

def compare_workload():
    train = pd.read_csv("data/training_combined.csv")
    test = pd.read_csv(r"C:\Users\dvina\Downloads\eeg_moderate_P001.csv")
    
    cols = ["TANK_A", "TANK_B", "TANK_C", "TANK_D", "DIFF_A", "DIFF_B"]
    print("Workload Tank A-D Means:")
    print("  Train (Relaxed):", train[train["WORKLOAD"].str.upper()=="RELAXED"][cols].mean().values)
    print("  Train (Moderate):", train[train["WORKLOAD"].str.upper()=="MODERATE"][cols].mean().values)
    print("  Test (Moderate):", test[cols].mean().values)

def compare_alcohol():
    train_alc = pd.read_csv("data/alcohol_consumption.csv")
    train_ctrl = pd.read_csv("data/no_alcohol_consumption.csv")
    test_ctrl = pd.read_csv(r"C:\Users\dvina\Downloads\Downloads\archive\Pivoted_EEG_Alcohol_Data\EEG_data_control_pivoted.csv")
    
    # Check numeric cols (EEG channels)
    cols = train_alc.select_dtypes(include=[np.number]).columns[:5]
    print("\nAlcohol EEG Channel Means (first 5):")
    print("  Train (Alcohol):", train_alc[cols].mean().values)
    print("  Train (Control):", train_ctrl[cols].mean().values)
    print("  Test (Control):", test_ctrl[cols].mean().values)

if __name__ == "__main__":
    compare_workload()
    compare_alcohol()
