import os
import sys
import pandas as pd
import numpy as np

# Add current dir to path
sys.path.append(os.getcwd())

try:
    from app import train_workload_model, train_alcohol_model, MODEL_DIR
    
    # Clear old models (v2)
    models_to_clear = [f for f in os.listdir(MODEL_DIR) if "v2" in f]
    for f in models_to_clear:
        os.remove(os.path.join(MODEL_DIR, f))
            
    print("Starting Training...")
    
    # Train Workload
    print("\nTraining Workload Model...")
    w_model, w_info = train_workload_model()
    print(f"Workload Info: {w_info}")
    
    # Train Alcohol
    print("\nTraining Alcohol Model...")
    a_model, a_info = train_alcohol_model()
    print(f"Alcohol Info: {a_info}")
    
    print("\nVerification Complete.")
    
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error: {e}")
