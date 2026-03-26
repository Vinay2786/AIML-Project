import pandas as pd
import numpy as np
from app import (
    load_models, extract_features_multi_channel,
    _pad_or_truncate, run_prediction,
    WORKLOAD_LABELS, ALCOHOL_LABELS, scale_confidence
)

m, a = load_models()
w = m["workload"]
al = m["alcohol"]

with open("uploads/results.txt", "w") as f:
    f.write("WORKLOAD MODEL\n")
    for name in ["relaxed", "stress", "alcohol"]:
        df = pd.read_csv(f"uploads/sample_{name}.csv")
        fv, _ = extract_features_multi_channel(df, max_channels=8)
        fv = np.nan_to_num(_pad_or_truncate(fv, w.n_features_in_))
        cls, rc, prb = run_prediction(w, fv, WORKLOAD_LABELS)
        f.write(f"  {name}: {cls} | conf={scale_confidence(rc):.1f}% | prb={[round(p,2) for p in prb]}\n")

    f.write("\nALCOHOL MODEL\n")
    for name in ["relaxed", "stress", "alcohol"]:
        df = pd.read_csv(f"uploads/sample_{name}.csv")
        fv, _ = extract_features_multi_channel(df, max_channels=8)
        fv = np.nan_to_num(_pad_or_truncate(fv, al.n_features_in_))
        cls, rc, prb = run_prediction(al, fv, ALCOHOL_LABELS)
        f.write(f"  {name}: {cls} | conf={scale_confidence(rc):.1f}% | prb={[round(p,2) for p in prb]}\n")

    f.write("\nRANDOM NOISE\n")
    np.random.seed(12345)
    df = pd.DataFrame({f"Ch{i}": np.random.randn(256) * 50 for i in range(8)})
    fv, _ = extract_features_multi_channel(df, max_channels=8)
    fv_w = np.nan_to_num(_pad_or_truncate(fv.copy(), w.n_features_in_))
    cls, rc, prb = run_prediction(w, fv_w, WORKLOAD_LABELS)
    f.write(f"  workload: {cls} | conf={scale_confidence(rc):.1f}%\n")
    fv_a = np.nan_to_num(_pad_or_truncate(fv.copy(), al.n_features_in_))
    cls2, rc2, prb2 = run_prediction(al, fv_a, ALCOHOL_LABELS)
    f.write(f"  alcohol: {cls2} | conf={scale_confidence(rc2):.1f}%\n")

print("Done - see uploads/results.txt")
