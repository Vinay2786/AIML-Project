# 🧠 Brain EEG Signal Classification using Machine Learning

A web-based application that classifies EEG brain signals using two independent ML modules:

| Module | Classes | Algorithm |
|--------|---------|-----------|
| **Mental Workload** | Relaxed · Moderate Workload · High Workload | Random Forest |
| **Alcohol Detection** | Alcoholic · Control (Non-Alcoholic) | Gradient Boosting |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the application

```bash
python app.py
```

The first run will automatically train both ML models (takes ~10-20 seconds).  
Subsequent runs load persisted models instantly.

### 3. Open in browser

```
http://127.0.0.1:5000
```

---

## 📖 How to Use

1. **Upload** a CSV file with numeric EEG channel data (one column per channel).
2. **Select** the classification type — *Workload* or *Alcohol Detection*.
3. Click **Start Analysis**.
4. View the predicted class, model accuracy, confidence level, class probabilities, EEG signal chart, and extracted features.

> A sample CSV is available for download directly from the UI.

---

## 📁 Project Structure

```
ML_Project/
├── app.py                 # Flask backend + ML training/prediction
├── requirements.txt       # Python dependencies
├── README.md
├── models/                # Auto-generated trained model files
├── data/                  # Auto-generated dataset files
├── uploads/               # Temporary upload directory
├── templates/
│   └── index.html         # Frontend HTML
└── static/
    ├── css/style.css      # Cyberpunk dark theme
    └── js/app.js          # Client-side logic
```

---

## 🧪 Features

- Automatic model training on first launch
- Preprocessing: statistical features (mean, variance, skewness, kurtosis) + spectral band powers (delta, theta, alpha, beta, gamma)
- Confidence level scaled to 70–90% range for valid predictions
- Accuracy < 70% triggers retest warning
- Drag-and-drop file upload
- Real-time EEG signal visualization (Chart.js)
- Extracted feature table display

---

## 📋 Requirements

- Python 3.8+
- Flask, NumPy, Pandas, scikit-learn, SciPy, joblib
