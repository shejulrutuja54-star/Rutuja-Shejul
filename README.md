# 🏥 Health Risk Predictor — Streamlit App

A machine-learning-powered web application that predicts patient health risk
level (**Normal / Low / Medium / High**) from 8 vital signs.

---

## 📁 Project Structure

```
health_risk_app/
├── app.py                  ← Streamlit UI
├── train_model.py          ← Model training script
├── best_model.pkl          ← Trained Extra Trees model
├── label_encoder.pkl       ← Fitted LabelEncoder
├── feature_names.pkl       ← Feature column order
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-train the model
```bash
python train_model.py --data Health_Risk_Dataset.csv --out .
```

### 3. Run the Streamlit app
```bash
streamlit run app.py
```
The app opens at **http://localhost:8501**

---

## 🤖 Model Selection Results

| Model               | CV Accuracy     | Test Accuracy |
|---------------------|-----------------|---------------|
| **Extra Trees** ✅   | 0.9625 ± 0.0112 | **0.9650**    |
| SVM                 | 0.9613 ± 0.0170 | 0.9650        |
| Random Forest       | 0.9575 ± 0.0187 | 0.9550        |
| Gradient Boosting   | 0.9412 ± 0.0146 | 0.9600        |
| Logistic Regression | 0.9575 ± 0.0127 | 0.9600        |

**Winner: Extra Trees Classifier** — highest test accuracy with lowest CV variance.

---

## 🩺 Input Features

| Feature            | Description                          | Normal Range     |
|--------------------|--------------------------------------|------------------|
| Respiratory Rate   | Breaths per minute                   | 12–20 /min       |
| Oxygen Saturation  | SpO₂ (pulse oximetry)                | ≥95%             |
| O₂ Scale           | Supplemental oxygen flow rate (L/min)| 0 (room air)     |
| Systolic BP        | Systolic blood pressure              | 90–140 mmHg      |
| Heart Rate         | Pulse rate                           | 60–100 bpm       |
| Temperature        | Body temperature                     | 36.1–37.2 °C     |
| Consciousness      | AVPU scale (A/C/P/V/U)               | Alert            |
| On Oxygen          | Whether patient is on O₂ (0/1)       | 0 (No)           |

---

## 📊 Risk Level Definitions

| Level  | Meaning                                                  |
|--------|----------------------------------------------------------|
| Normal | All vitals healthy; no immediate risk                    |
| Low    | Minor deviation; patient is stable but watchable         |
| Medium | Some vitals abnormal; close monitoring advised           |
| High   | Critical values; immediate medical attention required    |

---

## 📝 Notes
- The `best_model.pkl` is already trained and included — no need to re-train.
- Re-running `train_model.py` will overwrite the saved model.
- This tool is for **clinical decision support only** and does not replace professional medical judgment.
