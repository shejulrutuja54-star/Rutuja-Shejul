import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Health Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f0f4f8; }
    .stApp { background: linear-gradient(135deg, #f0f4f8 0%, #e8f0fe 100%); }

    .risk-card {
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        box-shadow: 0 8px 32px rgba(0,0,0,0.12);
        margin: 10px 0;
        animation: fadeIn 0.6s ease-in;
    }
    .risk-High    { background: linear-gradient(135deg,#ff4d4d,#c0392b); color:white; }
    .risk-Medium  { background: linear-gradient(135deg,#f39c12,#e67e22); color:white; }
    .risk-Low     { background: linear-gradient(135deg,#27ae60,#2ecc71); color:white; }
    .risk-Normal  { background: linear-gradient(135deg,#2980b9,#3498db); color:white; }

    .metric-box {
        background: white;
        border-radius: 12px;
        padding: 15px 20px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        margin: 6px 0;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #2c3e50;
        border-left: 4px solid #3498db;
        padding-left: 10px;
        margin: 20px 0 10px;
    }
    .prob-bar-container { margin: 6px 0; }
    @keyframes fadeIn { from { opacity:0; transform:translateY(-10px); } to { opacity:1; transform:translateY(0); } }
</style>
""", unsafe_allow_html=True)

# ── Load Artifacts ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)

@st.cache_resource
def load_artifacts():
    model   = joblib.load(os.path.join(BASE_DIR, "best_model.pkl"))
    encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))
    features= joblib.load(os.path.join(BASE_DIR, "feature_names.pkl"))
    return model, encoder, features

model, le, feature_names = load_artifacts()

CONSCIOUSNESS_MAP  = {"Alert (A)": 0, "Confusion (C)": 0, "Pain response (P)": 1,
                      "Voice response (V)": 2, "Unresponsive (U)": 3}
RISK_ICONS         = {"High": "🔴", "Medium": "🟡", "Low": "🟢", "Normal": "🔵"}
RISK_DESCRIPTIONS  = {
    "High":   "Immediate medical attention required. Critical vital signs detected.",
    "Medium": "Close monitoring advised. Some vital signs are outside normal range.",
    "Low":    "Minor concerns. Patient is relatively stable but should be watched.",
    "Normal": "All vitals within healthy ranges. No immediate risk detected.",
}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/hospital.png", width=80)
    st.title("🏥 Health Risk\nPredictor")
    st.markdown("---")
    st.markdown("**Model:** Extra Trees Classifier")
    st.markdown("**Accuracy:** 96.50%")
    st.markdown("**Classes:** Normal · Low · Medium · High")
    st.markdown("---")
    st.markdown("### Normal Reference Ranges")
    refs = {
        "Respiratory Rate": "12–20 breaths/min",
        "Oxygen Saturation": "≥ 95%",
        "Systolic BP":       "90–140 mmHg",
        "Heart Rate":        "60–100 bpm",
        "Temperature":       "36.1–37.2 °C",
    }
    for k, v in refs.items():
        st.markdown(f"**{k}:** {v}")

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🩺 Patient Health Risk Assessment")
st.markdown("Enter the patient's vital signs below and click **Predict** to assess risk level.")
st.markdown("---")

# ── Input Form ─────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="section-header">🫁 Respiratory & Oxygen</div>', unsafe_allow_html=True)
    respiratory_rate   = st.slider("Respiratory Rate (breaths/min)", 10, 45, 18,
                                   help="Normal: 12–20 breaths/min")
    oxygen_saturation  = st.slider("Oxygen Saturation SpO₂ (%)", 70, 100, 96,
                                   help="Normal: ≥95%")
    o2_scale           = st.number_input("O₂ Scale (L/min)", min_value=0, max_value=15,
                                         value=0, step=1,
                                         help="Supplemental oxygen flow rate; 0 if room air")
    on_oxygen          = st.toggle("Patient on Supplemental Oxygen?", value=False)

    st.markdown('<div class="section-header">🧠 Neurological</div>', unsafe_allow_html=True)
    consciousness_label = st.selectbox(
        "Level of Consciousness (AVPU)",
        options=list(CONSCIOUSNESS_MAP.keys()),
        help="Alert / Confusion / Pain / Voice / Unresponsive"
    )
    consciousness = CONSCIOUSNESS_MAP[consciousness_label]

with col_right:
    st.markdown('<div class="section-header">❤️ Cardiovascular</div>', unsafe_allow_html=True)
    systolic_bp = st.slider("Systolic Blood Pressure (mmHg)", 60, 200, 120,
                            help="Normal: 90–140 mmHg")
    heart_rate  = st.slider("Heart Rate (bpm)", 30, 180, 80,
                            help="Normal: 60–100 bpm")

    st.markdown('<div class="section-header">🌡️ Temperature</div>', unsafe_allow_html=True)
    temperature = st.slider("Body Temperature (°C)", 34.0, 43.0, 37.0, step=0.1,
                            help="Normal: 36.1–37.2 °C")

    st.markdown('<div class="section-header">👤 Patient Info (optional)</div>', unsafe_allow_html=True)
    patient_id   = st.text_input("Patient ID", value="", placeholder="e.g. P0001")
    patient_name = st.text_input("Patient Name", value="", placeholder="Optional")

st.markdown("---")

# ── Predict Button ─────────────────────────────────────────────────────────────
predict_col, _ = st.columns([1, 3])
with predict_col:
    predict_btn = st.button("🔍 Predict Risk Level", type="primary", use_container_width=True)

# ── Prediction Logic ───────────────────────────────────────────────────────────
if predict_btn:
    input_data = pd.DataFrame([{
        "Respiratory_Rate":   respiratory_rate,
        "Oxygen_Saturation":  oxygen_saturation,
        "O2_Scale":           o2_scale,
        "Systolic_BP":        systolic_bp,
        "Heart_Rate":         heart_rate,
        "Temperature":        temperature,
        "Consciousness":      consciousness,
        "On_Oxygen":          int(on_oxygen),
    }])[feature_names]

    prediction_idx  = model.predict(input_data)[0]
    prediction_label = le.inverse_transform([prediction_idx])[0]
    probabilities    = model.predict_proba(input_data)[0]

    st.markdown("---")
    st.subheader("📊 Prediction Results")

    res_col1, res_col2 = st.columns([1, 1], gap="large")

    with res_col1:
        icon = RISK_ICONS[prediction_label]
        st.markdown(
            f'<div class="risk-card risk-{prediction_label}">'
            f'{icon} {prediction_label} Risk'
            f'</div>',
            unsafe_allow_html=True
        )
        st.info(RISK_DESCRIPTIONS[prediction_label])

        if patient_name or patient_id:
            pid   = patient_id   if patient_id   else "—"
            pname = patient_name if patient_name else "—"
            st.markdown(f"**Patient ID:** `{pid}`  |  **Name:** {pname}")

    with res_col2:
        st.markdown("**Probability Distribution**")
        prob_df = pd.DataFrame({
            "Risk Level": le.classes_,
            "Probability": probabilities
        }).sort_values("Probability", ascending=False)

        colors = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60", "Normal": "#2980b9"}
        for _, row in prob_df.iterrows():
            label = row["Risk Level"]
            prob  = row["Probability"]
            bar_w = int(prob * 100)
            st.markdown(
                f'<div class="prob-bar-container">'
                f'<strong>{label}</strong> &nbsp; {prob:.1%}<br>'
                f'<div style="background:#e0e0e0;border-radius:6px;height:16px;">'
                f'<div style="width:{bar_w}%;background:{colors[label]};height:16px;border-radius:6px;"></div>'
                f'</div></div>',
                unsafe_allow_html=True
            )

    # ── Vital Signs Summary ────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Input Vital Signs Summary")
    vitals_col1, vitals_col2, vitals_col3, vitals_col4 = st.columns(4)

    def flag(val, low, high):
        return "🟢" if low <= val <= high else "🔴"

    vitals = [
        ("Resp. Rate",    f"{respiratory_rate} /min",  flag(respiratory_rate, 12, 20)),
        ("SpO₂",          f"{oxygen_saturation}%",      flag(oxygen_saturation, 95, 100)),
        ("Systolic BP",   f"{systolic_bp} mmHg",        flag(systolic_bp, 90, 140)),
        ("Heart Rate",    f"{heart_rate} bpm",          flag(heart_rate, 60, 100)),
        ("Temperature",   f"{temperature:.1f} °C",      flag(temperature, 36.1, 37.2)),
        ("O₂ Scale",      f"{o2_scale} L/min",          "ℹ️"),
        ("On Oxygen",     "Yes" if on_oxygen else "No", "ℹ️"),
        ("Consciousness", consciousness_label.split("(")[0].strip(), "ℹ️" if consciousness == 0 else "⚠️"),
    ]
    for i, (name, val, flg) in enumerate(vitals):
        col = [vitals_col1, vitals_col2, vitals_col3, vitals_col4][i % 4]
        with col:
            st.markdown(
                f'<div class="metric-box">'
                f'<div style="font-size:0.78rem;color:#666;">{name}</div>'
                f'<div style="font-size:1.15rem;font-weight:700;">{flg} {val}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    # ── Feature Importance ────────────────────────────────────────────────────
    if hasattr(model, "feature_importances_"):
        st.markdown("---")
        st.subheader("📈 Feature Importance (Model Insight)")
        fi = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
        fi_col1, fi_col2 = st.columns([2, 1])
        with fi_col1:
            st.bar_chart(fi)
        with fi_col2:
            st.dataframe(
                fi.reset_index().rename(columns={"index": "Feature", 0: "Importance"})
                  .assign(Importance=lambda x: x["Importance"].map("{:.4f}".format)),
                use_container_width=True, hide_index=True
            )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#888;font-size:0.85rem;'>"
    "⚕️ This tool is for clinical decision support only and does not replace professional medical judgment."
    "</div>",
    unsafe_allow_html=True
)
