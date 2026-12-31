from pathlib import Path
import joblib
from heart_model import input_frame
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    bundle = joblib.load(BASE_DIR / "heart_pipeline.joblib")
    return bundle["pipeline"], bundle["metadata"]

try:
    model, metadata = load_artifacts()
except Exception:
    st.error("Model unavailable. Train the pipeline using train.py and restart the app.")
    st.stop()

st.title("Heart Disease Prediction")
st.write("Educational ML classification demo. Enter the example feature values below.")
st.warning("Not clinically validated. Do not use this output for diagnosis, treatment or medical decisions.")
st.caption(f"Selected model: {metadata['selected_model']} | Held-out test accuracy: {metadata['holdout']['accuracy']:.1%}")


age = st.slider("Age", 18, 100, 40)

sex = st.selectbox(
    "Sex",
    ["M", "F"]
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "TA", "ASY"]
)

resting_bp = st.number_input(
    "Resting Blood Pressure",
    min_value=80,
    max_value=250,
    value=120
)

cholesterol = st.number_input(
    "Cholesterol",
    min_value=0,
    max_value=700,
    value=200,
    help="Use 0 if the value is unavailable; training used median imputation."
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dl",
    [0, 1]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.slider(
    "Maximum Heart Rate",
    60,
    220,
    150
)

exercise_angina = st.selectbox(
    "Exercise Induced Angina",
    ["Y", "N"]
)

oldpeak = st.slider(
    "Oldpeak",
    -3.0,
    6.5,
    1.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)


if st.button("Predict"):
    try:
        raw_input = input_frame({
            "Age": age, "Sex": sex, "ChestPainType": chest_pain,
            "RestingBP": resting_bp, "Cholesterol": cholesterol,
            "FastingBS": fasting_bs, "RestingECG": resting_ecg,
            "MaxHR": max_hr, "ExerciseAngina": exercise_angina,
            "Oldpeak": oldpeak, "ST_Slope": st_slope,
        })
        prediction = int(model.predict(raw_input)[0])
        label = "Heart disease label (1)" if prediction else "No heart disease label (0)"
        st.info(f"Model classification: {label}")
        if hasattr(model, "predict_proba"):
            index = list(model.classes_).index(1)
            score = float(model.predict_proba(raw_input)[0][index])
            st.metric("Model score for class 1", f"{score:.1%}")
            st.caption("An experimental model score, not an individual medical risk estimate.")
    except (ValueError, TypeError):
        st.error("The feature values could not be processed. Check your inputs and try again.")
