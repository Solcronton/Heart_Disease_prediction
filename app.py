from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "KNN_heart.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    expected_columns = joblib.load(BASE_DIR / "columns.pkl")
    return model, scaler, expected_columns


try:
    model, scaler, expected_columns = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()


st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient's details below.")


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
    value=200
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
    0.0,
    6.5,
    1.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)


if st.button("Predict"):
    try:
        raw_input = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            "Sex_" + sex: 1,
            "ChestPainType_" + chest_pain: 1,
            "RestingECG_" + resting_ecg: 1,
            "ExerciseAngina_" + exercise_angina: 1,
            "ST_Slope_" + st_slope: 1,
        }

        input_df = pd.DataFrame([raw_input]).reindex(
            columns=expected_columns, fill_value=0
        )
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]

        st.write("Prediction Value:", prediction)

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(scaled_input)[0]
            st.write(f"Low Risk Probability : {probability[0]*100:.2f}%")
            st.write(f"High Risk Probability : {probability[1]*100:.2f}%")

        if prediction == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

    except Exception as e:
        st.error(f"Prediction Error: {e}")