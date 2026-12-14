
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# Page configuration
st.set_page_config(
    page_title="Monkeypox Prediction System",
    page_icon="🔬",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("monkeypox_model.pkl")

@st.cache_data
def load_schema():
    with open("feature_schema.json", "r") as f:
        return json.load(f)

st.title("🔬 Monkeypox (Mpox) Prediction System")

st.write(
    "Machine Learning Based Monkeypox Prediction "
    "Using Patient Symptoms"
)

st.markdown("---")

try:
    model = load_model()
    schema = load_schema()
    st.success("Machine Learning Model Loaded Successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.info("Please run train.py before starting this application.")
    st.stop()

st.subheader("Enter Patient Information")

st.write("Fill in the patient details below.")

# Input form
with st.form("prediction_form"):

    patient_data = {}

    for column, details in schema.items():

        if details["type"] == "number":

            patient_data[column] = st.number_input(
                column,
                min_value=float(details["min"]),
                max_value=float(details["max"]),
                value=float(details["default"])
            )

        else:

            options = details["options"]

            if not options:
                options = ["Unknown"]

            patient_data[column] = st.selectbox(
                column,
                options=options
            )

    submitted = st.form_submit_button(
        "Predict Monkeypox",
        type="primary"
    )

# Prediction
if submitted:

    input_df = pd.DataFrame([patient_data])

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    classes = list(model.classes_)

    positive_index = classes.index(1)

    positive_probability = probabilities[positive_index] * 100

    st.markdown("---")

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("Prediction: Mpox Positive")

    else:

        st.success("Prediction: Mpox Negative")

    st.metric(
        "Model Estimated Positive Probability",
        f"{positive_probability:.2f}%"
    )

    st.progress(
        int(round(positive_probability))
    )

    st.warning(
        "This is an experimental machine learning prediction "
        "based on the dataset. It is not a medical diagnosis. "
        "Mpox must be assessed by a qualified healthcare "
        "professional using appropriate clinical and laboratory "
        "evaluation."
    )

st.markdown("---")

st.subheader("About the Project")

st.write("""
This project uses a Random Forest machine learning classifier
to estimate Monkeypox status from patient information.

The dataset is preprocessed using:
- Missing value imputation
- One-Hot Encoding
- Feature preprocessing
- Train-Test Split

The model is evaluated using accuracy, classification
report and confusion matrix.
""")

st.caption("Monkeypox Prediction System | Machine Learning Project")
