import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", layout="centered")

BASE = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return joblib.load(BASE / "xgb_model.pkl")


# Load the saved pipeline and the decision threshold
try:
    model = load_model()
    with open(BASE / "threshold.json") as f:
        threshold = json.load(f)["threshold"]
except FileNotFoundError:
    st.error(
        "xgb_model.pkl or threshold.json not found. Run the notebook's save cells first."
    )
    st.stop()

# Dropdown options come from the fitted encoder
pre = model.named_steps["preprocessor"]
encoder = pre.named_transformers_["cat_transformer"].named_steps["encoder"]
cat_cols = pre.transformers_[1][2]
options = {col: list(cats) for col, cats in zip(cat_cols, encoder.categories_)}

st.title("Customer Churn Predictor")
st.write("Enter the customer details to predict whether they will churn.")

with st.form("customer_form"):
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input(
            "Monthly charges", 18.0, 120.0, 70.0, step=1.0
        )
        contract = st.selectbox("Contract", options["Contract"])
        payment = st.selectbox("Payment method", options["PaymentMethod"])

    with col2:
        internet = st.selectbox("Internet service", options["InternetService"])
        tech_support = st.selectbox("Tech support", options["TechSupport"])
        online_security = st.selectbox("Online security", options["OnlineSecurity"])

    submitted = st.form_submit_button("Predict")

if submitted:
    customer = pd.DataFrame(
        [
            {
                "Contract": contract,
                "InternetService": internet,
                "TechSupport": tech_support,
                "OnlineSecurity": online_security,
                "PaymentMethod": payment,
                "tenure": tenure,
                "MonthlyCharges": monthly_charges,
                # Total charges is roughly tenure x monthly charges
                "TotalCharges": tenure * monthly_charges,
            }
        ]
    )

    churn_probability = model.predict_proba(customer)[0, 1]

    if churn_probability >= threshold:
        st.error("Prediction: Will Churn")
    else:
        st.success("Prediction: Will Stay")
