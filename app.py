import joblib
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# ── Load model and reproduce training preprocessing ──────────────────────────
@st.cache_resource
def load_models_and_meta():
    model  = joblib.load("customer_churn_model.pkl")
    scaler = joblib.load("scaler.pkl")

    # Reproduce exact encoding from training
    train = pd.read_csv("Telco_Customer_Churn.csv")
    train = train.drop(columns=['customerID'])
    train['TotalCharges'] = pd.to_numeric(train['TotalCharges'], errors='coerce')
    train = train.drop(train[train['tenure'] == 0].index)

    obj_cols = train.select_dtypes(include='object').columns.tolist()
    encoders = {}
    for col in obj_cols:
        le = LabelEncoder()
        train[col] = le.fit_transform(train[col].astype(str))
        encoders[col] = le

    feature_names = train.drop(columns=['Churn']).columns.tolist()
    return model, scaler, encoders, feature_names


model, scaler, encoders, feature_names = load_models_and_meta()

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("Telco Customer Churn Prediction")
st.write("Predict whether a customer will churn")

tenure          = st.number_input("Tenure (months)",       min_value=0,   max_value=72)
monthly_charges = st.number_input("Monthly Charges ($)",   min_value=0.0, format="%.2f")
total_charges   = st.number_input("Total Charges ($)",     min_value=0.0, format="%.2f")
internetservice = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
contract        = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

# ── Prediction ────────────────────────────────────────────────────────────────
if st.button("Predict Churn"):

    # 1. Raw input
    input_data = pd.DataFrame({
        'tenure'          : [float(tenure)],
        'MonthlyCharges'  : [float(monthly_charges)],
        'TotalCharges'    : [float(total_charges)],
        'InternetService' : [internetservice],
        'Contract'        : [contract],
    })

    # 2. Encode categorical columns
    for col, le in encoders.items():
        if col in input_data.columns:
            val = input_data[col].astype(str).iloc[0]
            if val in le.classes_:
                input_data[col] = le.transform([val])
            else:
                input_data[col] = 0   # unseen category → default 0

    # 3. ✅ Fix — create full_row as float64 from the start (avoids dtype mismatch)
    full_row = pd.DataFrame(
        np.zeros((1, len(feature_names)), dtype=np.float64),
        columns=feature_names
    )

    # 4. Copy input values into full_row (both are float64 now — no type clash)
    for col in input_data.columns:
        if col in full_row.columns:
            full_row[col] = float(input_data[col].iloc[0])

    # 5. Scale numeric columns
    full_row[num_cols] = scaler.transform(full_row[num_cols])

    # 6. Predict
    prediction  = model.predict(full_row)
    probability = model.predict_proba(full_row)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")
    st.metric("Churn Probability", f"{probability:.2%}")

    if prediction[0] == 1:
        st.warning("⚠️ Customer is likely to **CHURN**")
    else:
        st.success("✅ Customer is likely to **STAY**")
