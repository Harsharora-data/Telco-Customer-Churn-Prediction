import joblib
import streamlit as st
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load the model and preprocessing objects and rebuild encoders/feature list from training data
@st.cache_resource
def load_models_and_meta():
    model = joblib.load("customer_churn_model.pkl")
    scaler = joblib.load("scaler.pkl")

    # Load training data to reproduce encodings and feature order
    train = pd.read_csv("Telco_Customer_Churn.csv")
    train = train.drop(['customerID'], axis=1)
    train['TotalCharges'] = pd.to_numeric(train['TotalCharges'], errors='coerce')
    # Drop rows with tenure == 0 (same cleaning as during training)
    train = train.drop(train[train['tenure'] == 0].index)

    # Fit LabelEncoders on object columns so we can transform new inputs the same way
    obj_cols = train.select_dtypes(include=['object']).columns.tolist()
    encoders = {}
    for col in obj_cols:
        le = LabelEncoder()
        train[col] = train[col].astype(str)
        train[col] = le.fit_transform(train[col])
        encoders[col] = le

    feature_names = train.drop(columns=['Churn']).columns.tolist()

    return model, scaler, encoders, feature_names

model, scaler, encoders, feature_names = load_models_and_meta()

st.title("Telco Customer Churn Prediction")
st.write("Predict whether a customer will churn")

# Create input fields
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72)
monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0)
total_charges = st.number_input("Total Charges ($)", min_value=0.0)
internetservice = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"]) 
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

if st.button("Predict Churn"):
    # Create small DataFrame with user inputs
    input_data = pd.DataFrame({
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'InternetService': [internetservice],
        'Contract': [contract]
    })

    # Encode categorical inputs using encoders fitted on training data
    for col, le in encoders.items():
        if col in input_data.columns:
            input_data[col] = input_data[col].astype(str)
            try:
                input_data[col] = le.transform(input_data[col])
            except Exception:
                # If unseen category shows up, add it as -1
                input_data[col] = -1

    # Build a full feature row matching training columns and fill missing features with zeros
    full_row = pd.DataFrame([[0]*len(feature_names)], columns=feature_names)

    # Fill numeric and known encoded categorical values from input_data
    for col in input_data.columns:
        if col in full_row.columns:
            full_row.loc[0, col] = input_data.loc[0, col]

    # Scale numeric columns
    full_row[num_cols] = scaler.transform(full_row[num_cols])

    # Predict using the model
    prediction = model.predict(full_row)
    probability = model.predict_proba(full_row)[0][1]

    st.success(f"Churn Probability: {probability:.2%}")
    if prediction[0] == 1:
        st.warning("Customer is likely to CHURN")
    else:
        st.info("Customer is likely to STAY")