import streamlit as st
import pandas as pd
import joblib
import os

# Load model
MODEL_PATH = "models/model.pkl"
if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run train.py first.")
    st.stop()

model, feature_names = joblib.load(MODEL_PATH)

st.title("📱 Expresso Churn Prediction")

# Input fields for each feature
inputs = {}
for col in feature_names:
    inputs[col] = st.number_input(f"{col}", value=0.0)

# Predict button
if st.button("Predict"):
    X_new = pd.DataFrame([inputs], columns=feature_names)
    pred = model.predict(X_new)[0]
    st.success("Prediction: Churn" if pred == 1 else "Prediction: Not Churn")
