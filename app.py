# app.py

import streamlit as st
import joblib
import numpy as np

# Load trained model and scaler
mlp = joblib.load("mlp_model.pkl")
scaler = joblib.load("scaler.pkl")

# App title and description
st.title("Zooplankton Abundance Prediction 🌊")
st.markdown("""
**Zooplankton Abundance prediction using key water quality parameters**
""")

# User input for independent variables
WT = st.number_input("Water Temperature (°C)", value=25.0)
pH = st.number_input("pH", value=7.0)
DO = st.number_input("Dissolved Oxygen (mg/L)", value=5.0)
PO4 = st.number_input("Phosphate (mg/L)", value=1.5)
BOD = st.number_input("BOD (mg/L)", value=5.0)

# Collect inputs into array
input_data = np.array([[WT, pH, DO, PO4, BOD]])

# Normalize input
input_scaled = scaler.transform(input_data)

# Predict Zooplankton Abundance
prediction = mlp.predict(input_scaled)

# Display result
st.success(f"Predicted Zooplankton Abundance: {prediction[0]:.2f}")
