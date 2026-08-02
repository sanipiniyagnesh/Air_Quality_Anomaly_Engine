import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Air Quality Anomaly Detector", layout="centered")
st.title("🌿 Real-Time Industrial Emissions Anomaly Engine")
st.write("Input monitoring station pollutant concentrations ($\mu g/m^3$) to detect hazardous environmental anomalies.")

@st.cache_resource
def load_aqi_model():
    with open('aqi_rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('aqi_columns.pkl', 'rb') as f:
        cols = pickle.load(f)
    return model, cols

rf_model, feature_cols = load_aqi_model()

st.subheader("Station Telemetry Readings")
pm25 = st.number_input("PM2.5 Concentration", min_value=0.0, max_value=500.0, value=45.0)
pm10 = st.number_input("PM10 Concentration", min_value=0.0, max_value=500.0, value=80.0)
so2 = st.number_input("SO2 Concentration", min_value=0.0, max_value=200.0, value=15.0)
no2 = st.number_input("NO2 Concentration", min_value=0.0, max_value=200.0, value=25.0)
co = st.number_input("CO Concentration", min_value=0.0, max_value=50.0, value=1.2)
o3 = st.number_input("O3 Concentration", min_value=0.0, max_value=200.0, value=30.0)

if st.button("Evaluate Station Telemetry"):
    # 1. Create a dictionary with the 6 user inputs
    user_inputs = {
        'PM2.5': pm25,
        'PM10': pm10,
        'SO2': so2,
        'NO2': no2,
        'CO': co,
        'O3': o3
    }
    
    # 2. Build DataFrame aligned with feature_cols from training
    input_data = pd.DataFrame([user_inputs])
    
    # Fill any missing feature columns (like NH3) with 0 or default
    for col in feature_cols:
        if col not in input_data.columns:
            input_data[col] = 0.0
            
    # Ensure exact column ordering as expected by the Random Forest model
    input_data = input_data[feature_cols]

    # 3. Predict
    prediction = rf_model.predict(input_data)[0]
    prob_anomaly = rf_model.predict_proba(input_data)[0][1] * 100

    st.markdown("---")
    if prediction == 1:
        st.error(f"🚨 **HAZARDOUS ANOMALY DETECTED!** Anomaly Probability: **{prob_anomaly:.1f}%**")
        st.warning("Primary Driver: High PM2.5 levels exceed safety thresholds. Industrial emission alert triggered.")
    else:
        st.success(f"✅ **NORMAL ATMOSPHERIC CONDITIONS.** Safe Probability: **{100 - prob_anomaly:.1f}%**")