import streamlit as st
import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pandas as pd

# Load the model
model = joblib.load("model/model.pkl")

# Page config
st.set_page_config(page_title="Food Spoilage Predictor", page_icon="🥦")

st.title("🥦 Food Spoilage Predictor")
st.write("Fill in the details below to predict if food will spoil.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    storage_temp = st.slider("Storage Temperature (°C)", -10, 50, 20)
    temp_deviation = st.slider("Temperature Deviation", 0.0, 10.0, 1.0)
    shelf_life_days = st.number_input("Shelf Life (days)", 1, 365, 7)
    days_remaining = st.number_input("Days Remaining at Purchase", 1, 365, 5)
    spoilage_sensitivity = st.slider("Spoilage Sensitivity", 0.0, 1.0, 0.5)
    handling_score = st.slider("Handling Score", 1, 10, 5)

with col2:
    packaging_score = st.slider("Packaging Score", 1, 10, 5)
    daily_demand = st.number_input("Daily Demand", 1, 1000, 50)
    temp_abuse_events = st.number_input("Temp Abuse Events", 0, 20, 0)
    category = st.selectbox("Category", ['Bakery', 'Meat', 'Dairy', 
                            'Pharmaceuticals', 'Ready_to_Eat', 
                            'Produce', 'Beverages', 'Frozen'])
    region = st.selectbox("Region", ['West', 'Southwest', 'Midwest', 
                          'Northeast', 'Southeast'])

# Encode category and region
cat_map = {'Bakery':0, 'Beverages':1, 'Dairy':2, 'Frozen':3, 
           'Meat':4, 'Pharmaceuticals':5, 'Produce':6, 'Ready_to_Eat':7}
reg_map = {'Midwest':0, 'Northeast':1, 'Southeast':2, 'Southwest':3, 'West':4}

# Predict button
if st.button("🔍 Predict Spoilage"):
    features = np.array([[
        storage_temp, temp_deviation, shelf_life_days,
        days_remaining, spoilage_sensitivity, handling_score,
        packaging_score, daily_demand, temp_abuse_events,
        cat_map[category], reg_map[region]
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0]

    st.divider()

    if prediction == 1:
        st.error(f"⚠️ This food is likely to SPOIL!")
        st.write(f"Spoilage probability: **{probability[1]*100:.1f}%**")
    else:
        st.success(f"✅ This food is NOT likely to spoil.")
        st.write(f"Spoilage probability: **{probability[1]*100:.1f}%**")
