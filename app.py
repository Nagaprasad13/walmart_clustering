import streamlit as st
import numpy as np
import pickle

# Load pickled artifacts
with open('scalar.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('pca.pkl', 'rb') as f:
    pca = pickle.load(f)
with open('random_forest.pkl', 'rb') as f:
    model_rf = pickle.load(f)

# Streamlit UI
st.title("Walmart Weekly Sales Predictor")

# Define all features except 'Weekly_Sales' and 'Date'
features = [
    'Store', 'Holiday_Flag', 'Temperature', 'Fuel_Price',
    'CPI', 'Unemployment', 'Year', 'Month', 'Week', 'Is_Summer', 'Is_Winter'
]

user_input = []
for feat in features:
    val = st.number_input(f"Enter {feat}", step=1.0 if feat != 'Store' and feat != 'Holiday_Flag' else 1)
    user_input.append(val)

if st.button("Predict Weekly Sales"):
    input_arr = np.array(user_input).reshape(1, -1)
    X_scaled = scaler.transform(input_arr)
    X_pca = pca.transform(X_scaled)
    pred = model_rf.predict(X_scaled)  # Use X_scaled or X_pca based on your model training
    st.success(f"Predicted Weekly Sales: ${pred[0]:,.2f}")
