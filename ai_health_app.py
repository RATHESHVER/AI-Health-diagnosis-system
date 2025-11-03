# =====================================
# AI Health Diagnostic - Streamlit UI
# =====================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -------------------------------
# 1️⃣ Load Saved Files
# -------------------------------
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("power_transformer.pkl", "rb") as f:
    pt = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

with open("train_columns.pkl", "rb") as f:
    train_columns = pickle.load(f)

# -------------------------------
# 2️⃣ Streamlit App Layout
# -------------------------------
st.set_page_config(page_title="AI Health Diagnostic", layout="centered")
st.title("🩺 AI Health Diagnostic Tool")
st.write("Enter your details below:")

# -------------------------------
# 3️⃣ User Input
# -------------------------------
Age = st.number_input("Age", min_value=0, max_value=120, value=30)
Gender = st.selectbox("Gender", ["Male", "Female"])
Fever = st.selectbox("Fever", ["Yes", "No"])
Cough = st.selectbox("Cough", ["Yes", "No"])
Fatigue = st.selectbox("Fatigue", ["Yes", "No"])
Difficulty_Breathing = st.selectbox("Difficulty Breathing", ["Yes", "No"])
Blood_Pressure = st.selectbox("Blood Pressure", ["Low", "Normal", "High"])
Cholesterol_Level = st.selectbox("Cholesterol Level", ["Low", "Normal", "High"])

# -------------------------------
# 4️⃣ Create DataFrame
# -------------------------------
user_input = pd.DataFrame({
    "Age": [Age],
    "Gender": [Gender],
    "Fever": [Fever],
    "Cough": [Cough],
    "Fatigue": [Fatigue],
    "Difficulty Breathing": [Difficulty_Breathing],
    "Blood Pressure": [Blood_Pressure],
    "Cholesterol Level": [Cholesterol_Level]
})

# -------------------------------
# 5️⃣ One-Hot Encoding + Add Missing Columns
# -------------------------------
user_encoded = pd.get_dummies(user_input, drop_first=True)

for col in train_columns:
    if col not in user_encoded.columns:
        user_encoded[col] = 0  # fill missing columns

user_encoded = user_encoded[train_columns]  # ensure same column order

# -------------------------------
# 6️⃣ Scaling + Power Transform
# -------------------------------
user_scaled = pt.transform(scaler.transform(user_encoded))

# -------------------------------
# 7️⃣ Prediction Button
# -------------------------------
if st.button("Predict Disease"):
    pred_encoded = model.predict(user_scaled)[0]
    pred_disease = le.inverse_transform([pred_encoded])[0]
    
    pred_proba = model.predict_proba(user_scaled)[0]
    confidence = np.max(pred_proba)
    
    st.subheader("🩺 Prediction Result")
    st.write(f"**Predicted Disease:** {pred_disease}")
    st.write(f"**Outcome:** {'Positive' if pred_disease != 'No Disease' else 'No Disease'}")
    st.write(f"**Confidence:** {confidence*100:.2f}%")
