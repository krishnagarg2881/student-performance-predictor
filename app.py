import streamlit as st
import pandas as pd
import joblib

# Load data
df = pd.read_csv("data.csv")

# Load model
model = joblib.load("model.pkl")

# Title
st.title("🎓 Student Performance Predictor")
st.markdown("Enter student details to predict exam score")

# Sidebar inputs
st.sidebar.header("Input Features")

hours = st.sidebar.slider("Study Hours", 0, 12)
sleep = st.sidebar.slider("Sleep Hours", 0, 10)
attendance = st.sidebar.slider("Attendance (%)", 0, 100)

# Prediction
if st.button("Predict"):
    result = model.predict([[hours, sleep, attendance]])
    st.success(f"Predicted Score: {result[0]:.2f}")

# 📊 Graph (NO matplotlib)
st.subheader("Hours Studied vs Score")

chart_data = df[['hours_studied', 'final_score']]
st.scatter_chart(chart_data)

# 📈 Feature Importance
st.subheader("Feature Importance")

importance = model.feature_importances_
features = ['hours_studied', 'sleep_hours', 'attendance']

imp_df = pd.DataFrame({
    'Feature': features,
    'Importance': importance
})

st.bar_chart(imp_df.set_index('Feature'))