

import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Student Performance Analyzer",
    page_icon="🎓",
    layout="centered"
)

# Load Model
model = joblib.load("models/student_model.pkl")

st.title("🎓 Student Performance Analyzer")
st.write("Predict the Math Score based on Reading and Writing Scores.")

reading = st.slider("📖 Reading Score", 0, 100, 50)
writing = st.slider("✍️ Writing Score", 0, 100, 50)

if st.button("Predict Math Score"):
    student = pd.DataFrame({
        "reading score": [reading],
        "writing score": [writing]
    })

    prediction = model.predict(student)

    st.success(f"🎯 Predicted Math Score: {prediction[0]:.2f}")