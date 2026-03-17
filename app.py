import streamlit as st
import numpy as np
import pickle

# -------------------------------------------------------
# LOAD MODEL & ENCODERS
# -------------------------------------------------------
model = pickle.load(open("model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

# -------------------------------------------------------
# PAGE CONFIG (Modern UI)
# -------------------------------------------------------
st.set_page_config(page_title="Stress Predictor", layout="centered")

st.title("🧠 Student Stress Prediction App")
st.markdown("Predict stress level based on lifestyle habits")
# -------------------------------------------------------
# SAFE ENCODER FUNCTION (PREVENTS UNSEEN LABEL ERROR)
# -------------------------------------------------------
def safe_transform(encoder, value):
    value = str(value).lower().strip()
    classes = [c.lower() for c in encoder.classes_]

    if value in classes:
        index = classes.index(value)
        return encoder.transform([encoder.classes_[index]])[0]
    else:
        return encoder.transform([encoder.classes_[0]])[0]  # fallback
# -------------------------------------------------------
# USER INPUT
# -------------------------------------------------------
age = st.slider("Age", 15, 30, 20)
gender = st.selectbox("Gender", encoders["Gender"].classes_)
mood = st.selectbox("Mood", encoders["Mood"].classes_)
social_media = st.selectbox("Social Media Usage", encoders["Social_Media_Usage"].classes_)

screen_hours = st.slider("Screen Time (hours)", 1, 10, 5)
sleep_hours = st.slider("Sleep Hours", 3, 10, 7)

# -------------------------------------------------------
# ENCODE INPUT
# -------------------------------------------------------
gender_encoded = safe_transform(encoders["Gender"], gender)
mood_encoded = safe_transform(encoders["Mood"], mood)
social_encoded = safe_transform(encoders["Social_Media_Usage"], social_media)

# -------------------------------------------------------
# PREDICTION BUTTON
# -------------------------------------------------------
if st.button("Predict Stress Level"):

    input_data = np.array([[mood_encoded, screen_hours, sleep_hours,
                            gender_encoded, age, social_encoded]])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Stress Level: {round(prediction, 2)}")

    # ---------------------------------------------------
    # SIMPLE GRAPH INSIDE APP
    # ---------------------------------------------------
    st.subheader("📊 Input Summary")

    chart_data = {
        "Feature": ["Screen Time", "Sleep Hours", "Age"],
        "Value": [screen_hours, sleep_hours, age]
    }

    st.bar_chart(chart_data, x="Feature", y="Value")