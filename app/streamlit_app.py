from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# =========================
# 1. Configuration
# =========================

st.set_page_config(
    page_title="Student Mental Health Risk Prediction", page_icon="🧠", layout="wide"
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "mental_health_model.joblib"


# =========================
# 2. Load Model
# =========================


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error(f"Model not found: {MODEL_PATH}")
    st.stop()
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# =========================
# 3. Header
# =========================

st.title("🧠 Student Mental Health Risk Prediction")

st.markdown("""
    This application uses a Machine Learning model
    to estimate a student's mental health risk category
    based on academic, lifestyle and social factors.

    **This is an educational prediction tool, not a clinical diagnosis.**
    """)

st.divider()


# =========================
# 4. Input Form
# =========================

st.subheader("Student Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Personal Information")

        age = st.number_input("Age", min_value=1, max_value=100, value=21)

        gender = st.selectbox("Gender", ["Female", "Male", "Other"])

        year_of_study = st.number_input("Year of Study", min_value=1, value=2)

        part_time_job = st.selectbox("Part-Time Job", ["Yes", "No"])

        previous_history = st.selectbox("Previous Mental Health History", ["Yes", "No"])

    with col2:
        st.markdown("### Academic Information")

        gpa = st.number_input("GPA", min_value=0.0, max_value=5.0, value=3.0, step=0.1)

        attendance_rate = st.number_input(
            "Attendance Rate (%)", min_value=0.0, max_value=100.0, value=85.0
        )

        study_hours_per_week = st.number_input(
            "Study Hours Per Week", min_value=0.0, max_value=168.0, value=20.0, step=0.5
        )

    st.divider()

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("### Lifestyle Information")

        sleep_hours = st.number_input("Sleep Hours", min_value=0.0, value=7.0, step=0.5)

        physical_activity = st.selectbox(
            "Physical Activity", ["Low", "Moderate", "High"]
        )

        diet_quality = st.selectbox("Diet Quality", ["Poor", "Average", "Good"])

    with col4:
        st.markdown("### Social & Financial Information")

        social_media_hours = st.number_input(
            "Social Media Hours", min_value=0.0, value=2.0, step=0.5
        )

        screen_time_hours = st.number_input(
            "Screen Time Hours", min_value=0.0, value=5.0, step=0.5
        )

        financial_stress = st.number_input("Financial Stress", value=3.0, step=1.0)

        family_support = st.number_input("Family Support", value=3.0, step=1.0)

    st.divider()

    submitted = st.form_submit_button(
        "Predict Mental Health Risk", use_container_width=True
    )


# =========================
# 5. Prediction
# =========================

if submitted:

    input_data = pd.DataFrame(
        [
            {
                "Age": age,
                "Year_of_Study": year_of_study,
                "Sleep_Hours": sleep_hours,
                "Study_Hours": study_hours_per_week / 7,
                "GPA": gpa,
                "Social_Media_Hours": social_media_hours,
                "Screen_Time_Hours": screen_time_hours,
                "Financial_Stress": financial_stress,
                "Family_Support": family_support,
                "Attendance_Rate": attendance_rate,
                "Gender": gender,
                "Part_Time_Job": part_time_job,
                "Previous_Mental_Health_History": previous_history,
                "Physical_Activity": physical_activity,
                "Diet_Quality": diet_quality,
            }
        ]
    )

    try:
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        classes = model.classes_

        st.divider()
        st.subheader("Prediction Result")

        st.metric(label="Predicted Risk Category", value=str(prediction))

        st.markdown("### Class Probabilities")

        probability_df = pd.DataFrame(
            {"Risk Category": classes, "Probability": probabilities}
        )

        probability_df = probability_df.sort_values(by="Probability", ascending=False)

        for _, row in probability_df.iterrows():

            category = row["Risk Category"]
            probability = float(row["Probability"])

            st.write(f"**{category}** — {probability:.2%}")

            st.progress(probability)

    except Exception as error:
        st.error(f"Prediction failed: {error}")
