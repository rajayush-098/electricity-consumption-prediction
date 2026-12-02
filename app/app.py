# ============================================
# ELECTRICITY CONSUMPTION PREDICTION
# Machine Learning + Streamlit Web Application
# ============================================

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ============================================
# 1. PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Electricity Consumption Predictor",
    page_icon="⚡",
    layout="wide"
)


# ============================================
# 2. LOAD TRAINED MODEL
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "final_electricity_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()


# ============================================
# 3. CUSTOM CSS
# ============================================

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.title {
    font-size: 38px;
    font-weight: bold;
    color: #15803d;
}

.subtitle {
    font-size: 17px;
    color: #64748b;
}

.result-box {
    padding: 25px;
    border-radius: 12px;
    background-color: #dcfce7;
    text-align: center;
}

.result-value {
    font-size: 36px;
    font-weight: bold;
    color: #166534;
}

</style>
""", unsafe_allow_html=True)


# ============================================
# 4. HEADER
# ============================================

st.markdown(
    '<div class="title">⚡ Electricity Consumption Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Predict electricity consumption using Machine Learning.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================
# 5. SIDEBAR INFORMATION
# ============================================

st.sidebar.title("About Project")

st.sidebar.write("""
This project uses Machine Learning
to estimate electricity consumption
based on environmental and building
usage information.
""")

st.sidebar.subheader("Final Model")

st.sidebar.success("Linear Regression")

st.sidebar.write("Evaluation Results:")

st.sidebar.write("MAE: 4.0890")
st.sidebar.write("RMSE: 4.9958")
st.sidebar.write("R² Score: 0.5927")

st.sidebar.divider()

st.sidebar.caption(
    "Developed using Python, Pandas, "
    "Scikit-learn and Streamlit."
)


# ============================================
# 6. INPUT FORM
# ============================================

st.header("Enter Building Information")

st.write(
    "Provide the following details to estimate "
    "electricity consumption."
)

with st.form("prediction_form"):

    # ----------------------------------------
    # ENVIRONMENTAL INFORMATION
    # ----------------------------------------

    st.subheader("🌡️ Environmental Information")

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.number_input(
            "Temperature",
            min_value=-50.0,
            max_value=60.0,
            value=25.0,
            step=0.5
        )

    with col2:
        humidity = st.number_input(
            "Humidity",
            min_value=0.0,
            max_value=100.0,
            value=50.0,
            step=1.0
        )

    st.divider()

    # ----------------------------------------
    # BUILDING INFORMATION
    # ----------------------------------------

    st.subheader("🏢 Building Information")

    col1, col2 = st.columns(2)

    with col1:
        square_footage = st.number_input(
            "Building Area (Square Footage)",
            min_value=1.0,
            value=1500.0,
            step=100.0
        )

    with col2:
        occupancy = st.number_input(
            "Number of Occupants",
            min_value=0,
            value=5,
            step=1
        )

    st.divider()

    # ----------------------------------------
    # ELECTRICITY USAGE INFORMATION
    # ----------------------------------------

    st.subheader("💡 Electricity Usage Information")

    col1, col2 = st.columns(2)

    with col1:
        hvac_usage = st.selectbox(
            "HVAC Usage",
            ["On", "Off"]
        )

    with col2:
        lighting_usage = st.selectbox(
            "Lighting Usage",
            ["On", "Off"]
        )

    renewable_energy = st.number_input(
        "Renewable Energy",
        min_value=0.0,
        value=10.0,
        step=1.0
    )

    st.divider()

    # ----------------------------------------
    # DATE AND TIME INFORMATION
    # ----------------------------------------

    st.subheader("📅 Date and Time Information")

    col1, col2 = st.columns(2)

    with col1:
        day_of_week = st.selectbox(
            "Day of Week",
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday"
            ]
        )

    with col2:
        holiday = st.selectbox(
            "Is it a Holiday?",
            ["No", "Yes"]
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        hour = st.slider(
            "Hour",
            min_value=0,
            max_value=23,
            value=12
        )

    with col2:
        day = st.number_input(
            "Day of Month",
            min_value=1,
            max_value=31,
            value=15
        )

    with col3:
        month = st.selectbox(
            "Month",
            list(range(1, 13)),
            index=0
        )

    # Calculate weekend automatically
    is_weekend = 1 if day_of_week in [
        "Saturday",
        "Sunday"
    ] else 0

    st.info(
        f"Weekend status: {'Yes' if is_weekend else 'No'}"
    )

    st.divider()

    # ----------------------------------------
    # PREDICTION BUTTON
    # ----------------------------------------

    submitted = st.form_submit_button(
        "⚡ Predict Electricity Consumption",
        use_container_width=True
    )


# ============================================
# 7. MAKE PREDICTION
# ============================================

if submitted:

    # Create input dataframe
    input_data = pd.DataFrame([{

        "Temperature": temperature,

        "Humidity": humidity,

        "SquareFootage": square_footage,

        "Occupancy": occupancy,

        "HVACUsage": hvac_usage,

        "LightingUsage": lighting_usage,

        "RenewableEnergy": renewable_energy,

        "DayOfWeek": day_of_week,

        "Holiday": holiday,

        "Hour": hour,

        "Day": day,

        "Month": month,

        "IsWeekend": is_weekend

    }])

    # Predict
    try:

        prediction = model.predict(input_data)[0]

        # ------------------------------------
        # DISPLAY RESULT
        # ------------------------------------

        st.success("Prediction completed successfully!")

        st.subheader("📊 Prediction Result")

        st.markdown(
            f"""
            <div class="result-box">
                <p>Predicted Electricity Consumption</p>
                <div class="result-value">
                    {prediction:.2f}
                </div>
                <p>Dataset units</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        # ------------------------------------
        # SHOW INPUT SUMMARY
        # ------------------------------------

        st.subheader("Input Summary")

        st.dataframe(
            input_data,
            use_container_width=True
        )

        st.caption(
            "This is an estimate generated by the trained "
            "Linear Regression model. Actual consumption "
            "may differ."
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ============================================
# 8. FOOTER
# ============================================

st.divider()

st.markdown(
    "<center>Electricity Consumption Prediction "
    "Using Machine Learning</center>",
    unsafe_allow_html=True
)