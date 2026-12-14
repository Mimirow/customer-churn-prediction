import streamlit as st
import pandas as pd
import joblib

# Load the saved model package
saved_data = joblib.load("customer_churn_model.pkl")

# Extract the model, scaler, and feature information
model = saved_data["model"]
scaler = saved_data["scaler"]
feature_names = saved_data["feature_names"]
feature_min = saved_data["feature_min"]
feature_max = saved_data["feature_max"]
# Configure the app page
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Display the welcome banner
st.markdown("""
<div class="intro-card">
    <h3>Welcome to ChurnInsight AI</h3>
    <p>
        Understand customer behaviour and predict the likelihood
        of a customer leaving a service using machine learning.
        Enter customer details below to get your prediction.
    </p>
</div>
""", unsafe_allow_html=True)

# Main customer information
st.subheader("👤 Customer Information")
st.write("Enter the customer's basic account details.")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.number_input(
        "Customer Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

with col2:
    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

with col3:
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=18.0,
        max_value=119.0,
        value=70.0
    )
    

# Additional customer details
st.subheader("⚙️ Additional Customer Details")
st.write("Provide more information about the customer's services.")

with st.expander("Customer profile and services", expanded=True):

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Has a Partner?", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

    with col2:
        if phone_service == "No":
            multiple_lines = "No phone service"
            st.info("Multiple Lines: Not applicable")
        else:
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes"]
            )

        internet_service = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )

        if internet_service == "No":
            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            st.info("Internet-based services: Not applicable")
        else:
            online_security = st.selectbox(
                "Online Security", ["No", "Yes"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes"]
            )

    with col3:
        if internet_service == "No":
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"
        else:
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes"]
            )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["No", "Yes"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    total_charges = st.slider(
        "Total Charges ($)",
        min_value=float(feature_min["TotalCharges"]),
        max_value=float(feature_max["TotalCharges"]),
        value=float(feature_min["TotalCharges"]),
        step=10.0
    )

# Convert customer selections into the model's numerical format
input_data = {feature: 0 for feature in feature_names}

# Numerical features
input_data["tenure"] = tenure
input_data["MonthlyCharges"] = monthly_charges
input_data["TotalCharges"] = total_charges
input_data["SeniorCitizen"] = int(senior_citizen == "Yes")

# Basic customer information
input_data["gender_Male"] = int(gender == "Male")
input_data["Partner_Yes"] = int(partner == "Yes")
input_data["Dependents_Yes"] = int(dependents == "Yes")
input_data["PhoneService_Yes"] = int(phone_service == "Yes")

# Multiple lines
input_data["MultipleLines_No phone service"] = int(
    multiple_lines == "No phone service"
)
input_data["MultipleLines_Yes"] = int(multiple_lines == "Yes")

# Internet service
input_data["InternetService_Fiber optic"] = int(
    internet_service == "Fiber optic"
)
input_data["InternetService_No"] = int(internet_service == "No")

# Additional internet services
internet_features = {
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies
}

for feature, choice in internet_features.items():
    input_data[f"{feature}_No internet service"] = int(
        choice == "No internet service"
    )
    input_data[f"{feature}_Yes"] = int(choice == "Yes")

# Contract type
input_data["Contract_One year"] = int(contract == "One year")
input_data["Contract_Two year"] = int(contract == "Two year")

# Billing and payment
input_data["PaperlessBilling_Yes"] = int(paperless_billing == "Yes")
input_data["PaymentMethod_Credit card (automatic)"] = int(
    payment_method == "Credit card (automatic)"
)
input_data["PaymentMethod_Electronic check"] = int(
    payment_method == "Electronic check"
)
input_data["PaymentMethod_Mailed check"] = int(
    payment_method == "Mailed check"
)

# Arrange the inputs in the same order used during model training
customer_data = pd.DataFrame([input_data], columns=feature_names)

# Generate customer churn prediction
if st.button("Analyse Customer", use_container_width=True):

    errors = []

    if phone_service == "No" and multiple_lines != "No phone service":
        errors.append("Check the Multiple Lines selection.")

    if phone_service == "Yes" and multiple_lines == "No phone service":
        errors.append("Check the Multiple Lines selection.")

    internet_choices = [
        online_security, online_backup, device_protection,
        tech_support, streaming_tv, streaming_movies
    ]

    if internet_service == "No" and any(
        choice != "No internet service" for choice in internet_choices
    ):
        errors.append("Check the internet-related service selections.")

    if internet_service != "No" and any(
        choice == "No internet service" for choice in internet_choices
    ):
        errors.append("Check the internet-related service selections.")

    if errors:
        for error in errors:
            st.error(error)

    else:
        customer_scaled = scaler.transform(customer_data)

        prediction = model.predict(customer_scaled)[0]
        churn_probability = model.predict_proba(customer_scaled)[0][1]

        st.divider()
        st.subheader("Your Prediction Result")

        if prediction == 1:
            st.error("⚠️ Likely to Leave")

            probability = churn_probability
            result_text = "Likelihood of leaving"

        else:
            st.success("✅ Likely to Stay")

            probability = 1 - churn_probability
            result_text = "Likelihood of staying"

        st.metric(
            label=result_text,
            value=f"{probability * 100:.1f}%"
        )

        st.progress(float(probability))

        st.caption(
            "This percentage represents the model's estimated "
            "likelihood of the predicted customer outcome."
        )

# Apply a bold, dark ChurnInsight AI design
st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(ellipse at top left, #35205F 0%, transparent 45%),
        linear-gradient(135deg, #100D20, #19132D 55%, #101B32);
    color: #F7F0FF;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label,
[data-testid="stMarkdownContainer"] {
    color: #F4ECFF !important;
}

/* Welcome banner */
.intro-card {
    background: linear-gradient(115deg, #421B85, #9B258E, #D52E83);
    padding: 32px;
    border: 1px solid #C65BFA;
    border-radius: 20px;
    margin: 12px 0 28px;
    box-shadow: 0 10px 35px rgba(173, 55, 255, .22);
}

.intro-card h3 {
    color: #FFFFFF !important;
}

.intro-card p {
    color: #FCEAFF !important;
}

/* Customer profile panel */
div[data-testid="stExpander"] {
    background: linear-gradient(145deg, #211938, #292044);
    border: 1px solid #8D4DEB;
    border-radius: 18px;
    padding: 10px;
    box-shadow: 0 8px 25px rgba(0, 0, 0, .22);
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
    color: #E9B9FF !important;
    font-weight: 700 !important;
}

/* Input labels */
div[data-testid="stWidgetLabel"] p {
    color: #E9D9FF !important;
    font-weight: 600;
}

/* Dropdowns and number inputs */
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input {
    background: #171329 !important;
    color: #FFFFFF !important;
    border: 1px solid #9862E8 !important;
    border-radius: 10px;
}

/* Slider */
div[data-testid="stSlider"] {
    color: #E8B5FF !important;
}

/* Buttons */
div.stButton > button {
    background: linear-gradient(90deg, #782BDF, #D52E9B);
    color: #FFFFFF !important;
    border: 1px solid #D77AFF;
    border-radius: 12px;
    font-weight: 700;
    padding: .75rem 1.5rem;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #A13DFF, #F03CBA);
    border: 1px solid #FFFFFF;
}

/* Prediction metric */
div[data-testid="stMetric"] {
    background: #241A3B;
    border: 1px solid #9B59E8;
    border-radius: 14px;
    padding: 18px;
}

</style>
""", unsafe_allow_html=True)
