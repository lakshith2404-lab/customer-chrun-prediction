import streamlit as st
import pandas as pd
import joblib

model = joblib.load("random_forest_model.pkl")
feature_names = joblib.load("feature_names.pkl")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Customer Churn Prediction System")
st.write("Enter customer information to estimate churn risk.")

st.subheader("Customer Information")

tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=500.0)

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"]
)

internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

paperless = st.selectbox(
    "Paperless Billing",
    ["Yes", "No"]
)

if st.button("Predict Churn"):
    customer = pd.DataFrame(0, index=[0], columns=feature_names)

    customer["tenure"] = tenure
    customer["MonthlyCharges"] = monthly_charges
    customer["TotalCharges"] = total_charges

    contract_col = {
        "One year": "Contract_One year",
        "Two year": "Contract_Two year"
    }.get(contract)

    if contract_col in customer.columns:
        customer[contract_col] = 1

    internet_col = {
        "Fiber optic": "InternetService_Fiber optic",
        "No": "InternetService_No"
    }.get(internet)

    if internet_col in customer.columns:
        customer[internet_col] = 1

    if paperless == "Yes" and "PaperlessBilling_Yes" in customer.columns:
        customer["PaperlessBilling_Yes"] = 1

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0][1]

    st.subheader("Prediction Result")
    st.metric("Churn Probability", f"{probability * 100:.2f}%")

    if prediction == 1:
        st.error("⚠️ Customer is likely to churn.")
        st.write("Consider retention offers or customer support follow-up.")
    else:
        st.success("✅ Customer is likely to stay.")
