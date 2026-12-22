import streamlit as st
import pandas as pd
import joblib

# 1. Load the saved model and column names
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# 2. Configure the page
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="centered")
st.title("📊 Telecom Customer Churn Predictor")
st.write("Enter a customer's details below to predict their risk of leaving next month.")

# 3. Collect user inputs cleanly in two columns
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (Months with company)", min_value=0, max_value=72, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=150.0, value=70.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges))
    senior_citizen = st.selectbox("Senior Citizen?", ["No", "Yes"])

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )
    paperless_billing = st.selectbox("Paperless Billing?", ["Yes", "No"])

# 4. Run prediction when the user clicks the button
if st.button("Predict Churn Risk", type="primary"):
    # Create a single-row DataFrame filled with 0s for all 30 trained columns
    input_data = pd.DataFrame(0.0, index=[0], columns=model_columns)

    # Fill in numeric values
    input_data["SeniorCitizen"] = 1.0 if senior_citizen == "Yes" else 0.0
    input_data["tenure"] = float(tenure)
    input_data["MonthlyCharges"] = float(monthly_charges)
    input_data["TotalCharges"] = float(total_charges)

    # Flip the matching One-Hot Encoded columns to 1.0
    # (Remember: drop_first=True dropped "Month-to-month", "DSL", "Bank transfer (automatic)", etc.)
    if contract == "One year" and "Contract_One year" in input_data.columns:
        input_data["Contract_One year"] = 1.0
    elif contract == "Two year" and "Contract_Two year" in input_data.columns:
        input_data["Contract_Two year"] = 1.0

    if internet_service == "Fiber optic" and "InternetService_Fiber optic" in input_data.columns:
        input_data["InternetService_Fiber optic"] = 1.0
    elif internet_service == "No" and "InternetService_No" in input_data.columns:
        input_data["InternetService_No"] = 1.0

    payment_col = f"PaymentMethod_{payment_method}"
    if payment_col in input_data.columns:
        input_data[payment_col] = 1.0

    if paperless_billing == "Yes" and "PaperlessBilling_Yes" in input_data.columns:
        input_data["PaperlessBilling_Yes"] = 1.0

    # 5. Predict probability and class
    churn_prob = model.predict_proba(input_data)[0][1]
    prediction = model.predict(input_data)[0]

    # 6. Display the result clearly
    st.divider()
    st.subheader(f"Churn Probability: {churn_prob * 100:.1f}%")
    st.progress(float(churn_prob))

    if prediction == 1:
        st.error("⚠️ **High Risk:** This customer is likely to churn. Consider offering a retention discount or long-term contract incentive.")
    else:
        st.success("✅ **Low Risk:** This customer is likely to stay.")
