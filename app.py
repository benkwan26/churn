import streamlit as st
import joblib
import numpy as np

scaler = joblib.load('models/scaler.pkl')
model = joblib.load('models/model.pkl')

st.title("Churn Prediction App")

with st.form("churn_predict"):
    st.write("Please enter the values below.")
    
    age = st.number_input("Age:", min_value=10, max_value=100, value=30)
    tenure = st.number_input("Tenure:", min_value=0, max_value=130, value=10)
    monthly_charge = st.number_input("Monthly Charge:", min_value=30, max_value=150)
    gender = st.selectbox("Gender:", ['Male', 'Female'])

    st.divider()

    submitted = st.form_submit_button("Predict")

    if submitted:
        gender_female, gender_male = (True, False) if gender == 'Female' else (False, True)

        X = [age, tenure, monthly_charge, gender_female, gender_male]
        X_array = scaler.transform([np.array(X)])

        prediction = "Churn" if model.predict(X_array)[0] else "Not Churn"

        st.write(f"Predicted: {prediction}")