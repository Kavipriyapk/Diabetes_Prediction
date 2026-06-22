import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.title("Healthcare Diabetes Prediction System")

st.header("Enter Patient Details")

pregnancies=st.number_input(
    "Pregnancies",
    value=None,
    placeholder="Enter pregnancies"
)

glucose=st.number_input(
    "Glucose",
    value=None,
    placeholder="Enter glucose"
)

bloodpressure=st.number_input(
    "Blood Pressure",
    value=None,
    placeholder="Enter blood pressure"
)

skinthickness=st.number_input(
    "Skin Thickness",
    value=None,
    placeholder="Enter skin thickness"
)

insulin=st.number_input(
    "Insulin",
    value=None,
    placeholder="Enter insulin"
)

bmi=st.number_input(
    "BMI",
    value=None,
    placeholder="Enter BMI"
)

dpf=st.number_input(
    "Diabetes Pedigree Function",
    value=None,
    placeholder="Enter DPF"
)

age=st.number_input(
    "Age",
    value=None,
    placeholder="Enter age"
)

if st.button("Predict"):

    input_data=np.array([
        pregnancies,
        glucose,
        bloodpressure,
        skinthickness,
        insulin,
        bmi,
        dpf,
        age
    ]).reshape(1,-1)

    scaled_data=scaler.transform(input_data)

    prediction=model.predict(scaled_data)

    if prediction[0]==1:
        st.error("Diabetes Detected")
    else:
        st.success("No Diabetes Detected")

st.header("Algorithm Comparison")

results=pd.DataFrame({

"Algorithm":[
"Logistic Regression",
"Decision Tree",
"Random Forest",
"KNN",
"SVM"
],

"Accuracy":[
75.3,
75.3,
72.1,
69.5,
73.3
]

})

st.dataframe(results)

plt.figure()

plt.bar(
results["Algorithm"],
results["Accuracy"]
)

plt.xticks(rotation=30)

st.pyplot(plt)