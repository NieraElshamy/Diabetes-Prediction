import pickle
import streamlit as st
import numpy as np

def load_model():
    try:
        with open('src/trained_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("Model file not found. Ensure 'trained_model.pkl' exists in the 'src' folder.")
        st.stop()
    except pickle.UnpicklingError:
        st.error("Failed to load the model. The file might be corrupted or not a valid pickle file.")
        st.write("To fix this issue:")
        st.write("1. Verify the `trained_model.pkl` file in the `src` folder.")
        st.write("2. If corrupted, re-train and save the model using the correct process.")
        st.stop()

def main():
    st.title(" Diabetes Prediction App")

    pregnancies = st.number_input(
        "Pregnancies", 
        min_value=0, 
        max_value=20, 
        step=1)
    glucose = st.number_input(
        "Glucose", 
        min_value=0, 
        max_value=200, 
        step=1)
    blood_pressure = st.number_input(
        "Blood Pressure", 
        min_value=0, 
        max_value=150, 
        step=1)
    skin_thickness = st.number_input(
        "Skin Thickness", 
        min_value=0, 
        max_value=100, 
        step=1)
    insulin = st.number_input(
        "Insulin", 
        min_value=0, 
        max_value=900, 
        step=1)
    bmi = st.number_input(
        "Body Mass Index (BMI)", 
        min_value=0.0, 
        max_value=70.0, 
        step=0.1)
    dpf = st.number_input(
        "Diabetes Pedigree Function", 
        min_value=0.0, 
        max_value=2.5, 
        step=0.01)
    age = st.number_input(
        "Age", 
        min_value=0, 
        max_value=120, 
        step=1)

    model = load_model()

    if st.button("Predict"):
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
        prediction = model.predict(input_data)
        if prediction[0] == 1:
            st.success("The person is have diabetes.")
        else:
            st.success("The person is not have diabetes.")

if __name__ == "__main__":
    main()
