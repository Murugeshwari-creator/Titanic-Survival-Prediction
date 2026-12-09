# STEP 1: Import Libraries

import streamlit as st
import pandas as pd
import joblib


# STEP 2: Page Configuration

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)


# STEP 3: Load Saved Model

@st.cache_resource
def load_model():

    data = joblib.load("titanic_model.pkl")

    return data


data = load_model()

model = data['model']

features = data['features']


# STEP 4: Website Title

st.title("🚢 Titanic Survival Prediction")

st.write(
    "Enter passenger details to predict survival."
)

st.divider()


# STEP 5: User Input

st.subheader("Passenger Details")


pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)


sex = st.selectbox(
    "Gender",
    ["Male", "Female"]
)


age = st.slider(
    "Age",
    min_value=1,
    max_value=100,
    value=25
)


sibsp = st.slider(
    "Siblings / Spouses",
    min_value=0,
    max_value=8,
    value=0
)


parch = st.slider(
    "Parents / Children",
    min_value=0,
    max_value=6,
    value=0
)


fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=520.0,
    value=50.0
)


embarked = st.selectbox(
    "Embarked Location",
    ["Cherbourg", "Queenstown", "Southampton"]
)


# STEP 6: Prediction Button

if st.button("Predict Survival"):

    # Convert inputs into model features

    input_data = pd.DataFrame([{
        'Pclass': pclass,
        'Age': age,
        'SibSp': sibsp,
        'Parch': parch,
        'Fare': fare,
        'Sex_male': int(sex == "Male"),
        'Embarked_Q': int(embarked == "Queenstown"),
        'Embarked_S': int(embarked == "Southampton")
    }])

    # Maintain original feature order

    input_data = input_data[features]

    # Make Prediction

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    survival_probability = probability[1] * 100

    # Display Result

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.success("Passenger is predicted to SURVIVE!")

    else:

        st.error("Passenger is predicted NOT TO SURVIVE.")

    st.write(
        f"Estimated survival probability: {survival_probability:.2f}%"
    )

    st.progress(float(probability[1]))

    st.caption(
        "This is a machine learning prediction, not a guarantee."
    )