import streamlit as st
import pickle
import numpy as np

# Load the saved model
with open('logistic_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("Titanic Survival Prediction App")

# Input fields
Pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
Sex = st.selectbox("Sex", ['male', 'female'])
Age = st.slider("Age", 0, 100, 25)
SibSp = st.number_input("Number of Siblings/Spouses Aboard", 0, 10, 0)
Parch = st.number_input("Number of Parents/Children Aboard", 0, 10, 0)
Fare = st.number_input("Fare Paid", 0.0, 600.0, 50.0)
Embarked = st.selectbox("Port of Embarkation", ['C', 'Q', 'S'])

# Preprocessing input
sex = 1 if Sex == 'male' else 0
embarked_C = 1 if Embarked == 'C' else 0
embarked_Q = 1 if Embarked == 'Q' else 0
embarked_S = 1 if Embarked == 'S' else 0

features = np.array([[Pclass, sex, Age, SibSp, Parch, Fare, embarked_C, embarked_Q, embarked_S]])

# Predict
if st.button("Predict Survival"):
    prediction = model.predict(features)
    result = "Survived" if prediction[0] == 1 else "Did Not Survive"
    st.success(f"The passenger is likely to: **{result}**")
