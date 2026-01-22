import streamlit as st
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load model
with open('model/wine_cultivar_model.pkl', 'rb') as file:
    model = pickle.load(file)

st.title("Wine Cultivar Origin Prediction")
st.write("Enter wine chemical properties to predict the cultivar.")

alcohol = st.number_input("Alcohol (%)", 10.0, 15.0, 12.5)
malic_acid = st.number_input("Malic Acid (g/L)", 0.0, 6.0, 2.0)
ash = st.number_input("Ash (g/L)", 1.0, 3.0, 2.0)
alcalinity_of_ash = st.number_input("Alcalinity of Ash", 10.0, 30.0, 20.0)
magnesium = st.number_input("Magnesium (mg/L)", 70, 150, 100)
total_phenols = st.number_input("Total Phenols (g/L)", 0.5, 5.0, 2.5)

if st.button("Predict Cultivar"):
    input_data = pd.DataFrame([[alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols]],
                              columns=['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium',
                                       'total_phenols'])

    scaler = StandardScaler()
    input_scaled = scaler.fit_transform(input_data)  # scale single sample
    prediction = model.predict(input_scaled)[0]
    cultivar_name = wine.target_names[prediction]

    st.success(f"Predicted Cultivar: {cultivar_name}")
