# app.py

import streamlit as st
import numpy as np
import joblib
import json
import time

# Page Configuration
st.set_page_config(page_title="Indian Metro House Price Predictor", page_icon="🏘️", layout="wide")

# Cached function to load models
@st.cache_resource
def load_model_and_columns(city):
    """Load the ML model and column data for a specific city."""
    city_lower = city.lower()
    try:
        model = joblib.load(f'{city_lower}_model.pkl')
        with open(f'{city_lower}_columns.json', 'r') as f:
            columns = json.load(f)['columns']
        return model, columns
    except FileNotFoundError:
        return None, None

# Dictionary of local city images
CITY_IMAGES = {
    'Delhi': 'assets/delhi.jpg',
    'Mumbai': 'assets/mumbai.jpg',
    'Bangalore': 'assets/bangalore.jpg',
    'Chennai': 'assets/chennai.jpg',
    'Hyderabad': 'assets/hyderabad.jpg',
    'Kolkata': 'assets/kolkata.jpg'
}

# Sidebar
st.sidebar.title("About the Project")
st.sidebar.info(
    "This application uses a tuned Random Forest Regressor model to predict house prices "
    "in major Indian metropolitan cities based on features like location, area, and number of bedrooms."
)
st.sidebar.title("Created By")
st.sidebar.markdown("Soumyadeep Mukherjee") # Your Name Here

# Main Application
st.title('🏘️ Indian Metro House Price Predictor')
st.markdown("Select a city and input the house details to get an estimated price.")

# City Selection and Dynamic Header
CITIES = ['Bangalore', 'Chennai', 'Delhi', 'Hyderabad', 'Kolkata', 'Mumbai']
selected_city = st.selectbox('**Select a City**', CITIES)

if selected_city:
    st.image(CITY_IMAGES[selected_city], use_container_width=True)
    
    model, model_columns = load_model_and_columns(selected_city)
    
    if model is None:
        st.error(f"Model for {selected_city} not found. Please ensure the model files are present.")
    else:
        st.header(f'Predicting Prices in {selected_city}', divider='rainbow')
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            locations = sorted([col for col in model_columns if col not in ['total_sqft', 'bhk']])
            location = st.selectbox('Location', options=locations)

        with col2:
            sqft = st.number_input('Total Area (in Sq. Ft.)', min_value=300, max_value=20000, value=1200, step=100)

        with col3:
            bhk = st.number_input('Bedrooms (BHK)', min_value=1, max_value=10, value=2, step=1)
        
        if st.button('**Predict Price**', type="primary"):
            with st.spinner('Running the model...'):
                time.sleep(1) 
                
                try:
                    input_data = np.zeros(len(model_columns))
                    
                    sqft_idx = model_columns.index('total_sqft')
                    bhk_idx = model_columns.index('bhk')
                    
                    input_data[sqft_idx] = sqft
                    input_data[bhk_idx] = bhk
                    
                    if location in model_columns:
                        loc_idx = model_columns.index(location)
                        input_data[loc_idx] = 1
                    
                    prediction_lakhs = model.predict([input_data])[0]
                    prediction_crores = prediction_lakhs / 100
                    
                    st.success(f"### Estimated Price: **₹ {prediction_lakhs:,.2f} Lakhs**")
                    if prediction_crores >= 1:
                        st.info(f"Which is approximately **₹ {prediction_crores:.2f} Crores**")
                    
                    st.balloons()
                
                except Exception as e:
                    st.error(f"An error occurred: {e}")