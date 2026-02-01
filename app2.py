import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import plotly.graph_objects as go
import pandas as pd

# --- Configuration ---
# This must match the file saved by your training script
MODEL_PATH = 'hurricane_intensity_model.h5'
# This must match the IMG_SIZE used during training
IMG_SIZE = (96, 96) 
PAGE_TITLE = "Cyclone Intensity Predictor"
PAGE_ICON = "🌀"

# --- Model Loading ---
@st.cache_resource
def load_prediction_model(model_path):
    """
    Loads the trained Keras model from the specified path.
    """
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading the model: {e}")
        st.error(f"Please ensure '{MODEL_PATH}' is in the same directory as this script.")
        return None

# --- Image Preprocessing ---
def preprocess_image(image):
    """
    Preprocesses the uploaded image to the same format as the training data.
    """
    img_array = np.array(image)
    if img_array.ndim == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    resized_img = cv2.resize(img_array.astype(np.float32), IMG_SIZE)
    
    min_pixel, max_pixel = np.min(resized_img), np.max(resized_img)
    if max_pixel > min_pixel:
        normalized_img = (resized_img - min_pixel) / (max_pixel - min_pixel)
    else:
        normalized_img = resized_img
        
    final_img = np.expand_dims(normalized_img, axis=[0, -1])
    return final_img

# --- UI & Visualization Components ---
def add_bg_from_url():
    """
    Adds a background image with a dark overlay to the app for better visual appeal.
    """
    st.markdown(
         f"""
         <style>
         [data-testid="stAppViewContainer"] > .main {{
             background-image: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)), url("https://images.unsplash.com/photo-1594168297924-972175713330?auto=format&fit=crop&w=1950&q=80");
             background-size: cover;
             background-position: center center;
             background-repeat: no-repeat;
             background-attachment: fixed;
         }}
         [data-testid="stSidebar"] > div:first-child {{
             background-color: rgba(20,20,30,0.8);
             background-attachment: fixed;
         }}
        [data-testid="stHeader"] {{
            background: rgba(0,0,0,0);
        }}
         </style>
         """,
         unsafe_allow_html=True
     )

def create_gauge_chart(value):
    """
    Creates a Plotly gauge chart for the predicted wind speed.
    """
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = value,
        title = {'text': "Current Wind Speed (knots)"},
        gauge = {
            'axis': {'range': [0, 160]},
            'bar': {'color': "rgba(255,255,255,0.7)"},
            'steps' : [
                 {'range': [0, 33], 'color': 'cyan'},
                 {'range': [34, 63], 'color': 'lightgreen'},
                 {'range': [64, 82], 'color': 'yellow'},
                 {'range': [83, 95], 'color': 'orange'},
                 {'range': [96, 112], 'color': 'lightcoral'},
                 {'range': [113, 136], 'color': 'red'},
                 {'range': [137, 160], 'color': 'purple'}],
        }))
    fig.update_layout(
        height=300, 
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': 'white'}
    )
    return fig

def create_intensification_chart(predicted_wind_speed):
    """
    Creates a hypothetical intensification line chart leading up to the prediction.
    """
    # Create plausible historical data points for the graph
    time_hours = np.linspace(-48, 0, 10) # 48 hours leading to now
    # Simulate a plausible intensification curve (e.g., exponential growth)
    initial_speed = 25 # Start as a tropical depression
    growth_rate = (predicted_wind_speed / initial_speed)**(1/len(time_hours))
    historical_speeds = initial_speed * (growth_rate ** np.arange(len(time_hours)))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_hours, 
        y=historical_speeds, 
        mode='lines+markers', 
        name='Hypothetical Path',
        line=dict(color='royalblue', width=3),
        marker=dict(size=8)
    ))
    
    fig.update_layout(
        title="Hypothetical Intensification Path",
        xaxis_title="Time (Hours Before Present)",
        yaxis_title="Wind Speed (knots)",
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.1)",
        font={'color': 'white'}
    )
    return fig

def highlight_predicted_category(df, predicted_category):
    """
    Returns a DataFrame of styles to highlight the row that matches the prediction.
    """
    simple_predicted_category = predicted_category.replace(" (Major)", "")
    styler_df = pd.DataFrame('', index=df.index, columns=df.columns)
    mask = df['Category'] == simple_predicted_category
    styler_df.loc[mask, :] = 'background-color: #FFF3CD; color: #664D03; font-weight: bold;'
    return styler_df

# --- Streamlit App Layout ---
st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")

# Add the background image
add_bg_from_url()

# Sidebar for controls
st.sidebar.title(f"{PAGE_ICON} Cyclone Analyzer")
st.sidebar.markdown("Upload a satellite image of a tropical cyclone to begin the analysis.")
model = load_prediction_model(MODEL_PATH)

if model:
    uploaded_file = st.sidebar.file_uploader(
        "Choose a cyclone image...", 
        type=["jpg", "jpeg", "png"]
    )
    analyze_button = st.sidebar.button('Analyze Cyclone', use_container_width=True)
else:
    st.sidebar.warning("Model could not be loaded.")

# Main content area
st.title("AI-Powered Cyclone Intensity Analysis")

if uploaded_file is None:
    st.info("Please upload an image using the panel on the left to get started.")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col_img, col_main = st.columns([1, 2])
    
    with col_img:
        st.image(image, caption='Uploaded Satellite Image', use_column_width=True)
    
    with col_main:
        if analyze_button:
            with st.spinner('AI is analyzing the image... Please wait.'):
                processed_image = preprocess_image(image)
                prediction = model.predict(processed_image, verbose=0)
                wind_speed = prediction[0][0]
                central_pressure = prediction[0][1]
            
            st.success("Analysis Complete!")
            
            # --- Results Dashboard ---
            st.subheader("Storm Vitals")
            
            # Determine Category
            if wind_speed >= 137: category_str = "Category 5"
            elif wind_speed >= 113: category_str = "Category 4"
            elif wind_speed >= 96: category_str = "Category 3 (Major)"
            elif wind_speed >= 83: category_str = "Category 2"
            elif wind_speed >= 64: category_str = "Category 1"
            elif wind_speed >= 34: category_str = "Tropical Storm"
            else: category_str = "Tropical Depression"

            c1, c2, c3 = st.columns(3)
            c1.metric("💨 Wind Speed", f"{wind_speed:.2f} knots")
            c2.metric(" tlak Central Pressure", f"{central_pressure:.2f} hPa") # Using a unicode icon for pressure
            c3.metric("📊 Category", category_str)

            st.plotly_chart(create_gauge_chart(wind_speed), use_container_width=True)

            with st.expander("View Hypothetical Intensification Graph & Outlook"):
                st.plotly_chart(create_intensification_chart(wind_speed), use_container_width=True)
                
                if "Category" in category_str:
                    st.error(f"**Description:** A dangerous hurricane. This implies significant risk to life and property.")
                    if category_str == "Category 5":
                        st.warning("**Intensification Potential:** Low. The storm is likely at or near its maximum intensity. The primary threat is its current catastrophic strength.")
                    else:
                        st.warning("**Intensification Potential:** Moderate. Conditions may allow for further strengthening. Close monitoring is essential.")
                elif "Storm" in category_str:
                    st.info("**Description:** A strong, organized system with dangerous winds capable of causing damage.")
                    st.warning("**Intensification Potential:** High. This system has a high probability of developing into a hurricane. Preparations should be considered.")
                else:
                    st.info("**Description:** A developing system with the potential to strengthen into a more significant storm.")
                    st.warning("**Intensification Potential:** Very High. Conditions are often favorable for rapid development into a Tropical Storm or Hurricane.")

            with st.expander("Saffir-Simpson Hurricane Wind Scale Reference"):
                scale_data = {
                    "Category": ["Category 5", "Category 4", "Category 3", "Category 2", "Category 1", "Tropical Storm", "Tropical Depression"],
                    "Wind Speed (knots)": ["137 or higher", "113 - 136", "96 - 112", "83 - 95", "64 - 82", "34 - 63", "33 or less"],
                    "Potential Damage": ["Catastrophic", "Catastrophic", "Devastating", "Extremely Dangerous", "Very Dangerous", "Dangerous", "Minimal"]
                }
                scale_df = pd.DataFrame(scale_data)
                st.dataframe(
                    scale_df.style.apply(highlight_predicted_category, predicted_category=category_str, axis=None),
                    use_container_width=True, 
                    hide_index=True
                )

