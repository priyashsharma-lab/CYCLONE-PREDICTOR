# 🌀 Cyclone Predictor

**Cyclone Predictor** is a comprehensive deep learning solution to estimate the intensity of tropical cyclones (hurricanes/typhoons) directly from satellite images. This project walks you through every step: data download, preprocessing, model training, and a powerful, easy-to-use web app for real-time cyclone analysis.

---

## 🚀 What Is Cyclone Predictor?

Cyclone Predictor uses modern AI to estimate:

- **Maximum Sustained Wind Speed** (in knots)
- **Minimum Central Pressure** (in hPa)

from satellite images of cyclones. The system is built for researchers, meteorology enthusiasts, and educators who want to experiment with AI-based storm analysis, visualize cyclone intensity, or build on a real-world machine learning pipeline.

---

## 🛠️ Key Features

- **1-Click Data Download:** Fetches historical cyclone satellite data from NOAA.
- **Robust Preprocessing:** Cleans, normalizes, and balances image datasets for training.
- **Advanced Deep Learning:** Multi-output Convolutional Neural Network (CNN) for simultaneous wind speed & pressure prediction.
- **Interactive Web App:** Upload a cyclone image and get instant AI analysis, beautiful visualizations, and Saffir-Simpson hurricane category—all in your browser!
- **Visualization Dashboard:** Gauge chart for wind speed, hypothetical intensification timeline, and a category highlight reference table.
- **User-Friendly:** Step-by-step instructions, clear error messages, and robust data handling to guide beginners and experts alike.

---

## 📂 Project Structure

```
├── app2.py                   # Streamlit web app for real-time analysis
├── train_model.py            # Model training script (deep learning)
├── download_data.py          # NOAA HURSAT data downloader
├── [prepare_data.py]         # (You write this: Data processing/balancing script)
├── storm_data/               # Processed/balanced data files (for model training)
├── hursat_storm_archives/    # Downloaded raw satellite archives
├── hurricane_intensity_model.h5 # Saved trained model
├── requirements.txt          # List of required Python packages
├── README.md                 # Project guide (this file)
```

---

## 🖥️ Quickstart: End-to-End Workflow

### 1. **Clone the Repository**

```bash
git clone https://github.com/KINGSTABLE/CYCLONE_PREDICTOR.git
cd CYCLONE_PREDICTOR
```

### 2. **Install Requirements**

```bash
pip install -r requirements.txt
```

<details>
<summary>Click to see example <code>requirements.txt</code></summary>

```
tensorflow
numpy
pandas
opencv-python
scikit-learn
streamlit
plotly
Pillow
beautifulsoup4
requests
```
</details>

### 3. **Download Raw Satellite Data**

Edit the `BASE_URL` in `download_data.py` to select a year (e.g., 2015, 2017):

```python
BASE_URL = 'https://www.ncei.noaa.gov/data/hurricane-satellite-hursat-b1/archive/v06/2015/'
```

Then run:

```bash
python download_data.py
```

All `.tar.gz` satellite data for that year will be saved in `hursat_storm_archives/`.

### 4. **Prepare a Balanced Dataset**

> ⚠️ **IMPORTANT:**  
> You must implement or obtain a script named `prepare_data.py` to:
> - Extract images/metadata from `.tar.gz` files
> - Clean, format, and balance the dataset
> - Save it as `storm_data/balanced_storm_data.pkl` (Pandas DataFrame)
>
> *This step is not included because it depends on your data needs and computing environment.*

### 5. **Train the Model**

Once you have `storm_data/balanced_storm_data.pkl`, start training:

```bash
python train_model.py
```

- Images are preprocessed (grayscale, resized, normalized)
- CNN is trained to predict wind speed & pressure
- Model is saved as `hurricane_intensity_model.h5`
- Prints out validation MAEs for both targets

### 6. **Launch the Web App**

```bash
streamlit run app2.py
```

- Upload a cyclone satellite image (JPG/PNG)
- Click **Analyze Cyclone**
- Instantly see:
  - Predicted wind speed & central pressure
  - Storm category (Saffir-Simpson)
  - Visual dashboards and reference tables

---

## 📸 How Does the AI Work?

1. **Image Upload:** You upload a cyclone's satellite image.
2. **Preprocessing:** Image is grayscaled, resized to 96×96, and normalized—just like training.
3. **Model Prediction:** The trained CNN predicts wind speed and central pressure.
4. **Visualization:** The web app shows AI's predictions, estimated hurricane category, and supporting charts.

---

## 🧠 Model Architecture (Deep Dive)

- **Input:** Grayscale 96×96 pixel satellite images.
- **CNN Blocks:** Four convolutional layers (Conv2D + BatchNorm + MaxPooling) extract features.
- **Dense Layer:** 512 neurons, ReLU activation, Dropout for regularization.
- **Output:** 2 neurons—one each for wind speed and central pressure (regression).
- **Loss:** Mean Squared Error (MSE).

<details>
<summary>Click for model summary code</summary>

```python
model = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(96,96,1)),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Conv2D(256, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(2)  # [wind_speed, central_pressure]
])
```
</details>

---

## 💡 Example Use Case

**Train the Model:**

```bash
python train_model.py
```

**Use the Web App:**

```bash
streamlit run app2.py
```
- Upload an actual or sample satellite image (infrared preferred)
- Click **Analyze Cyclone**
- Instantly receive:
  - **Wind Speed** (knots)
  - **Central Pressure** (hPa)
  - **Predicted Category** (e.g., Category 3 Hurricane)
  - Visual gauge, intensification chart, and damage potential

---

## 📖 Saffir-Simpson Hurricane Wind Scale Reference

The web app highlights the predicted category in a reference table:

| Category         | Wind Speed (knots) | Potential Damage      |
|------------------|-------------------|----------------------|
| Category 5       | 137+              | Catastrophic         |
| Category 4       | 113–136           | Catastrophic         |
| Category 3       | 96–112            | Devastating          |
| Category 2       | 83–95             | Extremely Dangerous  |
| Category 1       | 64–82             | Very Dangerous       |
| Tropical Storm   | 34–63             | Dangerous            |
| Tropical Depression | ≤33            | Minimal              |

---

## 🔍 Troubleshooting

- **Model not found?**  
  Make sure `hurricane_intensity_model.h5` exists in the same directory as `app2.py`. You must train the model first!
- **No `balanced_storm_data.pkl`?**  
  You need to generate this using your own `prepare_data.py` script after downloading raw data.
- **Web app errors?**  
  Check your Python dependencies and image format (must be JPG/PNG).

---

## 📝 References

- [NOAA NCEI HURSAT Data Archive](https://www.ncei.noaa.gov/data/hurricane-satellite-hursat-b1/archive/)
- [Saffir-Simpson Hurricane Wind Scale](https://www.nhc.noaa.gov/aboutsshws.php)
- [TensorFlow Keras Documentation](https://keras.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

> **Disclaimer:**  
> This project is for educational and research use only. Its predictions are **not** a substitute for official weather forecasts or emergency guidance.

---

