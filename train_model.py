import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import cv2 # OpenCV for image resizing

# --- Configuration ---
# Directory where your balanced data file is located.
DATA_DIR = 'storm_data' 
# The name of your single, balanced data file.
BALANCED_DATA_FILE = os.path.join(DATA_DIR, 'balanced_storm_data.pkl')

# Reduced image size for significantly faster training
IMG_SIZE = (96, 96) 
# The name of the file for the saved, trained model.
MODEL_SAVE_PATH = 'hurricane_intensity_model.h5'
# Set a higher max number of epochs, but EarlyStopping will find the optimal number.
EPOCHS = 50


def load_balanced_data(path):
    """
    Loads the pre-processed and balanced storm data file.
    """
    print(f"Loading balanced dataset from '{path}'...")
    if not os.path.exists(path):
        print(f"Error: The file '{path}' was not found.")
        print("Please run the 'prepare_data.py' script first to create it.")
        return None
    
    df = pd.read_pickle(path)
    print(f"Successfully loaded balanced dataset with {len(df)} records.")
    return df


def preprocess_images(df):
    """
    Prepares the image data for model training. This includes resizing and normalizing images.
    """
    print("Preprocessing images...")
    if df.empty:
        print("Error: The DataFrame is empty. Cannot preprocess.")
        return None

    # Preprocess the images: pre-allocate array for efficiency
    images = np.zeros((len(df), IMG_SIZE[0], IMG_SIZE[1]), dtype=np.float32)
    
    for i, img in enumerate(df['image_data']):
        # Resize the image to a uniform size
        resized_img = cv2.resize(img.astype(np.float32), IMG_SIZE)
        
        # Normalize each image individually for numerical stability
        min_pixel, max_pixel = np.min(resized_img), np.max(resized_img)
        if max_pixel > min_pixel:
            resized_img = (resized_img - min_pixel) / (max_pixel - min_pixel)
        
        images[i] = resized_img
    
    # Add a channel dimension for the CNN (height, width, channels)
    images = np.expand_dims(images, axis=-1)

    print(f"Image preprocessing complete. Final image data shape: {images.shape}")
    return images


def build_multi_output_cnn(input_shape):
    """
    --- KEY UPGRADE: Builds a deeper and more powerful CNN architecture ---
    This gives the model more capacity to learn complex patterns.
    """
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # --- NEW: Block 4 ---
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        
        # --- NEW: Larger Dense Layer ---
        Dense(512, activation='relu'),
        Dropout(0.5),
        
        # Output layer with 2 neurons for Wind Speed and Central Pressure
        Dense(2) 
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
    return model


if __name__ == '__main__':
    # 1. Load the single, balanced dataset
    storm_data = load_balanced_data(BALANCED_DATA_FILE)
    
    if storm_data is not None and not storm_data.empty:
        # --- Add a final, robust cleaning step for all target variables ---
        target_cols = ['wind_speed_knots', 'central_pressure_hpa']
        
        def extract_masked_value(x):
            if isinstance(x, np.ma.core.MaskedConstant):
                return np.nan
            return x
            
        for col in target_cols:
            storm_data[col] = storm_data[col].apply(extract_masked_value)
            storm_data[col] = pd.to_numeric(storm_data[col], errors='coerce')
        
        initial_rows = len(storm_data)
        storm_data.dropna(subset=target_cols, inplace=True)
        final_rows = len(storm_data)
        if final_rows < initial_rows:
            print(f"Warning: Dropped {initial_rows - final_rows} rows due to invalid target values.")

        # 2. Preprocess the input features (the images)
        X = preprocess_images(storm_data)
        
        # 3. Prepare the multi-output target labels (y)
        y = storm_data[target_cols].values.astype(np.float32)
        
        if X is not None:
            # Get the category labels for stratified splitting
            stratify_labels = storm_data['category']
            
            # 4. Split data into training and validation sets using stratification
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, 
                test_size=0.2, 
                random_state=42,
                stratify=stratify_labels
            )
            
            # 5. Build the CNN model
            input_shape = (IMG_SIZE[0], IMG_SIZE[1], 1)
            model = build_multi_output_cnn(input_shape)
            
            print("\n--- Model Summary ---")
            model.summary()
            
            # --- KEY UPGRADE: Add smart training callbacks ---
            # Stop training if the validation loss doesn't improve for 10 epochs
            early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            # Reduce the learning rate if the validation loss plateaus
            reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)
            
            # 6. Train the model
            print("\n--- Starting Model Training ---")
            history = model.fit(
                X_train, y_train,
                epochs=EPOCHS,
                batch_size=64, 
                validation_data=(X_val, y_val),
                callbacks=[early_stopping, reduce_lr] # Use the smart callbacks
            )
            
            # 7. Evaluate the model with detailed metrics
            print("\n--- Evaluating Model ---")
            predictions = model.predict(X_val)
            
            mae_wind = mean_absolute_error(y_val[:, 0], predictions[:, 0])
            mae_pressure = mean_absolute_error(y_val[:, 1], predictions[:, 1])
            
            print(f"Validation MAE for Wind Speed: {mae_wind:.2f} knots")
            print(f"Validation MAE for Central Pressure: {mae_pressure:.2f} hPa")

            # 8. Save the trained model
            print(f"\n--- Saving Model to {MODEL_SAVE_PATH} ---")
            model.save(MODEL_SAVE_PATH)
            print("Model saved successfully.")

