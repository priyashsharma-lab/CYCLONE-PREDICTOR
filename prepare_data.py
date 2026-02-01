import os
import glob
import pandas as pd
import numpy as np
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
# The directory where all your individual storm .pkl files are located.
SOURCE_DATA_DIR = 'storm_data'

# The path where the final, balanced DataFrame will be saved.
OUTPUT_FILE_PATH = os.path.join(SOURCE_DATA_DIR, 'balanced_storm_data.pkl')


def load_and_clean_data(path):
    """
    Loads all .pkl files from a directory, combines them, and performs initial cleaning.
    """
    print(f"Searching for .pkl files in '{path}'...")
    # Make sure to ignore the balanced data file if it already exists
    pkl_files = [f for f in glob.glob(os.path.join(path, '*.pkl')) if 'balanced' not in os.path.basename(f)]
    if not pkl_files:
        print(f"Error: No individual storm .pkl files found in '{path}'.")
        return None

    all_dfs = [pd.read_pickle(file) for file in pkl_files]
    df = pd.concat(all_dfs, ignore_index=True)
    print(f"Loaded and combined {len(pkl_files)} files. Total initial records: {len(df)}")

    # --- Clean Data ---
    # Handle potential masked array values from NetCDF files
    def extract_masked_value(x):
        if isinstance(x, np.ma.core.MaskedConstant):
            return np.nan
        return x
    df['wind_speed_knots'] = df['wind_speed_knots'].apply(extract_masked_value)

    # Drop rows with missing essential data
    df.dropna(subset=['image_data', 'wind_speed_knots'], inplace=True)
    
    # Ensure wind speed is numeric
    df['wind_speed_knots'] = pd.to_numeric(df['wind_speed_knots'], errors='coerce')
    df.dropna(subset=['wind_speed_knots'], inplace=True)
    
    print(f"Total records after cleaning: {len(df)}")
    return df


def categorize_storms(df):
    """
    Adds a 'category' column to the DataFrame based on the Saffir-Simpson scale.
    """
    bins = [0, 33, 63, 82, 95, 112, 136, 300]
    labels = [
        'Tropical Depression', 
        'Tropical Storm', 
        'Category 1', 
        'Category 2', 
        'Category 3', 
        'Category 4', 
        'Category 5'
    ]
    df['category'] = pd.cut(df['wind_speed_knots'], bins=bins, labels=labels, right=True)
    df.dropna(subset=['category'], inplace=True)
    return df


def plot_distribution(df, title):
    """
    Plots the distribution of storm categories.
    """
    plt.figure(figsize=(10, 6))
    sns.countplot(y=df['category'].astype(str), order=df['category'].value_counts().index.astype(str), palette='viridis')
    plt.title(title, fontsize=16)
    plt.xlabel('Number of Images', fontsize=12)
    plt.ylabel('Storm Category', fontsize=12)
    plt.tight_layout()
    # Save the plot to a file
    filename = title.lower().replace(' ', '_') + '.png'
    plt.savefig(filename)
    print(f"Saved distribution plot to '{filename}'")
    plt.close()


def balance_data(df):
    """
    Balances the dataset by oversampling minority classes.
    """
    print("\nBalancing data using oversampling...")
    # Ensure 'category' is treated as a categorical type for value_counts()
    df['category'] = df['category'].astype('category')
    max_size = df['category'].value_counts().max()
    print(f"Target sample size per category (matching the largest): {max_size}")

    balanced_dfs = []
    # Use the ordered list of categories for consistency
    categories = df['category'].cat.categories
    for category in categories:
        category_df = df[df['category'] == category]
        
        # If the category is the majority class, just add it. Otherwise, resample.
        if len(category_df) == max_size:
            resampled_df = category_df
        else:
            resampled_df = resample(
                category_df, 
                replace=True,     # Sample with replacement to duplicate rows
                n_samples=max_size, # Match the majority class size
                random_state=42   # For reproducible results
            )
        balanced_dfs.append(resampled_df)
    
    balanced_df = pd.concat(balanced_dfs)
    return balanced_df


if __name__ == '__main__':
    # 1. Load and clean all data
    master_df = load_and_clean_data(SOURCE_DATA_DIR)

    if master_df is not None:
        # 2. Categorize storms
        master_df = categorize_storms(master_df)

        # 3. Analyze and plot the initial imbalance
        print("\n--- Data Distribution Before Balancing ---")
        print(master_df['category'].value_counts())
        plot_distribution(master_df, 'Data Distribution Before Balancing')

        # 4. Balance the dataset
        balanced_df = balance_data(master_df)

        # 5. Analyze and plot the final balanced distribution
        print("\n--- Data Distribution After Balancing ---")
        print(balanced_df['category'].value_counts())
        plot_distribution(balanced_df, 'Data Distribution After Balancing')

        # 6. Save the final balanced DataFrame
        try:
            balanced_df.to_pickle(OUTPUT_FILE_PATH)
            print(f"\nSuccessfully saved balanced dataset to '{OUTPUT_FILE_PATH}'")
            print(f"Total records in balanced dataset: {len(balanced_df)}")
        except Exception as e:
            print(f"Error saving balanced dataset: {e}")

