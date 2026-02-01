import os
import glob
import tarfile
import netCDF4 as nc
import numpy as np
import pandas as pd

# --- Configuration ---
# Directory where your downloaded .tar.gz files are located.
# This should match the DOWNLOAD_DIR from your download_data.py script.
SOURCE_ARCHIVE_DIR = 'hursat_storm_archives'

# Directory where the processed .pkl files will be saved.
# This should match the DATA_DIR from your train_model.py script.
OUTPUT_PKL_DIR = 'storm_data'


def process_single_archive(tar_path):
    """
    Extracts data from all NetCDF files within a single HURSAT .tar.gz archive
    and returns it as a Pandas DataFrame.

    Args:
        tar_path (str): The file path to the .tar.gz archive.
    
    Returns:
        pd.DataFrame or None: A DataFrame containing the storm data, or None if no data is found.
    """
    all_storm_data = []
    try:
        with tarfile.open(tar_path, 'r:gz') as tar:
            for member in tar.getmembers():
                if member.name.endswith('.nc'):
                    nc_file_obj = tar.extractfile(member)
                    if not nc_file_obj:
                        continue
                    
                    with nc.Dataset('in-memory-file', mode='r', memory=nc_file_obj.read()) as dataset:
                        date_parts = [int(x) for x in dataset.base_date]
                        image_date = f"{date_parts[0]}-{date_parts[1]:02d}-{date_parts[2]:02d}"
                        
                        record = {
                            'storm_name': dataset.TC_name,
                            'image_date': image_date,
                            'filename': member.name,
                            'wind_speed_knots': dataset.variables['WindSpd'][0],
                            'central_pressure_hpa': dataset.variables['CentPrs'][0],
                            'image_data': np.squeeze(dataset.variables['IRWIN'][:])
                        }
                        all_storm_data.append(record)

            if not all_storm_data:
                return None
            
            return pd.DataFrame(all_storm_data)

    except Exception as e:
        print(f"An error occurred while processing {os.path.basename(tar_path)}: {e}")
        return None


def batch_process_archives(source_dir, output_dir):
    """
    Finds all .tar.gz archives in the source directory, processes them,
    and saves the output as .pkl files in the output directory.
    """
    print(f"Starting batch processing of archives in '{source_dir}'")

    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: '{output_dir}'")

    # Find all .tar.gz files in the source directory
    archive_files = glob.glob(os.path.join(source_dir, '*.tar.gz'))

    if not archive_files:
        print(f"Error: No .tar.gz files found in '{source_dir}'.")
        print("Please run the 'download_data.py' script first.")
        return

    print(f"Found {len(archive_files)} storm archives to process.")

    # Loop through each archive and process it
    for archive_path in archive_files:
        archive_basename = os.path.basename(archive_path)
        print(f"\n--- Processing: {archive_basename} ---")

        # Define the output path for the new .pkl file
        output_filename = archive_basename.replace('.tar.gz', '.pkl')
        output_path = os.path.join(output_dir, output_filename)

        # Check if the file has already been processed to save time
        if os.path.exists(output_path):
            print(f"Output file '{output_filename}' already exists. Skipping.")
            continue

        # Process the archive to get the DataFrame
        storm_df = process_single_archive(archive_path)

        # Save the DataFrame to a .pkl file if data was extracted
        if storm_df is not None and not storm_df.empty:
            try:
                storm_df.to_pickle(output_path)
                print(f"Successfully saved data for {storm_df.iloc[0]['storm_name']} to '{output_filename}'")
            except Exception as e:
                print(f"Error saving {output_path}: {e}")
        else:
            print(f"No data was extracted from {archive_basename}. No .pkl file created.")


if __name__ == '__main__':
    # Before running, make sure you have the required libraries:
    # pip install netcdf4 numpy pandas
    
    batch_process_archives(SOURCE_ARCHIVE_DIR, OUTPUT_PKL_DIR)
    print("\n\nBatch processing complete!")
    print(f"All processed .pkl files are located in the '{OUTPUT_PKL_DIR}' directory.")

