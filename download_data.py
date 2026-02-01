import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# --- Configuration ---
# The base URL for the HURSAT data archive for a specific year.
# You can change the year (e.g., '2015', '2017') to download data from different years.
BASE_URL = 'https://www.ncei.noaa.gov/data/hurricane-satellite-hursat-b1/archive/v06/2015/'

# The local directory where you want to save the downloaded storm files.
# The script will create this directory if it doesn't exist.
DOWNLOAD_DIR = 'hursat_storm_archives'


def get_download_links(url):
    """
    Scrapes the provided URL to find all links ending with .tar.gz.
    """
    print(f"Fetching links from: {url}")
    try:
        response = requests.get(url)
        response.raise_for_status() # Raise an exception for bad status codes (4xx or 5xx)
    except requests.exceptions.RequestException as e:
        print(f"Error fetching URL: {e}")
        return []

    soup = BeautifulSoup(response.text, 'html.parser')
    links = []
    # Find all anchor tags (<a>) in the HTML
    for a_tag in soup.find_all('a'):
        href = a_tag.get('href')
        # We are only interested in links to our storm data files
        if href and href.endswith('.tar.gz'):
            # Make sure the link is absolute
            full_url = urljoin(url, href)
            links.append(full_url)
    
    print(f"Found {len(links)} storm data files to download.")
    return links


def download_file(url, directory):
    """
    Downloads a single file from a URL to a specified directory.
    """
    # Create the directory if it doesn't exist
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

    # Get the filename from the URL
    filename = url.split('/')[-1]
    filepath = os.path.join(directory, filename)

    # Check if the file already exists to avoid re-downloading
    if os.path.exists(filepath):
        print(f"File '{filename}' already exists. Skipping.")
        return

    print(f"Downloading '{filename}'...")
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(filepath, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print(f"Successfully downloaded '{filename}'")
    except requests.exceptions.RequestException as e:
        print(f"Error downloading {filename}: {e}")


if __name__ == '__main__':
    # Get all the links for the .tar.gz files from the archive page
    storm_file_links = get_download_links(BASE_URL)

    if storm_file_links:
        # Loop through the links and download each file
        for link in storm_file_links:
            download_file(link, DOWNLOAD_DIR)
        print("\nAll downloads complete.")
    else:
        print("\nNo files to download.")


    
