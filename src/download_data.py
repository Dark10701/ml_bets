import requests
import os

DATA_DIR = "data/raw"
BASE_URL = "https://www.football-data.co.uk/mmz4281/{}/E0.csv"
SEASONS = ["2021", "2122", "2223", "2324", "2425"]

def download_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    for season in SEASONS:
        url = BASE_URL.format(season)
        filename = os.path.join(DATA_DIR, f"E0_{season}.csv")
        print(f"Downloading {url} to {filename}...")

        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()

            # Check if content looks like HTML
            content = response.content
            if b"<!DOCTYPE html>" in content or b"<html" in content.lower():
                 print(f"Error: Downloaded content seems to be HTML, not CSV for {season}")
            else:
                with open(filename, "wb") as f:
                    f.write(content)
                print("Done.")
        except requests.exceptions.RequestException as e:
            print(f"Failed to download {url}: {e}")

if __name__ == "__main__":
    download_data()
