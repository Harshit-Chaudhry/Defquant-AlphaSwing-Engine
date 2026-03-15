import os
import json
import requests
import pandas as pd
from datetime import datetime


class MomentumScraper:
    def __init__(self, raw_folder="data/raw", interim_folder="data/interim"):
        self.raw_folder = raw_folder
        self.interim_folder = interim_folder
        self.ensure_folder(self.raw_folder)
        self.ensure_folder(self.interim_folder)

    def ensure_folder(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def download_json(self, url, headers, filename_prefix):
        timestamp = datetime.now().strftime("%Y%m%d")
        filename = f"{filename_prefix}_{timestamp}.json"
        full_path = os.path.join(self.raw_folder, filename)

        try:
            response = requests.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            with open(full_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            print(f"[INFO] JSON saved: {full_path}")
            return full_path

        except requests.RequestException as e:
            print(f"[ERROR] Failed to fetch data from {url}: {e}")
            return None

    def extract_json_list_to_csv(self, json_path, list_key, output_filename):
        if not os.path.exists(json_path):
            print(f"[ERROR] JSON file not found: {json_path}")
            return

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if list_key in data and isinstance(data[list_key], list):
                df = pd.DataFrame(data[list_key])
                if df.empty:
                    print(f"[WARNING] No data under key: {list_key}")
                    return

                output_path = os.path.join(self.interim_folder, output_filename)
                df.to_csv(output_path, index=False, encoding="utf-8")
                print(f"[INFO] CSV saved: {output_path}")
            else:
                print(f"[ERROR] Key '{list_key}' not found or not a list in JSON.")

        except json.JSONDecodeError as e:
            print(f"[ERROR] JSON decode error: {e}")

    


    def run(self):
        timestamp = datetime.now().strftime("%Y%m%d")

        # MarketSmith Data
        ms_url = "https://marketsmithindia.com/gateway/simple-api/ms-india/instr/getMarketMovers.json"
        ms_headers = {
            "ms-auth": "0000 MarketSmithINDUID-0000000000000 MarketSmithINDUID-0000000000000",
            "User-Agent": "Mozilla/5.0"
        }
        ms_json = self.download_json(ms_url, ms_headers, "marketsmith_data")
        if ms_json:
            self.extract_json_list_to_csv(ms_json, "upOnPriceList", f"up_on_price_{timestamp}.csv")
            self.extract_json_list_to_csv(ms_json, "downOnPriceList", f"down_on_price_{timestamp}.csv")

        


if __name__ == "__main__":
    scraper = MomentumScraper()
    scraper.run()
