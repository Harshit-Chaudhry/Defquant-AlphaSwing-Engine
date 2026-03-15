from datetime import datetime
import os
import requests
import pandas as pd
from dotenv import load_dotenv

# Load env variables from .env file
load_dotenv()

class TelegramNotifier:
    def __init__(self):
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = int(os.getenv("TELEGRAM_CHAT_ID"))
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"

    def send_portfolio_update(self, csv_path: str):
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[ERROR] Failed to load portfolio CSV: {e}")
            return

        # ✅ Filter for today's date
        today_str = datetime.now().strftime("%Y-%m-%d")
        today_df = df[df["date"] == today_str]

        if today_df.empty:
            print(f"[INFO] No portfolio picks for today ({today_str}).")
            return

        message = "*📊 AlphaSwing Portfolio Picks for Tommorrow:*\n\n"

        for _, row in today_df.iterrows():
            message += (
                f" {row['date']} |  {row['symbol']} ({row['coName']})\n"
                f"Qty: {row['qty']} @ {row['price']:.2f} → Invested: {row['total_invested']:.2f}\n\n"
            )

        payload = {
            "chat_id": self.chat_id,
            "text": message,
            "parse_mode": "Markdown"
        }

        response = requests.post(self.base_url, data=payload)

        if response.status_code == 200:
            print("✅ Telegram update sent successfully!")
        else:
            print(f"❌ Failed to send Telegram update: {response.text}")
