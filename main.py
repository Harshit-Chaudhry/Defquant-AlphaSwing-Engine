import os
import pandas as pd
from datetime import datetime

from src.scraping.scraper import MomentumScraper
from src.scoring.scorer import ScoringModel
from src.portfolio_sim.simulator import PortfolioSimulator
from src.notify.telegram_bot import TelegramNotifier


# ====== CONFIG ======
DATE_STR = datetime.now().strftime("%Y%m%d")
RAW_INPUT = f"data/interim/up_on_price_{DATE_STR}.csv"
SCORED_OUTPUT = "data/scored_stocks.csv"
PORTFOLIO_OUTPUT = f"data/portfolio_simulation_{DATE_STR}.csv"
CAPITAL_PER_DAY = 5000
TOP_N = 6
RUN_LOG = "last_run_date.txt"   # To ensure only one run per day


# ====== DAILY RUN CHECK ======
def already_ran_today():
    """Check if script already ran today."""
    if not os.path.exists(RUN_LOG):
        return False

    with open(RUN_LOG, "r") as f:
        last_run = f.read().strip()

    today = datetime.now().strftime("%Y-%m-%d")
    return last_run == today


def update_run_date():
    """Save today's date after successful run."""
    today = datetime.now().strftime("%Y-%m-%d")
    with open(RUN_LOG, "w") as f:
        f.write(today)


# ====== DIRECTORIES ======
def ensure_directories():
    """Create folders if missing."""
    for path in [RAW_INPUT, SCORED_OUTPUT, PORTFOLIO_OUTPUT]:
        dir_path = os.path.dirname(path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)


# ====== MODULE RUNNERS ======
def run_scraping():
    print("[INFO] Starting scraper...")
    scraper = MomentumScraper()
    scraper.run()
    print("[INFO] Scraping completed.")


def run_scoring(input_path, output_path):
    print("[INFO] Running scoring model...")
    df = pd.read_csv(input_path)
    model = ScoringModel(df)
    scored_df = model.score()
    scored_df.to_csv(output_path, index=False)
    print(f"[INFO] Scored data saved to: {output_path}")
    return scored_df


def run_simulation(scored_df):
    print("[INFO] Running portfolio simulation...")
    simulator = PortfolioSimulator(scored_df, capital_per_day=CAPITAL_PER_DAY, top_n=TOP_N)
    portfolio_df = simulator.simulate()
    portfolio_df.to_csv(PORTFOLIO_OUTPUT, index=False)
    print(f"[INFO] Simulation saved to: {PORTFOLIO_OUTPUT}")
    return portfolio_df


# ====== MAIN PROCESS ======
def main():
    try:
        ensure_directories()

        # Skip if already ran today
        if already_ran_today():
            print("[INFO] Script already ran today. Skipping.")
            return

        # Run all processing steps
        run_scraping()
        scored_df = run_scoring(RAW_INPUT, SCORED_OUTPUT)
        portfolio_df = run_simulation(scored_df)

        print("[INFO] Today's Simulated Portfolio:")
        print(portfolio_df[['date', 'symbol', 'qty', 'price', 'total_cost', 'score']])

        notifier = TelegramNotifier()
        notifier.send_portfolio_update(PORTFOLIO_OUTPUT)

        # Mark success
        update_run_date()

    except FileNotFoundError as e:
        print(f"[ERROR] File not found: {e}")
    except KeyError as e:
        print(f"[ERROR] Missing expected column: {e}")
    except Exception as e:
        print(f"[ERROR] Something went wrong: {e}")


if __name__ == "__main__":
    main()
