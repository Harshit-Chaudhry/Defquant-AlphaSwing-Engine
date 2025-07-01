# main.py (outside src)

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
PORTFOLIO_OUTPUT = "data/portfolio_simulation.csv"
CAPITAL_PER_DAY = 5000
TOP_N = 5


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

    if os.path.exists(PORTFOLIO_OUTPUT):
        portfolio_df.to_csv(PORTFOLIO_OUTPUT, mode='a', index=False, header=False)
    else:
        portfolio_df.to_csv(PORTFOLIO_OUTPUT, index=False)

    print(f"[INFO] Simulation saved to: {PORTFOLIO_OUTPUT}")
    return portfolio_df





def main():
    try:
        run_scraping()
        scored_df = run_scoring(RAW_INPUT, SCORED_OUTPUT)
        portfolio_df = run_simulation(scored_df)

        print("[INFO] Today's Simulated Portfolio:")
        print(portfolio_df[['date', 'symbol', 'qty', 'price', 'total_cost', 'score']])

        notifier = TelegramNotifier()
        notifier.send_portfolio_update("data/portfolio_simulation.csv")
    except FileNotFoundError as e:
        print(f"[ERROR] File not found: {e}")
    except KeyError as e:
        print(f"[ERROR] Missing expected column: {e}")
    except Exception as e:
        print(f"[ERROR] Something went wrong: {e}")


if __name__ == "__main__":
    main()
