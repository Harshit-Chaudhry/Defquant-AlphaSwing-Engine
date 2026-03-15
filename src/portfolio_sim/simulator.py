# src/portfolio_sim/simulator.py

from datetime import datetime
import pandas as pd

class PortfolioSimulator:
    def __init__(self, df, capital_per_day=50000, top_n=5):
        self.df = df.sort_values(by="final_score", ascending=False).head(top_n).copy()
        self.capital = capital_per_day
        self.top_n = top_n
        self.portfolio = pd.DataFrame()

    def simulate(self):
        allocation = self.capital / self.top_n
        today_str = datetime.now().strftime("%Y-%m-%d")
        records = []

        for _, row in self.df.iterrows():
            price = row['price']
            if price == 0:
                continue

            qty = int(allocation // price)
            cost = qty * price
            if qty == 0:
                continue

            records.append({
                'date': today_str,
                'symbol': row['symbol'],
                'coName': row['coName'],
                'price': price,
                'qty': qty,
                'total_cost': cost,
                'score': row['final_score']
            })

        self.portfolio = pd.DataFrame(records)
        self.portfolio['total_invested'] = self.portfolio['total_cost'].sum()
        self.portfolio['cash_remaining'] = self.capital - self.portfolio['total_invested'].iloc[0]

        return self.portfolio





def main():

    scored_df =pd.read_csv("data/scored_stocks.csv")
    # Simulate portfolio
    simulator = PortfolioSimulator(scored_df, capital_per_day=5000, top_n=5)
    portfolio_df = simulator.simulate()

    print("[INFO] Portfolio simulation complete:")
    print(portfolio_df[['date', 'symbol', 'qty', 'price', 'total_cost', 'score']])


    # Optionally save
    portfolio_df.to_csv("data/portfolio_day1.csv", index=False)

if __name__ == "__main__":
    main()
