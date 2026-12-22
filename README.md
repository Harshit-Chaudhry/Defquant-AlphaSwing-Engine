# Defquant AlphaSwing Engine

Defquant AlphaSwing Engine is a Python-based NSE momentum screening and portfolio simulation pipeline. It retrieves MarketSmith-style market mover data, ranks stocks with a percentile scoring model, allocates a fixed daily capital across the strongest picks, optionally sends the picks to Telegram, and evaluates the resulting simulated trades with historical market data.

> [!NOTE]
> This project is for research and educational use. It does not place real trades or provide investment advice.

## Features

- Daily scraping of `upOnPriceList` market-movers data
- Percentile-based ranking across EPS strength, price strength, buyer demand, and industry-group rank
- Equal-budget daily portfolio simulation
- One-run-per-day guard for the main pipeline
- Optional Telegram portfolio notifications
- Two backtesting modes:
  - Fixed-horizon analysis for 1D, 5D, 10D, 1M, 3M, 6M, and till-today returns
  - Rule-based exit analysis with stop-loss, trailing stop, and maximum holding-period exits
- NSE `.NS` market-data support with automatic BSE `.BO` fallback
- CSV, PNG, heatmap, P&L, hit-rate, and individual stock-chart outputs

## Screenshots

### Daily pipeline
![Terminal output of the daily pipeline](docs/screenshots/terminal_output.png)

### Telegram notification
<img src="docs/screenshots/telegram_alert.png" alt="Telegram portfolio alert" width="350">

### Backtest results
| Cumulative P&L | Return heatmap |
|---|---|
| ![Cumulative P&L](docs/screenshots/cumulative_pnl.png) | ![Return heatmap](docs/screenshots/heatmap_returns.png) |

| Hit rate by date | Best and worst performers |
|---|---|
| ![Hit rate by date](docs/screenshots/hitrate_by_date.png) | ![Best and worst performers](docs/screenshots/best_worst_performers.png) |

## How the pipeline works

```text
MarketSmith market-movers API
            |
            v
data/raw/marketsmith_data_YYYYMMDD.json
            |
            v
data/interim/up_on_price_YYYYMMDD.csv
            |
            v
ScoringModel
            |
            v
data/scored_stocks.csv
            |
            v
PortfolioSimulator
            |
            v
data/portfolio_simulation_YYYYMMDD.csv
            |
            v
Telegram notifier (optional)
```

### 1. Scraping

`src/scraping/scraper.py` fetches the MarketSmith `getMarketMovers.json` endpoint and saves:

- Raw JSON under `data/raw/`
- Up-price records under `data/interim/up_on_price_YYYYMMDD.csv`
- Down-price records under `data/interim/down_on_price_YYYYMMDD.csv`

The live request requires a valid authenticated MarketSmith header. Update the placeholder header and relevant source fields in `scraper.py` if your account/provider supplies a different authorization format.

### 2. Scoring

`src/scoring/scorer.py` converts the buyer-demand rating to a numeric score, then calculates percentile ranks for four factors:

| Factor | Source column | Higher percentile means |
|---|---|---|
| EPS strength | `epsStrength` | Better |
| Price strength | `priceStrength` | Better |
| Buyer demand | `buyerDemand` | Better |
| Industry-group rank | `groupRank` | Better after inversion |

The group rank is inverted because a lower source rank is generally better. The final score is the mean of the four percentile values:

```text
final_score = mean(
    eps_percentile,
    price_percentile,
    buyer_percentile,
    group_percentile
)
```

Stocks are sorted in descending `final_score` order.

### 3. Portfolio simulation

`src/portfolio_sim/simulator.py` takes the top-ranked stocks and divides a fixed daily capital equally among them.

The default main-pipeline settings are:

- Capital per day: ₹5,000
- Number of stocks: 6

For each stock, the quantity is:

```text
quantity = floor((capital_per_day / top_n) / price)
```

Zero-priced or unaffordable picks are excluded. The generated CSV includes the symbol, company name, simulated quantity, price, cost, and score.

## Requirements

- Python 3.10 or later recommended
- Internet access for MarketSmith and Yahoo Finance data
- A MarketSmith-accessible endpoint/header for the scraper
- Telegram bot credentials only if notifications are enabled

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration

### Daily pipeline settings

Edit `main.py` if you need to change:

```python
CAPITAL_PER_DAY = 5000
TOP_N = 6
```

The pipeline uses these relative paths:

```text
data/interim/up_on_price_YYYYMMDD.csv
data/scored_stocks.csv
data/portfolio_simulation_YYYYMMDD.csv
last_run_date.txt
```

Create a `.env` file in the project root to enable Telegram:

```dotenv
TELEGRAM_BOT_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_numeric_chat_id
```

`TelegramNotifier` loads `.env` automatically through `python-dotenv`. The configured chat ID must be numeric.

## Running the daily pipeline

From the repository root:

```powershell
python main.py
```

The pipeline in `main.py`:

1. Creates missing `data` directories.
2. Checks `last_run_date.txt` and skips when it has already run for the current date.
3. Runs the scraper.
4. Scores `data/interim/up_on_price_YYYYMMDD.csv`.
5. Writes the scored and simulated CSV files.
6. Prints the selected portfolio.
7. Sends a Telegram update if credentials are configured.
8. Records the run date after successful completion.

To rerun the same day, remove or change `last_run_date.txt`, or run `main1.py`, which does not contain the same-run guard.

```powershell
python main1.py
```

You can also run individual modules for testing:

```powershell
python src/scraping/scraper.py
python src/portfolio_sim/simulator.py
```

## Expected input columns

The scraper output must contain the columns required by `ScoringModel`:

```text
buyerDemand
epsStrength
priceStrength
groupRank
symbol
coName
price
```

If a column is missing, the pipeline prints a missing-column error and does not complete the current run.

## Backtesting

The backtest scripts read all files matching:

```text
portfolio_simulation_*.csv
```

### Basic horizon backtest

Run:

```powershell
python backtest_analyzer.py --folder data --output backtest_output
```

It evaluates 1D, 5D, 10D, 1M, 3M, 6M, and till-today returns. It saves:

- `backtest_results.csv`
- `cumulative_pnl.png`
- `heatmap_returns.png`
- `hitrate_by_date.png`
- `horizon_distribution.png`
- `best_worst_performers.png`
- `stock_charts/<SYMBOL>_price_chart.png`

### Rule-based backtest

Run with defaults:

```powershell
python backtest_analyzer_v2.py --folder data --output backtest_output_v2
```

Run with custom exits:

```powershell
python backtest_analyzer_v2.py --folder data --output backtest_output_v2 --stop_loss 7 --trail_stop 15 --max_hold 25
```

Defaults:

| Option | Default | Meaning |
|---|---:|---|
| `--stop_loss` | 7% | Exit when price falls 7% below the simulated buy price |
| `--trail_stop` | 15% | Exit when price falls 15% below the highest price reached after entry |
| `--max_hold` | 25 trading days | Exit after the configured maximum holding period |

The `--skip_stocks` option skips individual stock charts:

```powershell
python backtest_analyzer_v2.py --folder data --skip_stocks
```

The v2 analyzer compares:

- A hold baseline with no exit rules
- A strategy using stop-loss, trailing-stop, and maximum-hold rules

It saves `backtest_results_v2.csv` plus P&L, strategy-comparison, exit-reason, distribution, hit-rate, performer, monthly-performance, and drawdown charts.

## Project structure

```text
.
├── main.py                    # Daily guarded pipeline
├── main1.py                   # Daily pipeline without the run-date guard
├── backtest_analyzer.py       # Horizon-based backtest
├── backtest_analyzer_v2.py    # Backtest with configurable exits
├── requirements.txt
├── data/                      # Daily portfolio and scored/interim CSV files
├── docs/
│   └── screenshots/           # Images used in this README
├── src/
│   ├── scraping/
│   │   └── scraper.py
│   ├── scoring/
│   │   └── scorer.py
│   ├── portfolio_sim/
│   │   └── simulator.py
│   └── notify/
│       └── telegram_bot.py
├── backtest_output/           # Basic backtest artifacts
└── backtest_output_v2/        # Rule-based backtest artifacts
```

## Generated data

| File | Purpose |
|---|---|
| `data/raw/marketsmith_data_YYYYMMDD.json` | Raw scraped API response |
| `data/interim/up_on_price_YYYYMMDD.csv` | Extracted market-movers input |
| `data/scored_stocks.csv` | All stocks with percentile and final scores |
| `data/portfolio_simulation_YYYYMMDD.csv` | Simulated daily portfolio picks |
| `backtest_output/backtest_results.csv` | Horizon return results |
| `backtest_output_v2/backtest_results_v2.csv` | Exit-rule trade results |

## Troubleshooting

**The scraper returns no CSV**

- Confirm that the MarketSmith URL is reachable.
- Replace or refresh the authenticated `ms-auth` header.
- Verify that the response contains `upOnPriceList`.

**The scoring step reports a missing column**

- Compare the latest CSV under `data/interim/` with the required input columns in this README.
- Confirm that the API response field names match the code.

**Telegram does not send**

- Confirm `.env` is in the repository root.
- Verify `TELEGRAM_BOT_TOKEN` and a numeric `TELEGRAM_CHAT_ID`.
- Ensure the bot can send messages to the configured chat.

**Yahoo Finance has missing or failed tickers**

- NSE symbols are checked as `<SYMBOL>.NS`.
- The backtest code retries `<SYMBOL>.BO` when NSE data is unavailable.
- Delisted, renamed, or unsupported tickers may still produce no price history.

**A portfolio date has no stocks**

- The pipeline requires both a non-zero price and at least one affordable quantity.
- Stocks with insufficient allocation or `price = 0` are skipped.

## Important limitations

- Simulated trades do not include brokerage, taxes, slippage, spreads, or market-impact costs.
- Historical buy prices come from the portfolio CSV, not a fill-execution engine.
- The one-day guard in `main.py` is based on a local `last_run_date.txt` file.
- Backtests use Yahoo Finance closing prices and depend on third-party data availability.
- Market data, API fields, and network availability can change without notice.

## Author

**Harshit Chaudhary**

[![GitHub](https://img.shields.io/badge/GitHub-Harshit--Chaudhry-181717?logo=github)](https://github.com/Harshit-Chaudhry)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2)](https://www.linkedin.com/in/defquant-chaudhary/)