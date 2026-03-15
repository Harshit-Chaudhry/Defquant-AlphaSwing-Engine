"""
AlphaSwing Backtest Analyzer
=============================
Usage:
    python backtest_analyzer.py --folder data/

Requirements:
    pip install yfinance pandas matplotlib seaborn plotly kaleido

What it does:
- Loads all portfolio_simulation_*.csv files from the given folder
- Fetches historical price data from yfinance for each stock (NSE: adds .NS suffix)
- Calculates returns for each stock from buy date → till today
- Shows returns at 1D, 5D, 10D, 1M, 3M, 6M and "till today" horizons
- Generates interactive charts:
    1. Per-stock price chart (daily candle/line from buy date to today)
    2. Return heatmap across all stocks and time horizons
    3. Portfolio-level cumulative P&L over time
    4. Bar chart: best & worst performers
    5. Day-wise portfolio hit rate (% stocks that were profitable)
"""

import os
import glob
import argparse
import warnings
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import matplotlib.cm as cm
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

TODAY = datetime.today().date()
OUTPUT_DIR = "backtest_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Time horizons to evaluate ─────────────────────────────────────────────
HORIZONS = {
    "1D":   1,
    "5D":   5,
    "10D":  10,
    "1M":   21,   # ~21 trading days
    "3M":   63,
    "6M":   126,
    "Till Today": None  # use actual days from buy to today
}

NSE_SUFFIX = ".NS"


# ─── Helpers ────────────────────────────────────────────────────────────────

def to_nse(symbol: str) -> str:
    """Add .NS suffix for NSE stocks if not already present."""
    symbol = symbol.strip().upper()
    if not symbol.endswith(".NS") and not symbol.endswith(".BO"):
        return symbol + NSE_SUFFIX
    return symbol


def load_all_portfolios(folder: str) -> pd.DataFrame:
    """Load all portfolio_simulation_*.csv files from a folder."""
    pattern = os.path.join(folder, "portfolio_simulation_*.csv")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No portfolio_simulation_*.csv files found in: {folder}\n"
            f"Make sure your CSV files are named like: portfolio_simulation_20250702.csv"
        )

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df["source_file"] = os.path.basename(f)
            dfs.append(df)
            print(f"  ✅ Loaded: {os.path.basename(f)}  ({len(df)} stocks)")
        except Exception as e:
            print(f"  ⚠️  Skipped {f}: {e}")

    combined = pd.concat(dfs, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.date
    combined["ticker"] = combined["symbol"].apply(to_nse)
    return combined


def fetch_price_history(tickers: list, start_date, end_date=None) -> dict:
    """
    Fetch daily Close prices for a list of tickers.
    Returns dict: {ticker: pd.Series indexed by date}
    """
    if end_date is None:
        end_date = TODAY + timedelta(days=1)  # inclusive

    print(f"\n[INFO] Fetching price history for {len(tickers)} unique tickers from yfinance...")
    prices = {}

    for ticker in tickers:
        try:
            data = yf.download(ticker, start=str(start_date), end=str(end_date),
                               progress=False, auto_adjust=True)
            if data.empty:
                # Try BSE
                bse_ticker = ticker.replace(".NS", ".BO")
                data = yf.download(bse_ticker, start=str(start_date), end=str(end_date),
                                   progress=False, auto_adjust=True)
                if not data.empty:
                    print(f"  ℹ️  {ticker} → fell back to BSE ({bse_ticker})")
                    ticker = bse_ticker

            if not data.empty:
                close = data["Close"].squeeze()
                close.index = pd.to_datetime(close.index).date
                prices[ticker] = close
                print(f"  ✅ {ticker}: {len(close)} days of data")
            else:
                print(f"  ❌ {ticker}: No data found")
        except Exception as e:
            print(f"  ❌ {ticker}: Error — {e}")

    return prices


def get_price_on_or_after(price_series: pd.Series, target_date) -> "float | None":
    """Get the closing price on target_date or the next available trading day."""
    available = [d for d in price_series.index if d >= target_date]
    if not available:
        return None
    return float(price_series[available[0]])


def calculate_returns(portfolio_df: pd.DataFrame, prices: dict) -> pd.DataFrame:
    """
    For each stock/row compute returns at all horizon windows.
    """
    rows = []

    for _, row in portfolio_df.iterrows():
        buy_date = row["date"]
        ticker   = row["ticker"]
        buy_price = float(row["price"])
        symbol   = row["symbol"]
        coName   = row.get("coName", symbol)

        if ticker not in prices:
            continue

        series = prices[ticker]
        result = {
            "date":      buy_date,
            "symbol":    symbol,
            "coName":    coName,
            "ticker":    ticker,
            "buy_price": buy_price,
            "qty":       row.get("qty", 0),
            "score":     row.get("score", None),
        }

        for label, days in HORIZONS.items():
            if days is None:
                # Till Today
                target = TODAY
            else:
                target = buy_date + timedelta(days=days * 1.5)  # buffer for weekends

            exit_price = get_price_on_or_after(series, target if days is None
                         else buy_date + timedelta(days=days))

            if exit_price is None or buy_price == 0:
                result[f"ret_{label}"] = None
                result[f"exit_{label}"] = None
            else:
                ret = (exit_price - buy_price) / buy_price * 100
                result[f"ret_{label}"]  = round(ret, 2)
                result[f"exit_{label}"] = round(exit_price, 2)

        result["days_held"] = (TODAY - buy_date).days
        rows.append(result)

    return pd.DataFrame(rows)


# ─── Chart Functions ─────────────────────────────────────────────────────────

def chart_individual_stock(symbol, ticker, buy_date, buy_price, prices, output_dir):
    """Line chart: daily price from buy date to today with buy marker."""
    if ticker not in prices:
        return

    series = prices[ticker]
    mask   = [d >= buy_date for d in series.index]
    dates  = [d for d, m in zip(series.index, mask) if m]
    vals   = [series[d] for d in dates]

    if not dates:
        return

    fig, ax = plt.subplots(figsize=(12, 5))
    color = "#2196F3"
    ax.plot(dates, vals, color=color, linewidth=1.8, zorder=3)
    ax.fill_between(dates, vals, min(vals) * 0.98, alpha=0.12, color=color)
    ax.axhline(buy_price, color="#FF5722", linestyle="--", linewidth=1.2,
               label=f"Buy Price ₹{buy_price:.2f}")
    ax.scatter([dates[0]], [vals[0]], color="#FF5722", zorder=5, s=80)

    ret_till_now = (vals[-1] - buy_price) / buy_price * 100
    ret_color    = "#4CAF50" if ret_till_now >= 0 else "#F44336"
    ax.annotate(f"{ret_till_now:+.1f}%",
                xy=(dates[-1], vals[-1]),
                xytext=(10, 0), textcoords="offset points",
                fontsize=11, color=ret_color, fontweight="bold")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    ax.set_title(f"{symbol}  —  Daily Price Chart (Buy: {buy_date})", fontsize=14, fontweight="bold")
    ax.set_ylabel("Price (₹)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = os.path.join(output_dir, "stock_charts", f"{symbol}_price_chart.png")
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    plt.savefig(fname, dpi=120)
    plt.close()


def chart_return_heatmap(returns_df: pd.DataFrame, output_dir: str):
    """Heatmap: stocks (rows) × return horizons (cols)."""
    horizon_cols = [f"ret_{h}" for h in HORIZONS]
    available    = [c for c in horizon_cols if c in returns_df.columns]

    pivot = returns_df[["symbol"] + available].set_index("symbol")
    pivot.columns = [c.replace("ret_", "") for c in pivot.columns]
    pivot = pivot.astype(float)

    fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 1.5),
                                    max(6,  len(pivot) * 0.5 + 2)))

    vmax = max(abs(pivot.values[~np.isnan(pivot.values)].max()), 1) if pivot.size else 10
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    im   = ax.imshow(pivot.values, cmap="RdYlGn", norm=norm, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.1f}%", ha="center", va="center",
                        fontsize=8, color="black" if abs(val) < vmax * 0.6 else "white")

    plt.colorbar(im, ax=ax, label="Return %")
    ax.set_title("Return Heatmap — All Stocks × All Horizons", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "heatmap_returns.png"), dpi=130)
    plt.close()
    print("  ✅ Saved: heatmap_returns.png")


def chart_cumulative_pnl(returns_df: pd.DataFrame, prices: dict, portfolio_df: pd.DataFrame, output_dir: str):
    """Cumulative invested P&L over calendar time."""
    all_dates = sorted(set(
        d for ticker in prices for d in prices[ticker].index
        if d >= min(portfolio_df["date"])
    ))

    daily_pnl = []
    for d in all_dates:
        total_cost  = 0
        total_value = 0
        for _, row in portfolio_df.iterrows():
            if row["date"] > d:
                continue
            ticker = row["ticker"]
            if ticker not in prices:
                continue
            available = [x for x in prices[ticker].index if x >= row["date"] and x <= d]
            if not available:
                continue
            current_price = float(prices[ticker][available[-1]])
            qty           = int(row.get("qty", 0))
            buy_price     = float(row["price"])
            total_cost   += qty * buy_price
            total_value  += qty * current_price

        if total_cost > 0:
            daily_pnl.append({"date": d, "pnl": total_value - total_cost,
                               "pnl_pct": (total_value - total_cost) / total_cost * 100})

    if not daily_pnl:
        print("  ⚠️  Not enough data for cumulative P&L chart.")
        return

    pnl_df = pd.DataFrame(daily_pnl)
    color  = "#4CAF50" if pnl_df["pnl_pct"].iloc[-1] >= 0 else "#F44336"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1.plot(pnl_df["date"], pnl_df["pnl"], color=color, linewidth=2)
    ax1.fill_between(pnl_df["date"], pnl_df["pnl"], 0, alpha=0.2, color=color)
    ax1.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax1.set_ylabel("Absolute P&L (₹)")
    ax1.set_title("Portfolio Cumulative P&L Over Time", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    ax2.plot(pnl_df["date"], pnl_df["pnl_pct"], color=color, linewidth=2)
    ax2.fill_between(pnl_df["date"], pnl_df["pnl_pct"], 0, alpha=0.2, color=color)
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("Return %")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    fig.autofmt_xdate()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cumulative_pnl.png"), dpi=130)
    plt.close()
    print("  ✅ Saved: cumulative_pnl.png")


def chart_best_worst(returns_df: pd.DataFrame, output_dir: str):
    """Horizontal bar chart of best and worst performers (till today)."""
    col = "ret_Till Today"
    if col not in returns_df.columns:
        return

    df = returns_df[["symbol", col]].dropna().sort_values(col)
    n  = min(10, len(df) // 2)
    if n == 0:
        return

    worst = df.head(n)
    best  = df.tail(n).iloc[::-1]
    combined = pd.concat([best, worst])

    colors = ["#4CAF50" if v >= 0 else "#F44336" for v in combined[col]]

    fig, ax = plt.subplots(figsize=(10, max(6, len(combined) * 0.45)))
    bars = ax.barh(combined["symbol"], combined[col], color=colors, edgecolor="white", height=0.6)
    ax.axvline(0, color="black", linewidth=0.8)

    for bar, val in zip(bars, combined[col]):
        ax.text(val + (0.3 if val >= 0 else -0.3), bar.get_y() + bar.get_height() / 2,
                f"{val:+.1f}%", va="center",
                ha="left" if val >= 0 else "right", fontsize=9)

    ax.set_xlabel("Return % (Till Today)")
    ax.set_title("Best & Worst Performers — Till Today", fontsize=14, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "best_worst_performers.png"), dpi=130)
    plt.close()
    print("  ✅ Saved: best_worst_performers.png")


def chart_hitrate_by_date(returns_df: pd.DataFrame, output_dir: str):
    """Bar chart: % of profitable stocks per portfolio date."""
    col = "ret_Till Today"
    if col not in returns_df.columns:
        return

    df = returns_df[["date", "symbol", col]].dropna()
    grouped = df.groupby("date")[col].apply(
        lambda x: (x > 0).sum() / len(x) * 100
    ).reset_index()
    grouped.columns = ["date", "hit_rate"]
    grouped = grouped.sort_values("date")

    colors = ["#4CAF50" if v >= 50 else "#F44336" for v in grouped["hit_rate"]]

    fig, ax = plt.subplots(figsize=(max(10, len(grouped) * 0.9), 5))
    ax.bar(grouped["date"].astype(str), grouped["hit_rate"], color=colors, edgecolor="white")
    ax.axhline(50, color="gray", linestyle="--", linewidth=1, label="50% breakeven")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Hit Rate (%)")
    ax.set_xlabel("Portfolio Date")
    ax.set_title("Hit Rate by Portfolio Date (% stocks profitable till today)",
                 fontsize=13, fontweight="bold")
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "hitrate_by_date.png"), dpi=130)
    plt.close()
    print("  ✅ Saved: hitrate_by_date.png")


def chart_horizon_distribution(returns_df: pd.DataFrame, output_dir: str):
    """Box plot of return distributions across horizons."""
    horizon_cols = {h: f"ret_{h}" for h in HORIZONS}
    available    = {h: c for h, c in horizon_cols.items() if c in returns_df.columns}

    data   = [returns_df[c].dropna().values for c in available.values()]
    labels = list(available.keys())

    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False,
                    medianprops=dict(color="black", linewidth=2))

    colors_bp = ["#90CAF9", "#80DEEA", "#A5D6A7", "#FFCC80", "#EF9A9A", "#CE93D8", "#BCAAA4"]
    for patch, color in zip(bp["boxes"], colors_bp):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_ylabel("Return %")
    ax.set_title("Return Distribution Across Holding Periods", fontsize=14, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "horizon_distribution.png"), dpi=130)
    plt.close()
    print("  ✅ Saved: horizon_distribution.png")


def print_summary(returns_df: pd.DataFrame):
    """Print a clean summary table to terminal."""
    print("\n" + "=" * 70)
    print("  BACKTEST SUMMARY")
    print("=" * 70)
    print(f"  Total stocks analyzed : {len(returns_df)}")
    print(f"  Portfolio dates        : {returns_df['date'].nunique()}")
    print(f"  Date range             : {returns_df['date'].min()} → {TODAY}")
    print()

    for label in HORIZONS:
        col = f"ret_{label}"
        if col not in returns_df.columns:
            continue
        vals = returns_df[col].dropna()
        if vals.empty:
            continue
        winners = (vals > 0).sum()
        print(f"  [{label:>10}]  Avg: {vals.mean():+.2f}%  |  "
              f"Median: {vals.median():+.2f}%  |  "
              f"Win Rate: {winners}/{len(vals)} ({winners/len(vals)*100:.0f}%)")

    print()
    col = "ret_Till Today"
    if col in returns_df.columns:
        returns_df[col] = pd.to_numeric(returns_df[col], errors="coerce")
        top5 = returns_df.nlargest(5, col)[["symbol", "date", col]]
        bot5 = returns_df.nsmallest(5, col)[["symbol", "date", col]]
        print("  🏆 Top 5 Performers (Till Today):")
        print(top5.to_string(index=False))
        print()
        print("  💀 Bottom 5 Performers (Till Today):")
        print(bot5.to_string(index=False))
    print("=" * 70)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AlphaSwing Backtest Analyzer")
    parser.add_argument("--folder", default="data",
                        help="Folder containing portfolio_simulation_*.csv files")
    parser.add_argument("--output", default="backtest_output",
                        help="Output folder for charts")
    args = parser.parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = args.output
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n🔍 Loading portfolio files...")
    portfolio_df = load_all_portfolios(args.folder)
    print(f"\n  Total rows loaded: {len(portfolio_df)}")

    # Fetch price history for all unique tickers
    unique_tickers = portfolio_df["ticker"].unique().tolist()
    earliest_date  = portfolio_df["date"].min()
    prices = fetch_price_history(unique_tickers, start_date=earliest_date)

    # Calculate returns
    print("\n[INFO] Calculating returns across all horizons...")
    returns_df = calculate_returns(portfolio_df, prices)

    # Ensure all return columns are numeric (fixes object dtype edge cases)
    ret_cols = [c for c in returns_df.columns if c.startswith("ret_")]
    returns_df[ret_cols] = returns_df[ret_cols].apply(pd.to_numeric, errors="coerce")

    # Save returns CSV
    out_csv = os.path.join(OUTPUT_DIR, "backtest_results.csv")
    returns_df.to_csv(out_csv, index=False)
    print(f"\n  ✅ Returns data saved: {out_csv}")

    # Print summary
    print_summary(returns_df)

    # ── Generate Charts ──────────────────────────────────────────────────────
    print("\n[INFO] Generating charts...")

    print("  → Return Heatmap")
    chart_return_heatmap(returns_df, OUTPUT_DIR)

    print("  → Cumulative Portfolio P&L")
    chart_cumulative_pnl(returns_df, prices, portfolio_df, OUTPUT_DIR)

    print("  → Best & Worst Performers")
    chart_best_worst(returns_df, OUTPUT_DIR)

    print("  → Hit Rate by Date")
    chart_hitrate_by_date(returns_df, OUTPUT_DIR)

    print("  → Horizon Distribution (Box Plot)")
    chart_horizon_distribution(returns_df, OUTPUT_DIR)

    print("  → Individual Stock Price Charts")
    for _, row in returns_df.iterrows():
        chart_individual_stock(
            symbol=row["symbol"],
            ticker=row["ticker"],
            buy_date=row["date"],
            buy_price=row["buy_price"],
            prices=prices,
            output_dir=OUTPUT_DIR
        )

    print(f"\n✅ All done! Charts saved in: {OUTPUT_DIR}/")
    print(f"   → Stock charts: {OUTPUT_DIR}/stock_charts/")
    print(f"   → Results CSV: {out_csv}")


if __name__ == "__main__":
    main()