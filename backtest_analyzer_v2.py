"""
AlphaSwing Backtest Analyzer v2 — With Exit Rules
===================================================
Usage:
    python backtest_analyzer_v2.py --folder data/

    # Custom exit rules:
    python backtest_analyzer_v2.py --folder data/ --stop_loss 7 --trail_stop 15 --max_hold 25

Requirements:
    pip install yfinance pandas matplotlib numpy

Exit Rules Applied (configurable via CLI args):
    1. Hard Stop-Loss    : exit if price drops X% below buy price        (default: -7%)
    2. Trailing Stop     : exit if price drops X% below peak since buy   (default: -15% from peak)
    3. Max Hold          : exit after N trading days max                  (default: 25 days)
    → whichever triggers FIRST wins

Outputs (in backtest_output_v2/):
    - backtest_results_v2.csv          → per-trade detail with exit reason
    - strategy_comparison.png          → With vs Without exit rules P&L
    - cumulative_pnl_v2.png            → P&L curve with exit rules
    - exit_reason_breakdown.png        → pie/bar of why trades exited
    - return_distribution_v2.png       → box plot with/without rules
    - hitrate_by_date_v2.png           → hit rate per portfolio date
    - best_worst_v2.png                → top/bottom performers
    - monthly_performance.png          → avg return per calendar month
    - drawdown_chart.png               → portfolio drawdown curve
    - stock_charts/<SYMBOL>.png        → individual stock charts
"""

import os
import glob
import argparse
import warnings
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm
from datetime import datetime, timedelta
from collections import defaultdict

warnings.filterwarnings("ignore")

TODAY      = datetime.today().date()
NSE_SUFFIX = ".NS"

# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def to_nse(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if not symbol.endswith(".NS") and not symbol.endswith(".BO"):
        return symbol + NSE_SUFFIX
    return symbol


def load_all_portfolios(folder: str) -> pd.DataFrame:
    pattern = os.path.join(folder, "portfolio_simulation_*.csv")
    files   = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No portfolio_simulation_*.csv files found in: {folder}"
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

    combined          = pd.concat(dfs, ignore_index=True)
    combined["date"]  = pd.to_datetime(combined["date"]).dt.date
    combined["ticker"]= combined["symbol"].apply(to_nse)
    return combined


def fetch_price_history(tickers: list, start_date, end_date=None) -> dict:
    if end_date is None:
        end_date = TODAY + timedelta(days=1)

    print(f"\n[INFO] Fetching price history for {len(tickers)} tickers...")
    prices = {}
    for ticker in tickers:
        try:
            data = yf.download(ticker, start=str(start_date), end=str(end_date),
                               progress=False, auto_adjust=True)
            if data.empty:
                bse = ticker.replace(".NS", ".BO")
                data = yf.download(bse, start=str(start_date), end=str(end_date),
                                   progress=False, auto_adjust=True)
                if not data.empty:
                    print(f"  ℹ️  {ticker} → BSE fallback ({bse})")
                    ticker = bse

            if not data.empty:
                close = data["Close"].squeeze()
                close.index = pd.to_datetime(close.index).date
                prices[ticker] = close
                print(f"  ✅ {ticker}: {len(close)} days")
            else:
                print(f"  ❌ {ticker}: No data")
        except Exception as e:
            print(f"  ❌ {ticker}: {e}")
    return prices


# ══════════════════════════════════════════════════════════════════════════════
#  EXIT LOGIC ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def simulate_exit(series: pd.Series, buy_date, buy_price: float,
                  stop_loss_pct: float, trail_stop_pct: float,
                  max_hold_days: int) -> "dict | None":
    """
    Walk forward day by day from buy_date and apply exit rules.
    Returns dict with exit_date, exit_price, exit_reason, return_pct, days_held.
    """
    trading_days = sorted([d for d in series.index if d >= buy_date])
    if not trading_days:
        return None

    peak_price   = buy_price
    stop_loss_lvl = buy_price * (1 - stop_loss_pct / 100)

    for i, day in enumerate(trading_days):
        price = float(series[day])

        # Update trailing peak
        if price > peak_price:
            peak_price = price

        trail_stop_lvl = peak_price * (1 - trail_stop_pct / 100)

        # ── Check exit conditions ────────────────────────────────────────────
        reason = None

        if price <= stop_loss_lvl:
            reason = f"Stop-Loss ({-stop_loss_pct:.0f}%)"
        elif price <= trail_stop_lvl and peak_price > buy_price * 1.01:
            # Only trigger trailing stop if we were actually up at some point
            reason = f"Trailing Stop ({-trail_stop_pct:.0f}% from peak)"
        elif i + 1 >= max_hold_days:
            reason = f"Max Hold ({max_hold_days}d)"

        if reason:
            ret = (price - buy_price) / buy_price * 100
            return {
                "exit_date":   day,
                "exit_price":  round(price, 2),
                "exit_reason": reason,
                "return_pct":  round(ret, 2),
                "days_held":   i + 1,
                "peak_price":  round(peak_price, 2),
            }

    # No exit triggered → still holding, mark at last available price
    last_day   = trading_days[-1]
    last_price = float(series[last_day])
    ret        = (last_price - buy_price) / buy_price * 100
    return {
        "exit_date":   last_day,
        "exit_price":  round(last_price, 2),
        "exit_reason": "Still Holding",
        "return_pct":  round(ret, 2),
        "days_held":   len(trading_days),
        "peak_price":  round(peak_price, 2),
    }


def simulate_exit_no_rules(series: pd.Series, buy_date, buy_price: float) -> dict:
    """Baseline: hold from buy_date till today with no exit rules."""
    trading_days = sorted([d for d in series.index if d >= buy_date])
    if not trading_days:
        return None
    last_day   = trading_days[-1]
    last_price = float(series[last_day])
    ret        = (last_price - buy_price) / buy_price * 100
    return {
        "exit_date":   last_day,
        "exit_price":  round(last_price, 2),
        "exit_reason": "No Rules (Hold)",
        "return_pct":  round(ret, 2),
        "days_held":   len(trading_days),
        "peak_price":  round(max(float(series[d]) for d in trading_days), 2),
    }


def run_backtest(portfolio_df: pd.DataFrame, prices: dict,
                 stop_loss_pct: float, trail_stop_pct: float,
                 max_hold_days: int) -> pd.DataFrame:
    rows = []
    for _, row in portfolio_df.iterrows():
        buy_date  = row["date"]
        ticker    = row["ticker"]
        buy_price = float(row["price"])
        symbol    = row["symbol"]
        coName    = row.get("coName", symbol)
        qty       = int(row.get("qty", 0))

        if ticker not in prices:
            continue

        series = prices[ticker]

        # With exit rules
        ex = simulate_exit(series, buy_date, buy_price,
                           stop_loss_pct, trail_stop_pct, max_hold_days)
        # Baseline (no rules)
        base = simulate_exit_no_rules(series, buy_date, buy_price)

        if ex is None:
            continue

        rows.append({
            "date":             buy_date,
            "symbol":           symbol,
            "coName":           coName,
            "ticker":           ticker,
            "buy_price":        buy_price,
            "qty":              qty,
            "score":            row.get("score", None),
            # With rules
            "exit_date":        ex["exit_date"],
            "exit_price":       ex["exit_price"],
            "exit_reason":      ex["exit_reason"],
            "return_pct":       ex["return_pct"],
            "days_held":        ex["days_held"],
            "peak_price":       ex["peak_price"],
            "pnl_inr":          round(qty * (ex["exit_price"] - buy_price), 2),
            # Baseline
            "base_exit_price":  base["exit_price"] if base else None,
            "base_return_pct":  base["return_pct"] if base else None,
            "base_pnl_inr":     round(qty * (base["exit_price"] - buy_price), 2) if base else None,
        })

    df = pd.DataFrame(rows)
    for col in ["return_pct", "base_return_pct"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY PRINTER
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(df: pd.DataFrame, stop_loss_pct, trail_stop_pct, max_hold_days):
    print("\n" + "═" * 72)
    print("  BACKTEST SUMMARY — WITH EXIT RULES")
    print("═" * 72)
    print(f"  Rules  : Stop-Loss={stop_loss_pct}% | Trailing-Stop={trail_stop_pct}% | Max-Hold={max_hold_days}d")
    print(f"  Trades : {len(df)}  |  Dates: {df['date'].nunique()}  |  Range: {df['date'].min()} → {TODAY}")
    print()

    wr  = df["return_pct"]
    bwr = df["base_return_pct"]

    print(f"  {'Metric':<28} {'With Rules':>14} {'No Rules (Hold)':>16}")
    print(f"  {'-'*58}")

    def fmt(series, fmt_str="+.2f"):
        v = series.dropna()
        return f"{v.mean():{fmt_str}}%" if len(v) else "N/A"

    win_with = (wr > 0).sum()
    win_base = (bwr > 0).sum()
    n_with   = wr.dropna().__len__()
    n_base   = bwr.dropna().__len__()

    med_with    = f"{wr.dropna().median():+.2f}%"
    med_base    = f"{bwr.dropna().median():+.2f}%"
    winrate_with = f"{win_with}/{n_with} ({win_with/n_with*100:.0f}%)"
    winrate_base = f"{win_base}/{n_base} ({win_base/n_base*100:.0f}%)"
    pnl_with    = f"{df['pnl_inr'].sum():+,.0f}"
    pnl_base    = f"{df['base_pnl_inr'].sum():+,.0f}"
    days_avg    = f"{df['days_held'].mean():.1f}"

    print(f"  {'Avg Return':<28} {fmt(wr):>14} {fmt(bwr):>16}")
    print(f"  {'Median Return':<28} {med_with:>14} {med_base:>16}")
    print(f"  {'Win Rate':<28} {winrate_with:>14} {winrate_base:>16}")
    print(f"  {'Total P&L (INR)':<28} {pnl_with:>14} {pnl_base:>16}")
    print(f"  {'Avg Days Held':<28} {days_avg:>14} {'N/A':>16}")

    print()
    print("  Exit Reason Breakdown:")
    reasons = df["exit_reason"].value_counts()
    for reason, count in reasons.items():
        pct = count / len(df) * 100
        avg_ret = df[df["exit_reason"] == reason]["return_pct"].mean()
        print(f"    {reason:<40} {count:>4} trades  ({pct:.0f}%)  avg: {avg_ret:+.2f}%")

    print()
    print("  🏆 Top 5 Performers (With Rules):")
    top5 = df.nlargest(5, "return_pct")[["symbol", "date", "return_pct", "exit_reason", "days_held"]]
    print(top5.to_string(index=False))
    print()
    print("  💀 Bottom 5 Performers (With Rules):")
    bot5 = df.nsmallest(5, "return_pct")[["symbol", "date", "return_pct", "exit_reason", "days_held"]]
    print(bot5.to_string(index=False))
    print("═" * 72)


# ══════════════════════════════════════════════════════════════════════════════
#  CHART FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

STYLE = {
    "bg":       "#0D1117",
    "fg":       "#E6EDF3",
    "grid":     "#21262D",
    "green":    "#3FB950",
    "red":      "#F85149",
    "blue":     "#58A6FF",
    "orange":   "#F78166",
    "yellow":   "#E3B341",
    "purple":   "#BC8CFF",
}

def apply_dark_style(fig, axes):
    fig.patch.set_facecolor(STYLE["bg"])
    if not hasattr(axes, '__iter__'):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor(STYLE["bg"])
        ax.tick_params(colors=STYLE["fg"])
        ax.xaxis.label.set_color(STYLE["fg"])
        ax.yaxis.label.set_color(STYLE["fg"])
        ax.title.set_color(STYLE["fg"])
        for spine in ax.spines.values():
            spine.set_edgecolor(STYLE["grid"])
        ax.grid(True, color=STYLE["grid"], linewidth=0.7, alpha=0.8)


def build_cumulative_curve(df: pd.DataFrame, col_pnl: str) -> pd.DataFrame:
    """Build a daily cumulative P&L series from trade-level data."""
    all_dates = sorted(set(
        [df["date"].min() + timedelta(days=i)
         for i in range((TODAY - df["date"].min()).days + 2)]
    ))
    daily = defaultdict(float)
    for _, row in df.iterrows():
        exit_d = row.get("exit_date")
        if pd.isna(exit_d):
            continue
        daily[exit_d] += row[col_pnl] if not pd.isna(row[col_pnl]) else 0

    cumulative = []
    running = 0
    for d in all_dates:
        running += daily.get(d, 0)
        cumulative.append({"date": d, "cumulative_pnl": running})

    return pd.DataFrame(cumulative)


def chart_strategy_comparison(df: pd.DataFrame, output_dir: str):
    """Side-by-side: With Rules vs No Rules cumulative P&L."""
    curve_rules = build_cumulative_curve(df, "pnl_inr")
    curve_base  = build_cumulative_curve(df, "base_pnl_inr")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    apply_dark_style(fig, [ax1, ax2])

    # With Rules
    color_r = STYLE["green"] if curve_rules["cumulative_pnl"].iloc[-1] >= 0 else STYLE["red"]
    ax1.plot(curve_rules["date"], curve_rules["cumulative_pnl"], color=color_r, linewidth=2)
    ax1.fill_between(curve_rules["date"], curve_rules["cumulative_pnl"], 0,
                     alpha=0.15, color=color_r)
    ax1.axhline(0, color=STYLE["fg"], linewidth=0.6, linestyle="--", alpha=0.5)
    ax1.set_title("With Exit Rules", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Cumulative P&L (₹)")
    final_r = curve_rules["cumulative_pnl"].iloc[-1]
    ax1.annotate(f"Final: ₹{final_r:+,.0f}", xy=(curve_rules["date"].iloc[-1], final_r),
                 xytext=(-80, 15), textcoords="offset points",
                 color=color_r, fontsize=10, fontweight="bold")

    # No Rules
    color_b = STYLE["green"] if curve_base["cumulative_pnl"].iloc[-1] >= 0 else STYLE["red"]
    ax2.plot(curve_base["date"], curve_base["cumulative_pnl"], color=color_b, linewidth=2)
    ax2.fill_between(curve_base["date"], curve_base["cumulative_pnl"], 0,
                     alpha=0.15, color=color_b)
    ax2.axhline(0, color=STYLE["fg"], linewidth=0.6, linestyle="--", alpha=0.5)
    ax2.set_title("No Rules (Hold Till Today)", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Cumulative P&L (₹)")
    final_b = curve_base["cumulative_pnl"].iloc[-1]
    ax2.annotate(f"Final: ₹{final_b:+,.0f}", xy=(curve_base["date"].iloc[-1], final_b),
                 xytext=(-80, 15), textcoords="offset points",
                 color=color_b, fontsize=10, fontweight="bold")

    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        fig.autofmt_xdate()

    fig.suptitle("Strategy Comparison — Exit Rules vs Buy & Hold",
                 fontsize=15, fontweight="bold", color=STYLE["fg"], y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "strategy_comparison.png"),
                dpi=140, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()
    print("  ✅ strategy_comparison.png")


def chart_cumulative_pnl(df: pd.DataFrame, output_dir: str):
    """Cumulative P&L with drawdown shading."""
    curve = build_cumulative_curve(df, "pnl_inr")
    curve["peak"]     = curve["cumulative_pnl"].cummax()
    curve["drawdown"] = curve["cumulative_pnl"] - curve["peak"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    apply_dark_style(fig, [ax1, ax2])

    color = STYLE["green"] if curve["cumulative_pnl"].iloc[-1] >= 0 else STYLE["red"]
    ax1.plot(curve["date"], curve["cumulative_pnl"], color=color, linewidth=2, zorder=3)
    ax1.fill_between(curve["date"], curve["cumulative_pnl"], 0,
                     where=curve["cumulative_pnl"] >= 0, alpha=0.2, color=STYLE["green"])
    ax1.fill_between(curve["date"], curve["cumulative_pnl"], 0,
                     where=curve["cumulative_pnl"] < 0,  alpha=0.2, color=STYLE["red"])
    ax1.axhline(0, color=STYLE["fg"], linewidth=0.6, linestyle="--", alpha=0.4)
    ax1.set_ylabel("Cumulative P&L (₹)", color=STYLE["fg"])
    ax1.set_title("Portfolio Cumulative P&L — With Exit Rules", fontsize=14,
                  fontweight="bold", color=STYLE["fg"])

    ax2.fill_between(curve["date"], curve["drawdown"], 0,
                     color=STYLE["red"], alpha=0.4)
    ax2.plot(curve["date"], curve["drawdown"], color=STYLE["red"], linewidth=1)
    ax2.set_ylabel("Drawdown (₹)", color=STYLE["fg"])
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    fig.autofmt_xdate()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cumulative_pnl_v2.png"),
                dpi=140, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()
    print("  ✅ cumulative_pnl_v2.png")


def chart_exit_reasons(df: pd.DataFrame, output_dir: str):
    """Bar chart of exit reasons with avg return per reason."""
    reasons  = df.groupby("exit_reason").agg(
        count=("return_pct", "count"),
        avg_ret=("return_pct", "mean")
    ).reset_index().sort_values("count", ascending=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    apply_dark_style(fig, [ax1, ax2])

    colors_count = [STYLE["blue"]] * len(reasons)
    ax1.barh(reasons["exit_reason"], reasons["count"],
             color=colors_count, edgecolor=STYLE["bg"], height=0.6)
    ax1.set_xlabel("Number of Trades", color=STYLE["fg"])
    ax1.set_title("Trades by Exit Reason", fontsize=12, fontweight="bold")
    for i, (_, row) in enumerate(reasons.iterrows()):
        ax1.text(row["count"] + 0.5, i, str(int(row["count"])),
                 va="center", color=STYLE["fg"], fontsize=9)

    colors_ret = [STYLE["green"] if v >= 0 else STYLE["red"] for v in reasons["avg_ret"]]
    ax2.barh(reasons["exit_reason"], reasons["avg_ret"],
             color=colors_ret, edgecolor=STYLE["bg"], height=0.6)
    ax2.axvline(0, color=STYLE["fg"], linewidth=0.8)
    ax2.set_xlabel("Avg Return %", color=STYLE["fg"])
    ax2.set_title("Avg Return by Exit Reason", fontsize=12, fontweight="bold")
    for i, (_, row) in enumerate(reasons.iterrows()):
        offset = 0.2 if row["avg_ret"] >= 0 else -0.2
        ax2.text(row["avg_ret"] + offset, i, f"{row['avg_ret']:+.1f}%",
                 va="center", ha="left" if row["avg_ret"] >= 0 else "right",
                 color=STYLE["fg"], fontsize=9)

    fig.suptitle("Exit Reason Analysis", fontsize=14, fontweight="bold",
                 color=STYLE["fg"])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exit_reason_breakdown.png"),
                dpi=140, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()
    print("  ✅ exit_reason_breakdown.png")


def chart_return_distribution(df: pd.DataFrame, output_dir: str):
    """Box plot: With Rules vs No Rules return distribution."""
    fig, ax = plt.subplots(figsize=(10, 6))
    apply_dark_style(fig, ax)

    data   = [df["return_pct"].dropna().values, df["base_return_pct"].dropna().values]
    labels = ["With Exit Rules", "No Rules (Hold)"]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False,
                    medianprops=dict(color="white", linewidth=2),
                    whiskerprops=dict(color=STYLE["fg"]),
                    capprops=dict(color=STYLE["fg"]),
                    flierprops=dict(markerfacecolor=STYLE["orange"], markersize=4, alpha=0.5))

    bp["boxes"][0].set_facecolor(STYLE["green"])
    bp["boxes"][0].set_alpha(0.5)
    bp["boxes"][1].set_facecolor(STYLE["red"])
    bp["boxes"][1].set_alpha(0.5)

    ax.axhline(0, color=STYLE["yellow"], linewidth=1.2, linestyle="--", alpha=0.7)
    ax.set_ylabel("Return %")
    ax.set_title("Return Distribution: With Exit Rules vs No Rules",
                 fontsize=13, fontweight="bold")

    # Add stats annotation
    for i, (col, label) in enumerate(zip(["return_pct", "base_return_pct"], labels), 1):
        vals = df[col].dropna()
        ax.text(i, ax.get_ylim()[1] * 0.92,
                f"Avg: {vals.mean():+.1f}%\nWin: {(vals>0).sum()}/{len(vals)}",
                ha="center", va="top", fontsize=9,
                color=STYLE["green"] if vals.mean() >= 0 else STYLE["red"],
                bbox=dict(boxstyle="round,pad=0.3", facecolor=STYLE["bg"], alpha=0.8))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "return_distribution_v2.png"),
                dpi=140, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()
    print("  ✅ return_distribution_v2.png")


def chart_hitrate_by_date(df: pd.DataFrame, output_dir: str):
    """Hit rate (% profitable) per portfolio date — fixed date axis."""
    grouped = df.groupby("date")["return_pct"].apply(
        lambda x: (x > 0).sum() / len(x) * 100
    ).reset_index()
    grouped.columns      = ["date", "hit_rate"]
    grouped              = grouped.sort_values("date")
    grouped["date"]      = pd.to_datetime(grouped["date"])

    fig, ax = plt.subplots(figsize=(max(12, len(grouped) * 0.25), 6))
    apply_dark_style(fig, ax)

    colors = [STYLE["green"] if v >= 50 else STYLE["red"] for v in grouped["hit_rate"]]
    ax.bar(grouped["date"], grouped["hit_rate"], color=colors,
           edgecolor=STYLE["bg"], width=1.5)
    ax.axhline(50, color=STYLE["yellow"], linestyle="--", linewidth=1.2,
               label="50% breakeven")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Hit Rate (%)")
    ax.set_xlabel("Portfolio Date")
    ax.set_title("Hit Rate per Portfolio Date (With Exit Rules)",
                 fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.legend(labelcolor=STYLE["fg"])
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "hitrate_by_date_v2.png"),
                dpi=140, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()
    print("  ✅ hitrate_by_date_v2.png")


def chart_best_worst(df: pd.DataFrame, output_dir: str):
    """Top 10 and bottom 10 performers."""
    col     = "return_pct"
    sorted_ = df[["symbol", "date", col, "exit_reason"]].dropna(subset=[col]).sort_values(col)
    n       = min(10, len(sorted_) // 2)
    if n == 0:
        return

    worst    = sorted_.head(n)
    best     = sorted_.tail(n).iloc[::-1]
    combined = pd.concat([best, worst])
    labels   = [f"{r['symbol']} ({str(r['date'])[5:]})" for _, r in combined.iterrows()]
    colors   = [STYLE["green"] if v >= 0 else STYLE["red"] for v in combined[col]]

    fig, ax = plt.subplots(figsize=(11, max(7, len(combined) * 0.5)))
    apply_dark_style(fig, ax)

    bars = ax.barh(labels, combined[col].values, color=colors,
                   edgecolor=STYLE["bg"], height=0.65)
    ax.axvline(0, color=STYLE["fg"], linewidth=0.8)
    for bar, val in zip(bars, combined[col].values):
        ax.text(val + (0.5 if val >= 0 else -0.5),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.1f}%", va="center",
                ha="left" if val >= 0 else "right",
                color=STYLE["fg"], fontsize=9)

    ax.set_xlabel("Return %")
    ax.set_title("Top 10 & Bottom 10 Performers (With Exit Rules)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "best_worst_v2.png"),
                dpi=140, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()
    print("  ✅ best_worst_v2.png")


def chart_monthly_performance(df: pd.DataFrame, output_dir: str):
    """Avg return grouped by calendar month of buy date."""
    tmp           = df.copy()
    tmp["month"]  = pd.to_datetime(tmp["date"]).dt.to_period("M")
    monthly = tmp.groupby("month").agg(
        avg_ret=("return_pct", "mean"),
        count=("return_pct", "count"),
        win_rate=("return_pct", lambda x: (x > 0).mean() * 100)
    ).reset_index()
    monthly["month_str"] = monthly["month"].astype(str)

    fig, ax = plt.subplots(figsize=(max(10, len(monthly) * 1.1), 6))
    apply_dark_style(fig, ax)

    colors = [STYLE["green"] if v >= 0 else STYLE["red"] for v in monthly["avg_ret"]]
    bars   = ax.bar(monthly["month_str"], monthly["avg_ret"],
                    color=colors, edgecolor=STYLE["bg"], width=0.6)

    for bar, row in zip(bars, monthly.itertuples()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.2 if row.avg_ret >= 0 else -0.5),
                f"{row.avg_ret:+.1f}%\n({int(row.win_rate)}%)",
                ha="center", va="bottom" if row.avg_ret >= 0 else "top",
                fontsize=8, color=STYLE["fg"])

    ax.axhline(0, color=STYLE["fg"], linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_ylabel("Avg Return %")
    ax.set_xlabel("Month")
    ax.set_title("Monthly Average Return (With Exit Rules)",
                 fontsize=13, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "monthly_performance.png"),
                dpi=140, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()
    print("  ✅ monthly_performance.png")


def chart_individual_stock(symbol, ticker, buy_date, buy_price,
                           exit_date, exit_price, exit_reason,
                           prices, output_dir):
    """Price chart per stock with buy/exit markers and exit rule lines."""
    if ticker not in prices:
        return
    series = prices[ticker]
    dates  = sorted([d for d in series.index if d >= buy_date])
    if not dates:
        return
    vals = [float(series[d]) for d in dates]

    fig, ax = plt.subplots(figsize=(13, 5))
    apply_dark_style(fig, ax)

    ax.plot(dates, vals, color=STYLE["blue"], linewidth=1.8, zorder=3)
    ax.fill_between(dates, vals, min(vals) * 0.97, alpha=0.1, color=STYLE["blue"])

    # Buy line
    ax.axhline(buy_price, color=STYLE["yellow"], linestyle="--",
               linewidth=1.2, label=f"Buy ₹{buy_price:.2f}", alpha=0.8)
    ax.scatter([dates[0]], [vals[0]], color=STYLE["yellow"], zorder=6, s=90)

    # Exit marker
    if exit_date in series.index:
        ax.scatter([exit_date], [exit_price], color=STYLE["orange"], zorder=6, s=120,
                   marker="X", label=f"Exit ₹{exit_price:.2f} ({exit_reason})")
        ax.axvline(exit_date, color=STYLE["orange"], linewidth=1, linestyle=":", alpha=0.7)

    ret = (vals[-1] - buy_price) / buy_price * 100
    color_ret = STYLE["green"] if ret >= 0 else STYLE["red"]
    ax.annotate(f"{ret:+.1f}%",
                xy=(dates[-1], vals[-1]),
                xytext=(10, 0), textcoords="offset points",
                fontsize=11, color=color_ret, fontweight="bold")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    fig.autofmt_xdate()
    ax.set_title(f"{symbol}  |  Buy: {buy_date}  |  Exit: {exit_reason}",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Price (₹)")
    ax.legend(labelcolor=STYLE["fg"], facecolor=STYLE["bg"],
              edgecolor=STYLE["grid"], fontsize=9)
    plt.tight_layout()

    out_dir = os.path.join(output_dir, "stock_charts")
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, f"{symbol}_chart.png"),
                dpi=110, bbox_inches="tight", facecolor=STYLE["bg"])
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="AlphaSwing Backtest v2 — With Exit Rules")
    parser.add_argument("--folder",      default="data",              help="Portfolio CSV folder")
    parser.add_argument("--output",      default="backtest_output_v2",help="Output folder")
    parser.add_argument("--stop_loss",   type=float, default=7.0,     help="Hard stop-loss %% (default: 7)")
    parser.add_argument("--trail_stop",  type=float, default=15.0,    help="Trailing stop %% from peak (default: 15)")
    parser.add_argument("--max_hold",    type=int,   default=25,      help="Max trading days to hold (default: 25)")
    parser.add_argument("--skip_stocks", action="store_true",         help="Skip individual stock charts (faster)")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print(f"\n{'═'*60}")
    print(f"  AlphaSwing Backtest v2")
    print(f"  Stop-Loss: -{args.stop_loss}%  |  Trail: -{args.trail_stop}%  |  Max Hold: {args.max_hold}d")
    print(f"{'═'*60}")

    print("\n🔍 Loading portfolio files...")
    portfolio_df = load_all_portfolios(args.folder)
    print(f"\n  Total rows: {len(portfolio_df)}")

    unique_tickers = portfolio_df["ticker"].unique().tolist()
    earliest_date  = portfolio_df["date"].min()
    prices = fetch_price_history(unique_tickers, start_date=earliest_date)

    print("\n[INFO] Running backtest with exit rules...")
    results_df = run_backtest(
        portfolio_df, prices,
        stop_loss_pct  = args.stop_loss,
        trail_stop_pct = args.trail_stop,
        max_hold_days  = args.max_hold
    )

    # Save CSV
    out_csv = os.path.join(args.output, "backtest_results_v2.csv")
    results_df.to_csv(out_csv, index=False)
    print(f"\n  ✅ Results saved: {out_csv}")

    print_summary(results_df, args.stop_loss, args.trail_stop, args.max_hold)

    print("\n[INFO] Generating charts...")
    chart_strategy_comparison(results_df, args.output)
    chart_cumulative_pnl(results_df, args.output)
    chart_exit_reasons(results_df, args.output)
    chart_return_distribution(results_df, args.output)
    chart_hitrate_by_date(results_df, args.output)
    chart_best_worst(results_df, args.output)
    chart_monthly_performance(results_df, args.output)

    if not args.skip_stocks:
        print("  → Individual stock charts...")
        for _, row in results_df.iterrows():
            chart_individual_stock(
                symbol      = row["symbol"],
                ticker      = row["ticker"],
                buy_date    = row["date"],
                buy_price   = row["buy_price"],
                exit_date   = row["exit_date"],
                exit_price  = row["exit_price"],
                exit_reason = row["exit_reason"],
                prices      = prices,
                output_dir  = args.output
            )
        print(f"  ✅ Stock charts saved in: {args.output}/stock_charts/")

    print(f"\n✅ Done! All outputs in: {args.output}/")


if __name__ == "__main__":
    main()