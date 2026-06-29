"""
pipeline.py
-----------
Entry point for running the entire analysis from the command line.

Usage:
    cd trader-sentiment-analysis/
    python src/pipeline.py

Outputs:
    outputs/charts/   - all 6 chart PNGs
    outputs/tables/   - summary CSV
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from loader   import load_fear_greed, load_trader_data, validate
from features import (
    build_daily_metrics, add_win_rate, add_long_short_ratio,
    add_drawdown, merge_sentiment, assign_segments,
)
from analysis import (
    performance_by_sentiment, behavior_by_sentiment,
    freq_segment_win_rate, winner_segment_pnl, summary_table,
)
from charts import generate_all


BASE   = os.path.join(os.path.dirname(__file__), "..")
DATA   = os.path.join(BASE, "data")
OUTPUT = os.path.join(BASE, "outputs")
CHARTS = os.path.join(OUTPUT, "charts")
TABLES = os.path.join(OUTPUT, "tables")


def run():
    print("=" * 60)
    print("  Trader Performance vs Market Sentiment")
    print("  Primetrade.ai — Data Science Intern Round-0")
    print("=" * 60)

    # ── 1. Load
    print("\n[1/5] Loading datasets...")
    df_fg     = load_fear_greed(os.path.join(DATA, "fear_greed_index.csv"))
    df_trader = load_trader_data(os.path.join(DATA, "historical_data.csv"))
    validate(df_fg,     "Bitcoin Fear/Greed Index")
    validate(df_trader, "Hyperliquid Trader Data")

    # ── 2. Feature engineering
    print("\n[2/5] Engineering features...")
    daily  = build_daily_metrics(df_trader)
    daily  = add_win_rate(daily)
    daily  = add_long_short_ratio(df_trader, daily)
    daily  = add_drawdown(daily)
    merged = merge_sentiment(daily, df_fg)
    merged = assign_segments(merged)
    print(f"  Merged DataFrame: {merged.shape[0]:,} rows x {merged.shape[1]} cols")

    # ── 3. Analysis
    print("\n[3/5] Running analysis...")
    q1          = performance_by_sentiment(merged)
    q2          = behavior_by_sentiment(merged)
    seg_freq    = freq_segment_win_rate(merged)
    seg_winner  = winner_segment_pnl(merged)
    summary     = summary_table(merged)

    # ── 4. Save tables
    print("\n[4/5] Saving summary table...")
    os.makedirs(TABLES, exist_ok=True)
    tbl_path = os.path.join(TABLES, "summary_by_sentiment.csv")
    summary.to_csv(tbl_path, index=False)
    print(f"  Saved: {tbl_path}")
    print(f"\n{summary.to_string(index=False)}")

    # ── 5. Generate charts
    print("\n[5/5] Generating charts...")
    generate_all(merged, q1, q2, seg_freq, seg_winner, summary, CHARTS)

    print("\n" + "=" * 60)
    print("  Pipeline complete.")
    print(f"  Charts : {CHARTS}")
    print(f"  Tables : {TABLES}")
    print("=" * 60)

    return merged, q1, q2, seg_freq, seg_winner, summary


if __name__ == "__main__":
    run()
