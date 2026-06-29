"""
analysis.py
-----------
Pure aggregation functions. No plotting, no I/O.
Each function takes the merged DataFrame and returns a summary table.
"""

import pandas as pd

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


def _cat(df: pd.DataFrame) -> pd.DataFrame:
    df["sentiment"] = pd.Categorical(
        df["sentiment"], categories=SENTIMENT_ORDER, ordered=True
    )
    return df.sort_values("sentiment").reset_index(drop=True)


def performance_by_sentiment(merged: pd.DataFrame) -> pd.DataFrame:
    """Q1 — PnL, win rate, drawdown across sentiment labels."""
    t = (
        merged.groupby("sentiment", observed=True)
        .agg(
            avg_pnl=("daily_pnl", "mean"),
            avg_win_rate=("win_rate", "mean"),
            avg_num_trades=("num_trades", "mean"),
            avg_drawdown=("drawdown", "mean"),
            avg_loss_on_losing_days=("daily_pnl", lambda x: x[x < 0].mean()),
        )
        .reset_index()
    )
    return _cat(t)


def behavior_by_sentiment(merged: pd.DataFrame) -> pd.DataFrame:
    """Q2 — Trade frequency, position size, long/short ratio."""
    t = (
        merged.groupby("sentiment", observed=True)
        .agg(
            avg_trade_freq=("num_trades", "mean"),
            avg_position_size=("avg_trade_size", "mean"),
            avg_long_short_ratio=("long_short_ratio", "mean"),
        )
        .reset_index()
    )
    return _cat(t)


def freq_segment_win_rate(merged: pd.DataFrame) -> pd.DataFrame:
    """Insight 2 — Win rate by freq_segment x sentiment."""
    t = (
        merged.groupby(["freq_segment", "sentiment"], observed=True)
        .agg(avg_win_rate=("win_rate", "mean"))
        .reset_index()
    )
    t["sentiment"] = pd.Categorical(t["sentiment"], categories=SENTIMENT_ORDER, ordered=True)
    return t.sort_values(["freq_segment", "sentiment"])


def winner_segment_pnl(merged: pd.DataFrame) -> pd.DataFrame:
    """Insight 3 — Avg PnL by winner_segment x sentiment."""
    t = (
        merged.groupby(["winner_segment", "sentiment"], observed=True)
        .agg(avg_pnl=("daily_pnl", "mean"))
        .reset_index()
    )
    t["sentiment"] = pd.Categorical(t["sentiment"], categories=SENTIMENT_ORDER, ordered=True)
    return t.sort_values(["winner_segment", "sentiment"])


def summary_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Master summary combining all key metrics per sentiment label."""
    t = (
        merged.groupby("sentiment", observed=True)
        .agg(
            avg_pnl=("daily_pnl", "mean"),
            median_pnl=("daily_pnl", "median"),
            avg_win_rate=("win_rate", "mean"),
            avg_trades=("num_trades", "mean"),
            avg_drawdown=("drawdown", "mean"),
            avg_position_size=("avg_trade_size", "mean"),
            avg_long_short=("long_short_ratio", "mean"),
        )
        .reset_index()
    )
    t = _cat(t)
    t.columns = [
        "Sentiment", "Avg PnL (USD)", "Median PnL (USD)", "Avg Win Rate",
        "Avg Trades/Day", "Avg Drawdown (USD)", "Avg Position Size (USD)", "Avg L/S Ratio"
    ]
    return t
