"""
features.py
-----------
All feature engineering: aggregation, metric derivation, sentiment merge,
and trader segmentation. Returns a single analysis-ready DataFrame.
"""

import pandas as pd
import numpy as np

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


def build_daily_metrics(df_trader: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate trade-level records to one row per (date, Account).

    Metrics:
        daily_pnl       - sum of Closed PnL
        num_trades      - trade count
        avg_trade_size  - mean position size USD
        win_trades      - count of trades with PnL > 0
    """
    daily = (
        df_trader.groupby(["date", "Account"])
        .agg(
            daily_pnl=("Closed PnL", "sum"),
            num_trades=("Closed PnL", "count"),
            avg_trade_size=("Size USD", "mean"),
            win_trades=("Closed PnL", lambda x: (x > 0).sum()),
        )
        .reset_index()
    )
    return daily


def add_win_rate(daily: pd.DataFrame) -> pd.DataFrame:
    daily["win_rate"] = daily["win_trades"] / daily["num_trades"]
    return daily


def add_long_short_ratio(df_trader: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """
    Long/short ratio per (date, Account) with +1 Laplace smoothing
    to handle days with zero sell-side trades.
    """
    ls = (
        df_trader.groupby(["date", "Account"])["Side"]
        .value_counts()
        .unstack(fill_value=0)
    )
    # Normalise column names — raw data may use 'BUY'/'SELL' or 'Buy'/'Sell'
    ls.columns = [c.capitalize() for c in ls.columns]
    ls["long_short_ratio"] = (ls.get("Buy", 0) + 1) / (ls.get("Sell", 0) + 1)
    daily = daily.merge(ls[["long_short_ratio"]], on=["date", "Account"], how="left")
    return daily


def add_drawdown(daily: pd.DataFrame) -> pd.DataFrame:
    """
    Cumulative PnL-based drawdown proxy per account.
    Requires chronological sort before cumsum/cummax.

    drawdown = cum_pnl - rolling_peak_cum_pnl
    """
    daily = daily.sort_values(["Account", "date"]).copy()
    daily["cum_pnl"]     = daily.groupby("Account")["daily_pnl"].cumsum()
    daily["rolling_max"] = daily.groupby("Account")["cum_pnl"].cummax()
    daily["drawdown"]    = daily["cum_pnl"] - daily["rolling_max"]
    return daily


def merge_sentiment(daily: pd.DataFrame, df_fg: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join daily metrics with Fear/Greed on 'date'.
    Renames value -> fg_score, classification -> sentiment.
    Applies ordered Categorical to sentiment for correct chart sorting.
    """
    merged = pd.merge(
        daily,
        df_fg[["date", "value", "classification"]],
        on="date",
        how="left",
    )
    merged.rename(
        columns={"value": "fg_score", "classification": "sentiment"}, inplace=True
    )
    merged["sentiment"] = pd.Categorical(
        merged["sentiment"], categories=SENTIMENT_ORDER, ordered=True
    )
    return merged


def assign_segments(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Two behavioral segments, both split at the empirical median.

    freq_segment:
        Frequent    - avg daily trades >= median
        Infrequent  - avg daily trades <  median

    winner_segment:
        Consistent Winner - avg daily PnL >= median
        Inconsistent      - avg daily PnL <  median
    """
    summary = (
        merged.groupby("Account")
        .agg(avg_trades=("num_trades", "mean"), avg_pnl=("daily_pnl", "mean"))
        .reset_index()
    )
    freq_med = summary["avg_trades"].median()
    pnl_med  = summary["avg_pnl"].median()

    summary["freq_segment"]   = np.where(summary["avg_trades"] >= freq_med, "Frequent",          "Infrequent")
    summary["winner_segment"] = np.where(summary["avg_pnl"]    >= pnl_med,  "Consistent Winner", "Inconsistent")

    merged = merged.merge(
        summary[["Account", "freq_segment", "winner_segment"]], on="Account", how="left"
    )
    return merged


def build(fg_path: str, trader_path: str):
    """
    Full pipeline: load -> validate -> engineer features -> merge -> segment.
    Returns (merged_df, validation_info_dict).
    """
    from loader import load_fear_greed, load_trader_data, validate

    df_fg     = load_fear_greed(fg_path)
    df_trader = load_trader_data(trader_path)

    info = {
        "fear_greed": validate(df_fg,     "Bitcoin Fear/Greed Index"),
        "trader":     validate(df_trader, "Hyperliquid Trader Data"),
    }

    daily  = build_daily_metrics(df_trader)
    daily  = add_win_rate(daily)
    daily  = add_long_short_ratio(df_trader, daily)
    daily  = add_drawdown(daily)

    merged = merge_sentiment(daily, df_fg)
    merged = assign_segments(merged)

    return merged, info
