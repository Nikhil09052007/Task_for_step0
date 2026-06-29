"""
loader.py
---------
Loads and validates the two raw datasets. Timestamp normalization to
YYYY-MM-DD is handled here so downstream code never touches raw formats.
"""

import pandas as pd


SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]


def load_fear_greed(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.strftime("%Y-%m-%d")
    return df


def load_trader_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(
        df["Timestamp IST"], format="%d-%m-%Y %H:%M"
    ).dt.strftime("%Y-%m-%d")
    return df


def validate(df: pd.DataFrame, label: str) -> dict:
    """
    Returns a dict with shape, missing count, duplicate count.
    Also prints a one-line quality summary.
    """
    info = {
        "label":      label,
        "rows":       df.shape[0],
        "cols":       df.shape[1],
        "missing":    int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "columns":    df.columns.tolist(),
    }
    status = "CLEAN" if info["missing"] == 0 and info["duplicates"] == 0 else "ISSUES FOUND"
    print(
        f"[{status}] {label}: {info['rows']:,} rows x {info['cols']} cols "
        f"| missing={info['missing']} | duplicates={info['duplicates']}"
    )
    return info
