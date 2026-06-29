"""
charts.py
---------
All chart generation. Saves PNGs to the output directory.
No display calls (plt.show) — charts are saved only, for reproducibility.

Chart catalogue:
    01_performance_by_sentiment.png  - Q1 three-panel: PnL, win rate, drawdown
    02_behavior_by_sentiment.png     - Q2 three-panel: freq, size, L/S ratio
    03_pnl_distribution.png          - Insight 1: Fear vs Greed PnL overlay
    04_win_rate_freq_segment.png     - Insight 2: freq segment x sentiment
    05_pnl_winner_segment.png        - Insight 3: winner segment x sentiment
    06_summary_heatmap.png           - Overview heatmap of all metrics
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import pandas as pd
import numpy as np

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
SENT_COLORS     = ["#8B0000", "#CC3333", "#888888", "#5B9E5B", "#1A5C1A"]

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({
    "axes.titlesize":   12,
    "axes.titleweight": "bold",
    "axes.labelsize":   10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "figure.dpi":       130,
    "axes.spines.top":  False,
    "axes.spines.right": False,
})


def _usd(x, _):
    return f"${x:,.0f}"


def _save(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Q1 — Performance by sentiment
# ---------------------------------------------------------------------------

def plot_performance(q1: pd.DataFrame, out_dir: str) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Part B  |  Q1: Trader Performance by Market Sentiment",
                 fontsize=13, fontweight="bold", y=1.02)

    sent = q1["sentiment"].tolist()

    # Panel 1 — Avg Daily PnL
    axes[0].bar(sent, q1["avg_pnl"], color=SENT_COLORS, edgecolor="none", width=0.6)
    axes[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_title("Avg Daily PnL")
    axes[0].set_ylabel("USD")
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(_usd))
    axes[0].tick_params(axis="x", rotation=35)

    # Panel 2 — Avg Win Rate
    axes[1].bar(sent, q1["avg_win_rate"], color=SENT_COLORS, edgecolor="none", width=0.6)
    axes[1].set_title("Avg Win Rate")
    axes[1].set_ylabel("Proportion (0 – 1)")
    axes[1].set_ylim(0, 0.55)
    for i, v in enumerate(q1["avg_win_rate"]):
        axes[1].text(i, v + 0.005, f"{v:.1%}", ha="center", fontsize=8)
    axes[1].tick_params(axis="x", rotation=35)

    # Panel 3 — Avg Drawdown
    axes[2].bar(sent, q1["avg_drawdown"], color=SENT_COLORS, edgecolor="none", width=0.6)
    axes[2].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[2].set_title("Avg Drawdown Proxy")
    axes[2].set_ylabel("USD")
    axes[2].yaxis.set_major_formatter(mtick.FuncFormatter(_usd))
    axes[2].tick_params(axis="x", rotation=35)

    plt.tight_layout()
    return _save(fig, out_dir, "01_performance_by_sentiment.png")


# ---------------------------------------------------------------------------
# Q2 — Behavior by sentiment
# ---------------------------------------------------------------------------

def plot_behavior(q2: pd.DataFrame, out_dir: str) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Part B  |  Q2: Trader Behavior by Market Sentiment",
                 fontsize=13, fontweight="bold", y=1.02)

    sent = q2["sentiment"].tolist()

    axes[0].bar(sent, q2["avg_trade_freq"], color=SENT_COLORS, edgecolor="none", width=0.6)
    axes[0].set_title("Avg Daily Trade Frequency")
    axes[0].set_ylabel("Trades per Day")
    axes[0].tick_params(axis="x", rotation=35)

    axes[1].bar(sent, q2["avg_position_size"], color=SENT_COLORS, edgecolor="none", width=0.6)
    axes[1].set_title("Avg Position Size")
    axes[1].set_ylabel("USD")
    axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(_usd))
    axes[1].tick_params(axis="x", rotation=35)

    axes[2].bar(sent, q2["avg_long_short_ratio"], color=SENT_COLORS, edgecolor="none", width=0.6)
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    axes[2].set_title("Long / Short Ratio")
    axes[2].set_ylabel("Ratio (> 1 = more longs)")
    axes[2].tick_params(axis="x", rotation=35)

    plt.tight_layout()
    return _save(fig, out_dir, "02_behavior_by_sentiment.png")


# ---------------------------------------------------------------------------
# Insight 1 — PnL distribution: Fear vs Greed
# ---------------------------------------------------------------------------

def plot_pnl_distribution(merged: pd.DataFrame, out_dir: str) -> str:
    fear_pnl  = merged[merged["sentiment"].isin(["Fear", "Extreme Fear"])]["daily_pnl"]
    greed_pnl = merged[merged["sentiment"].isin(["Greed", "Extreme Greed"])]["daily_pnl"]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(fear_pnl,  bins=60, alpha=0.60, color="#CC3333", label="Fear / Extreme Fear",  density=True)
    ax.hist(greed_pnl, bins=60, alpha=0.60, color="#1A5C1A", label="Greed / Extreme Greed", density=True)
    ax.axvline(0,               color="black",   linestyle="--", linewidth=1.0, label="Break-even")
    ax.axvline(fear_pnl.mean(), color="#CC3333", linestyle=":",  linewidth=1.5,
               label=f"Fear mean: ${fear_pnl.mean():,.0f}")
    ax.axvline(greed_pnl.mean(), color="#1A5C1A", linestyle=":", linewidth=1.5,
               label=f"Greed mean: ${greed_pnl.mean():,.0f}")

    ax.set_title("Insight 1 — Daily PnL Distribution: Fear Days vs Greed Days", pad=10)
    ax.set_xlabel("Daily PnL (USD)")
    ax.set_ylabel("Density")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_usd))
    ax.legend(fontsize=9)

    plt.tight_layout()
    return _save(fig, out_dir, "03_pnl_distribution.png")


# ---------------------------------------------------------------------------
# Insight 2 — Win rate by frequency segment
# ---------------------------------------------------------------------------

def plot_freq_segment_win_rate(seg: pd.DataFrame, out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=seg, x="sentiment", y="avg_win_rate", hue="freq_segment",
        order=SENTIMENT_ORDER, ax=ax,
        palette={"Frequent": "#1A5C1A", "Infrequent": "#CC3333"},
    )

    ax.set_title("Insight 2 — Win Rate: Frequent vs Infrequent Traders by Sentiment", pad=10)
    ax.set_xlabel("Market Sentiment")
    ax.set_ylabel("Avg Win Rate")
    ax.set_ylim(0, 0.65)
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Frequency Segment", fontsize=9)

    plt.tight_layout()
    return _save(fig, out_dir, "04_win_rate_freq_segment.png")


# ---------------------------------------------------------------------------
# Insight 3 — Avg PnL by winner segment
# ---------------------------------------------------------------------------

def plot_winner_segment_pnl(seg: pd.DataFrame, out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=seg, x="sentiment", y="avg_pnl", hue="winner_segment",
        order=SENTIMENT_ORDER, ax=ax,
        palette={"Consistent Winner": "#1A5C1A", "Inconsistent": "#CC3333"},
    )

    ax.axhline(0, color="black", linewidth=0.9, linestyle="--")
    ax.set_title("Insight 3 — Avg Daily PnL: Consistent Winners vs Inconsistent by Sentiment", pad=10)
    ax.set_xlabel("Market Sentiment")
    ax.set_ylabel("Avg Daily PnL (USD)")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_usd))
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Trader Segment", fontsize=9)

    plt.tight_layout()
    return _save(fig, out_dir, "05_pnl_winner_segment.png")


# ---------------------------------------------------------------------------
# Bonus — Summary heatmap
# ---------------------------------------------------------------------------

def plot_summary_heatmap(summary: pd.DataFrame, out_dir: str) -> str:
    """
    Normalised heatmap of all key metrics across sentiment labels.
    Each column is z-score normalised independently so patterns are visible.
    """
    num_cols = ["Avg PnL (USD)", "Avg Win Rate", "Avg Trades/Day",
                "Avg Drawdown (USD)", "Avg Position Size (USD)", "Avg L/S Ratio"]

    hm = summary.set_index("Sentiment")[num_cols].copy()
    hm = (hm - hm.mean()) / hm.std()   # z-score normalise per column

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.heatmap(
        hm, ax=ax, cmap="RdYlGn", center=0,
        annot=summary.set_index("Sentiment")[num_cols].round(2),
        fmt=".2f", linewidths=0.5, cbar_kws={"label": "Z-score"},
        annot_kws={"size": 8},
    )
    ax.set_title("Summary Heatmap — All Metrics by Sentiment (values = raw, colour = z-score)", pad=10)
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    return _save(fig, out_dir, "06_summary_heatmap.png")


def generate_all(merged, q1, q2, seg_freq, seg_winner, summary, out_dir: str):
    paths = []
    paths.append(plot_performance(q1,         out_dir))
    paths.append(plot_behavior(q2,            out_dir))
    paths.append(plot_pnl_distribution(merged, out_dir))
    paths.append(plot_freq_segment_win_rate(seg_freq,   out_dir))
    paths.append(plot_winner_segment_pnl(seg_winner,    out_dir))
    paths.append(plot_summary_heatmap(summary,           out_dir))
    for p in paths:
        print(f"  Saved: {p}")
    return paths
