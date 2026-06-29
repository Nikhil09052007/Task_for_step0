# Trader Performance vs Market Sentiment

**Primetrade.ai — Data Science / Analytics Intern, Round-0 Assignment**
**Author:** Nikhil Pandey

---

## Overview

This project analyzes how Bitcoin market sentiment (Fear/Greed Index) relates to trader behavior
and performance on the Hyperliquid decentralized exchange. The analysis covers 211,224 trade
execution records merged with 2,644 daily sentiment labels to answer four analytical questions
and produce two actionable trading strategy recommendations.

---

## Project Structure

```
trader-sentiment-analysis/
│
├── data/
│   ├── fear_greed_index.csv        Bitcoin Fear/Greed Index (2,644 rows)
│   └── historical_data.csv         Hyperliquid trader executions (211,224 rows)
│
├── src/
│   ├── loader.py                   Dataset loading, timestamp parsing, validation
│   ├── features.py                 All feature engineering and metric derivation
│   ├── analysis.py                 Aggregation query functions (Q1 – Q4)
│   ├── charts.py                   Chart generation (6 PNGs, saved to outputs/)
│   └── pipeline.py                 CLI entry point — runs the entire workflow
│
├── notebooks/
│   └── analysis.ipynb              Full analysis notebook with narrative
│
├── dashboard/
│   └── dashboard.html              Self-contained HTML dashboard (open in browser)
│
├── outputs/
│   ├── charts/                     Generated chart PNGs (auto-created on run)
│   └── tables/                     Summary CSV (auto-created on run)
│
├── requirements.txt
└── README.md
```

---

## Datasets

### 1. Bitcoin Fear/Greed Index

- **File:** `data/fear_greed_index.csv`
- **Rows:** 2,644 | **Columns:** 4
- **Fields:** `timestamp` (Unix epoch), `value` (0–100), `classification`, `date`
- **Labels:** Extreme Fear, Fear, Neutral, Greed, Extreme Greed

### 2. Hyperliquid Historical Trader Data

- **File:** `data/historical_data.csv`
- **Rows:** 211,224 | **Columns:** 16
- **Key fields:** `Account`, `Coin`, `Size USD`, `Side`, `Timestamp IST`, `Closed PnL`, `Fee`
- **Note:** Leverage column not present. Position size USD used as an exposure proxy.

---

## Setup

### 1. Clone or download the repository

```bash
git clone https://github.com/Nikhil09052007/TRADER_SEMTIMENT_ANALYSIS.git
cd trader-sentiment-analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install pandas numpy matplotlib seaborn jupyter
```

### 3. Run the full pipeline (command line)

```bash
python src/pipeline.py
```

This runs the complete workflow in sequence: load → validate → engineer features → analyze → save tables → generate charts.
All outputs are written to `outputs/`.

### 4. Run the notebook

```bash
jupyter notebook notebooks/analysis.ipynb
```

Select **Kernel → Restart & Run All** to execute all cells.

### 5. Open the dashboard

Open `dashboard/dashboard.html` in any web browser. No server required — it is fully self-contained.
All charts are embedded as base64 images.

---

## Pipeline Overview

```
data/fear_greed_index.csv
data/historical_data.csv
        |
        v
src/loader.py
    load_fear_greed()       -- Unix epoch -> YYYY-MM-DD
    load_trader_data()      -- DD-MM-YYYY HH:MM -> YYYY-MM-DD
    validate()              -- shape, missing, duplicates
        |
        v
src/features.py
    build_daily_metrics()   -- aggregate to (date, Account)
    add_win_rate()          -- win_trades / num_trades
    add_long_short_ratio()  -- Buy / (Sell + 1), Laplace smoothed
    add_drawdown()          -- cum_pnl - rolling_max
    merge_sentiment()       -- left join on date
    assign_segments()       -- freq_segment, winner_segment (median split)
        |
        v
src/analysis.py
    performance_by_sentiment()   -- Q1: PnL, win rate, drawdown
    behavior_by_sentiment()      -- Q2: frequency, size, L/S ratio
    freq_segment_win_rate()      -- Insight 2
    winner_segment_pnl()         -- Insight 3
    summary_table()              -- master summary
        |
        v
src/charts.py                    -- 6 PNG charts saved to outputs/charts/
        |
        v
outputs/
    charts/01_performance_by_sentiment.png
    charts/02_behavior_by_sentiment.png
    charts/03_pnl_distribution.png
    charts/04_win_rate_freq_segment.png
    charts/05_pnl_winner_segment.png
    charts/06_summary_heatmap.png
    tables/summary_by_sentiment.csv
```

---

## Key Findings

| Finding                                              | Detail                                                                        |
| ---------------------------------------------------- | ----------------------------------------------------------------------------- |
| Fear days are not losing days                        | Avg PnL is positive even on Extreme Fear ($4,619), but drawdown is deepest    |
| Extreme Greed = highest win rate                     | 38.6% win rate vs 32.97% on Extreme Fear                                      |
| Greed brings the worst drawdowns                     | Avg drawdown of -$11,643 on Greed days — worse than Fear                     |
| Trade frequency drops as sentiment rises             | 133 trades/day on Extreme Fear vs 76 on Extreme Greed                         |
| Frequent traders outperform on every sentiment label | Higher frequency correlates with higher win rate across all regimes           |
| Consistent Winners are sentiment-resilient           | Maintain positive avg PnL even on Fear days; Inconsistent traders go negative |

---

## Strategy Recommendations

**Strategy 1 — Fear / Extreme Fear: Reduce position size, maintain frequency**

During Fear or Extreme Fear days, reduce individual position size by 30–40% while keeping
normal trade frequency. The average outcome is still positive but path risk (drawdown) is
elevated. Smaller positions limit the damage of losing trades without abandoning the strategy.

**Strategy 2 — Greed / Extreme Greed: Segment-specific**

Consistent Winners should increase long bias and modestly scale position size during Greed days
— this is when they produce their highest avg PnL. Inconsistent traders should keep sizing flat
or reduce it, as their drawdown peaks during Greed regimes due to overconfident entries.

---

## Limitations

- Leverage column not present in the dataset. Position size USD used as exposure proxy.
- Drawdown is a cumulative PnL-based proxy, not true peak-to-trough price drawdown.
- Long/short ratio uses +1 Laplace smoothing to handle zero-sell days.
- Data covers a specific date range. Results may differ across other market cycles.
- Segment thresholds use empirical medians from this dataset and are not universal.

