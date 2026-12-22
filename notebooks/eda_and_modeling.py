"""Exploratory Data Analysis & Modeling Walkthrough for RevPulse AI.

Run with:
    python3 notebooks/eda_and_modeling.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DB_PATH


def main() -> None:
    conn = sqlite3.connect(str(DB_PATH))
    try:
        deals = pd.read_sql_query("SELECT * FROM deals", conn)
        preds = pd.read_sql_query("SELECT * FROM deal_predictions", conn)
        monthly = pd.read_sql_query("SELECT * FROM monthly_revenue WHERE is_future = 0", conn)
    finally:
        conn.close()

    closed = deals[deals["is_open"] == 0].copy()
    print("=== RevPulse AI — EDA Snapshot ===")
    print(f"Total deals: {len(deals)} | Closed: {len(closed)} | Open: {(deals['is_open'] == 1).sum()}")
    print(f"Overall historical win rate: {closed['is_won'].mean() * 100:.1f}%")
    print("\n--- Win Rate & Avg ACV by Segment ---")
    print(
        closed.groupby("segment")
        .agg(deals=("deal_id", "count"), win_rate=("is_won", "mean"), avg_amount=("amount", "mean"), avg_cycle=("sales_cycle_days", "mean"))
        .round({"win_rate": 3, "avg_amount": 0, "avg_cycle": 1})
    )

    print("\n--- Key Feature Correlations with Deal Won (is_won) ---")
    num_cols = [
        "stall_ratio", "days_since_last_activity", "exec_sponsor_engaged",
        "stakeholders_count", "discount_pct", "sentiment_score", "push_count",
        "activity_velocity", "account_health", "rep_skill_index",
    ]
    corrs = closed[num_cols].corrwith(closed["is_won"]).sort_values(ascending=False)
    for feat, val in corrs.items():
        print(f"  {feat:<26} r = {val:+.3f}")

    print("\n--- Open Pipeline Risk Tier Distribution ---")
    print(preds["risk_tier"].value_counts())

    print("\n--- Monthly Revenue Summary (Completed Months) ---")
    completed = monthly[monthly["is_partial_month"] == 0]
    print(f"Months: {len(completed)} | Min: ${completed['actual_revenue'].min():,.0f} | "
          f"Max: ${completed['actual_revenue'].max():,.0f} | Mean: ${completed['actual_revenue'].mean():,.0f}")


if __name__ == "__main__":
    main()
