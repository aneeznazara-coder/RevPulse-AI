"""CLI training and evaluation script for RevPulse AI.

Run with:
    python3 -m src.train_and_eval
"""
from __future__ import annotations

from src.config import DB_PATH, METRICS_PATH
from src.data_generator import generate_database
from src.ml_engine import run_full_training_pipeline


def main(regenerate_db: bool = True) -> None:
    if regenerate_db or not DB_PATH.exists():
        summary = generate_database()
        print(f"[1/2] Generated CRM database: {summary['deals_total']} deals "
              f"({summary['deals_closed']} closed, {summary['deals_open']} open), "
              f"{summary['activities']} activities -> {summary['db_path']}")
    else:
        print(f"[1/2] Reusing existing CRM database: {DB_PATH}")

    metrics = run_full_training_pipeline()
    f_ens = metrics["forecast"]["ensemble_metrics"]
    r_ch = metrics["deal_risk"]["champion_scores"]
    anom = metrics["deal_risk"]["anomaly_summary"]

    print("\n[2/2] Model Evaluation Summary")
    print("  Revenue Forecasting (5-month chronological holdout):")
    for row in metrics["forecast"]["model_comparison"]:
        marker = " *" if row["role"] == "Champion" else "  "
        print(f"   {marker} {row['model']:<26} MAPE={row['mape_pct']:>5.2f}%  "
              f"RMSE=${row['rmse']:>9,.0f}  R2={row['r2']:>5.3f}")

    print("\n  Deal-Risk Classifier (stratified holdout + 5-fold CV):")
    for row in metrics["deal_risk"]["comparison"]:
        marker = " *" if row["model"] == metrics["deal_risk"]["champion_model"] else "  "
        print(f"   {marker} {row['model']:<22} AUC={row['roc_auc']:.3f}  "
              f"CV_AUC={row['cv_roc_auc']:.3f}  F1={row['f1']:.3f}  Brier={row['brier']:.3f}")

    print(f"\n  Pipeline Snapshot: {anom['high_risk_count']} high-risk deals "
          f"(${anom['high_risk_revenue']:,.0f} at risk), "
          f"{anom['flagged_anomalies']} anomalies flagged by IsolationForest.")
    print(f"  Metrics saved to {METRICS_PATH}")
    print(f"  Forecast Champion MAPE={f_ens['mape_pct']}% | Deal-Risk Champion ROC-AUC={r_ch['roc_auc']}")


if __name__ == "__main__":
    main()
