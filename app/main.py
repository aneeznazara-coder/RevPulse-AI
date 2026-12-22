"""FastAPI server for RevPulse AI — Revenue Forecasting & Deal-Risk Intelligence."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import AskCRMRequest, WhatIfRequest
from src.config import (
    AS_OF_DATE,
    CURRENT_QUARTER_LABEL,
    DB_PATH,
    FORECAST_MODEL_PATH,
    METRICS_PATH,
)
from src.text_to_sql import SUGGESTED_QUESTIONS, answer_question
from src.train_and_eval import main as train_main

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="RevPulse AI API",
    description="Revenue Forecasting, Deal-Risk Intelligence, Anomaly Detection & Safe Text-to-SQL",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_artifacts() -> None:
    if not DB_PATH.exists() or not METRICS_PATH.exists() or not FORECAST_MODEL_PATH.exists():
        train_main(regenerate_db=not DB_PATH.exists())


def _connect() -> sqlite3.Connection:
    _ensure_artifacts()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _load_metrics() -> dict[str, Any]:
    _ensure_artifacts()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _load_forecast_bundle() -> dict[str, Any]:
    _ensure_artifacts()
    return joblib.load(FORECAST_MODEL_PATH)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    _ensure_artifacts()
    return {"status": "ok", "as_of_date": AS_OF_DATE.isoformat(), "quarter": CURRENT_QUARTER_LABEL}


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    metrics = _load_metrics()
    forecast_bundle = _load_forecast_bundle()
    conn = _connect()
    try:
        # Q4 2026 actual booked revenue (Oct + Nov completed + Dec MTD)
        q4_row = conn.execute(
            """SELECT SUM(actual_revenue) AS booked, SUM(quota_target) AS quota
               FROM monthly_revenue WHERE quarter = ?""",
            (CURRENT_QUARTER_LABEL,),
        ).fetchone()
        q4_booked = float(q4_row["booked"] or 0.0)
        q4_quota = float(q4_row["quota"] or 0.0)

        # Dec 2026 full-month AI forecast replaces Dec partial MTD
        dec_row = conn.execute(
            "SELECT actual_revenue FROM monthly_revenue WHERE month = '2026-12'"
        ).fetchone()
        dec_mtd = float(dec_row["actual_revenue"] or 0.0)
        dec_fc = next((r["forecast_ensemble"] for r in forecast_bundle["forecast_rows"] if r["month"] == "2026-12"), dec_mtd)
        q4_ai_forecast = round(q4_booked - dec_mtd + float(dec_fc), 2)

        # Prior-year Q4 2025 comparison
        q4_prev_row = conn.execute(
            "SELECT SUM(actual_revenue) AS rev FROM monthly_revenue WHERE quarter = 'Q4 2025'"
        ).fetchone()
        q4_prev_rev = float(q4_prev_row["rev"] or 1.0)
        yoy_growth_pct = round(((q4_ai_forecast - q4_prev_rev) / q4_prev_rev) * 100.0, 1)

        # Open pipeline KPIs joined with AI predictions
        pipe_row = conn.execute(
            """SELECT COUNT(*) AS open_deals,
                      SUM(d.amount) AS total_pipeline,
                      SUM(p.weighted_amount) AS weighted_pipeline,
                      SUM(CASE WHEN p.risk_tier = 'High' THEN d.amount ELSE 0 END) AS high_risk_rev,
                      SUM(CASE WHEN p.risk_tier = 'High' THEN 1 ELSE 0 END) AS high_risk_count,
                      SUM(CASE WHEN p.is_anomaly = 1 THEN 1 ELSE 0 END) AS anomaly_count,
                      AVG(p.ai_win_probability) AS avg_win_prob
               FROM deals d
               JOIN deal_predictions p ON d.deal_id = p.deal_id
               WHERE d.is_open = 1"""
        ).fetchone()

        # Stage funnel
        stage_rows = conn.execute(
            """SELECT d.stage,
                      COUNT(*) AS deal_count,
                      ROUND(SUM(d.amount), 2) AS total_amount,
                      ROUND(SUM(p.weighted_amount), 2) AS weighted_amount,
                      ROUND(AVG(d.days_in_stage), 1) AS avg_days,
                      ROUND(AVG(p.risk_score), 1) AS avg_risk
               FROM deals d
               JOIN deal_predictions p ON d.deal_id = p.deal_id
               WHERE d.is_open = 1
               GROUP BY d.stage
               ORDER BY CASE d.stage
                   WHEN 'Prospecting' THEN 1
                   WHEN 'Discovery' THEN 2
                   WHEN 'Proposal' THEN 3
                   WHEN 'Negotiation' THEN 4
               END"""
        ).fetchall()

        # Segment summary
        seg_rows = conn.execute(
            """SELECT d.segment,
                      COUNT(*) AS deal_count,
                      ROUND(SUM(d.amount), 2) AS total_amount,
                      ROUND(SUM(p.weighted_amount), 2) AS weighted_amount,
                      ROUND(SUM(CASE WHEN p.risk_tier = 'High' THEN d.amount ELSE 0 END), 2) AS high_risk_amount
               FROM deals d
               JOIN deal_predictions p ON d.deal_id = p.deal_id
               WHERE d.is_open = 1
               GROUP BY d.segment
               ORDER BY total_amount DESC"""
        ).fetchall()

        # Region summary
        reg_rows = conn.execute(
            """SELECT region,
                      COUNT(*) AS closed_deals,
                      ROUND(100.0 * AVG(is_won), 1) AS win_rate_pct,
                      ROUND(SUM(CASE WHEN is_won = 1 THEN amount ELSE 0 END), 2) AS won_revenue
               FROM deals
               WHERE is_open = 0
               GROUP BY region
               ORDER BY won_revenue DESC"""
        ).fetchall()

        # Top 5 urgent at-risk deals for overview spotlight
        alert_rows = conn.execute(
            """SELECT d.deal_id, d.account_name, d.segment, d.stage, d.close_date,
                      d.amount, p.risk_score, p.risk_tier, p.ai_win_probability,
                      p.is_anomaly, p.top_risk_factor, d.rep_name
               FROM deals d
               JOIN deal_predictions p ON d.deal_id = p.deal_id
               WHERE d.is_open = 1 AND p.risk_tier = 'High'
               ORDER BY d.amount DESC, p.risk_score DESC
               LIMIT 5"""
        ).fetchall()

        # Next-quarter H1 2027 forecast sum
        h1_2027_fc = sum(
            float(r["forecast_ensemble"]) for r in forecast_bundle["forecast_rows"] if r["month"].startswith("2027-")
        )
        h1_2027_quota = sum(
            float(r["quota_target"]) for r in forecast_bundle["forecast_rows"] if r["month"].startswith("2027-")
        )

        # Data counts
        totals = conn.execute(
            "SELECT COUNT(*) AS total_deals, SUM(CASE WHEN is_open = 0 THEN 1 ELSE 0 END) AS closed_deals FROM deals"
        ).fetchone()
    finally:
        conn.close()

    return {
        "as_of_date": AS_OF_DATE.isoformat(),
        "quarter_label": CURRENT_QUARTER_LABEL,
        "kpis": {
            "q4_booked_mtd": round(q4_booked, 2),
            "q4_quota": round(q4_quota, 2),
            "q4_ai_forecast": q4_ai_forecast,
            "q4_attainment_pct": round((q4_ai_forecast / max(q4_quota, 1.0)) * 100.0, 1),
            "q4_gap": round(q4_ai_forecast - q4_quota, 2),
            "yoy_growth_pct": yoy_growth_pct,
            "open_deals": int(pipe_row["open_deals"] or 0),
            "total_pipeline": round(float(pipe_row["total_pipeline"] or 0.0), 2),
            "weighted_pipeline": round(float(pipe_row["weighted_pipeline"] or 0.0), 2),
            "high_risk_revenue": round(float(pipe_row["high_risk_rev"] or 0.0), 2),
            "high_risk_count": int(pipe_row["high_risk_count"] or 0),
            "anomaly_count": int(pipe_row["anomaly_count"] or 0),
            "avg_win_prob_pct": round(float(pipe_row["avg_win_prob"] or 0.0) * 100.0, 1),
            "h1_2027_forecast": round(h1_2027_fc, 2),
            "h1_2027_quota": round(h1_2027_quota, 2),
            "total_deals_dataset": int(totals["total_deals"] or 0),
            "closed_deals_dataset": int(totals["closed_deals"] or 0),
        },
        "model_highlights": {
            "forecast_model": metrics["forecast"]["champion_model"],
            "forecast_mape_pct": metrics["forecast"]["ensemble_metrics"]["mape_pct"],
            "forecast_rmse": metrics["forecast"]["ensemble_metrics"]["rmse"],
            "forecast_r2": metrics["forecast"]["ensemble_metrics"]["r2"],
            "baseline_rmse": metrics["forecast"]["model_comparison"][0]["rmse"],
            "risk_model": metrics["deal_risk"]["champion_model"],
            "risk_roc_auc": metrics["deal_risk"]["champion_scores"]["roc_auc"],
            "risk_cv_auc": metrics["deal_risk"]["champion_scores"]["cv_roc_auc"],
            "risk_f1": metrics["deal_risk"]["champion_scores"]["f1"],
        },
        "timeline": forecast_bundle["timeline"],
        "stage_funnel": [dict(r) for r in stage_rows],
        "segment_breakdown": [dict(r) for r in seg_rows],
        "region_performance": [dict(r) for r in reg_rows],
        "top_risk_alerts": [dict(r) for r in alert_rows],
    }


@app.get("/api/deals")
def list_deals(
    segment: str | None = Query(None),
    region: str | None = Query(None),
    stage: str | None = Query(None),
    risk_tier: str | None = Query(None),
    quarter: str | None = Query(None),
    anomaly_only: bool = Query(False),
    search: str | None = Query(None),
    sort_by: str = Query("risk_score"),
    sort_dir: str = Query("desc"),
    limit: int = Query(150, ge=1, le=250),
) -> dict[str, Any]:
    allowed_sort = {
        "risk_score": "p.risk_score",
        "amount": "d.amount",
        "win_prob": "p.ai_win_probability",
        "days_in_stage": "d.days_in_stage",
        "days_dark": "d.days_since_last_activity",
        "anomaly_score": "p.anomaly_score",
        "close_date": "d.close_date",
        "discount_pct": "d.discount_pct",
    }
    order_col = allowed_sort.get(sort_by, "p.risk_score")
    direction = "ASC" if sort_dir.lower() == "asc" else "DESC"

    clauses = ["d.is_open = 1"]
    params: list[Any] = []
    if segment and segment != "All":
        clauses.append("d.segment = ?")
        params.append(segment)
    if region and region != "All":
        clauses.append("d.region = ?")
        params.append(region)
    if stage and stage != "All":
        clauses.append("d.stage = ?")
        params.append(stage)
    if risk_tier and risk_tier != "All":
        clauses.append("p.risk_tier = ?")
        params.append(risk_tier)
    if quarter and quarter != "All":
        clauses.append("d.close_quarter = ?")
        params.append(quarter)
    if anomaly_only:
        clauses.append("p.is_anomaly = 1")
    if search and search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(d.account_name LIKE ? OR d.deal_name LIKE ? OR d.rep_name LIKE ? OR d.deal_id LIKE ?)")
        params.extend([like, like, like, like])

    where = " AND ".join(clauses)
    conn = _connect()
    try:
        rows = conn.execute(
            f"""SELECT d.deal_id, d.deal_name, d.account_name, d.rep_name, d.segment,
                       d.region, d.industry, d.product_line, d.stage, d.competitor,
                       d.amount, d.discount_pct, d.close_date, d.close_quarter,
                       d.days_in_stage, d.stall_ratio, d.days_since_last_activity,
                       d.stakeholders_count, d.exec_sponsor_engaged, d.push_count,
                       d.sentiment_score,
                       p.ai_win_probability, p.weighted_amount, p.risk_score,
                       p.risk_tier, p.anomaly_score, p.is_anomaly, p.anomaly_reason,
                       p.top_risk_factor
                FROM deals d
                JOIN deal_predictions p ON d.deal_id = p.deal_id
                WHERE {where}
                ORDER BY {order_col} {direction}, d.amount DESC
                LIMIT ?""",
            (*params, limit),
        ).fetchall()

        summary_row = conn.execute(
            f"""SELECT COUNT(*) AS count,
                       SUM(d.amount) AS total_amount,
                       SUM(p.weighted_amount) AS weighted_amount,
                       SUM(CASE WHEN p.risk_tier = 'High' THEN d.amount ELSE 0 END) AS high_risk_amount,
                       SUM(CASE WHEN p.is_anomaly = 1 THEN 1 ELSE 0 END) AS anomaly_count
                FROM deals d
                JOIN deal_predictions p ON d.deal_id = p.deal_id
                WHERE {where}""",
            params,
        ).fetchone()
    finally:
        conn.close()

    return {
        "deals": [dict(r) for r in rows],
        "summary": {
            "count": int(summary_row["count"] or 0),
            "total_amount": round(float(summary_row["total_amount"] or 0.0), 2),
            "weighted_amount": round(float(summary_row["weighted_amount"] or 0.0), 2),
            "high_risk_amount": round(float(summary_row["high_risk_amount"] or 0.0), 2),
            "anomaly_count": int(summary_row["anomaly_count"] or 0),
        },
    }


@app.get("/api/deals/{deal_id}")
def get_deal_detail(deal_id: str) -> dict[str, Any]:
    conn = _connect()
    try:
        row = conn.execute(
            """SELECT d.*, a.employees, a.existing_arr,
                      r.title AS rep_title, r.quarterly_quota AS rep_quota,
                      p.ai_win_probability, p.weighted_amount, p.risk_score,
                      p.risk_tier, p.anomaly_score, p.is_anomaly, p.anomaly_reason,
                      p.top_risk_factor, p.factors_json, p.recommended_action, p.email_draft
               FROM deals d
               LEFT JOIN deal_predictions p ON d.deal_id = p.deal_id
               LEFT JOIN accounts a ON d.account_id = a.account_id
               LEFT JOIN reps r ON d.rep_id = r.rep_id
               WHERE d.deal_id = ?""",
            (deal_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Deal {deal_id} not found")

        activities = conn.execute(
            """SELECT activity_id, activity_type, activity_date, sentiment, duration_min, summary
               FROM crm_activities
               WHERE deal_id = ?
               ORDER BY activity_date DESC
               LIMIT 12""",
            (deal_id,),
        ).fetchall()
    finally:
        conn.close()

    deal_dict = dict(row)
    factors = json.loads(deal_dict.pop("factors_json", None) or "[]")
    return {
        "deal": deal_dict,
        "risk_factors": factors,
        "activities": [dict(a) for a in activities],
    }


@app.get("/api/ask/suggestions")
def get_ask_suggestions() -> dict[str, list[str]]:
    return {"suggestions": SUGGESTED_QUESTIONS}


@app.post("/api/ask")
def ask_crm(payload: AskCRMRequest) -> dict[str, Any]:
    _ensure_artifacts()
    try:
        return answer_question(payload.question, db_path=DB_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/simulate")
def simulate_forecast(payload: WhatIfRequest) -> dict[str, Any]:
    """Compute live What-If scenario projection across open pipeline and Q4/Q1 forecast."""
    forecast_bundle = _load_forecast_bundle()
    conn = _connect()
    try:
        q4_row = conn.execute(
            "SELECT SUM(actual_revenue) AS booked, SUM(quota_target) AS quota FROM monthly_revenue WHERE quarter = ?",
            (CURRENT_QUARTER_LABEL,),
        ).fetchone()
        q4_booked = float(q4_row["booked"] or 0.0)
        q4_quota = float(q4_row["quota"] or 0.0)

        dec_row = conn.execute("SELECT actual_revenue FROM monthly_revenue WHERE month = '2026-12'").fetchone()
        dec_mtd = float(dec_row["actual_revenue"] or 0.0)
        dec_fc = next(
            (r["forecast_ensemble"] for r in forecast_bundle["forecast_rows"] if r["month"] == "2026-12"),
            dec_mtd,
        )
        baseline_q4_forecast = q4_booked - dec_mtd + float(dec_fc)

        open_rows = conn.execute(
            """SELECT d.segment, d.amount, d.close_quarter, p.ai_win_probability, p.risk_tier
               FROM deals d
               JOIN deal_predictions p ON d.deal_id = p.deal_id
               WHERE d.is_open = 1"""
        ).fetchall()
    finally:
        conn.close()

    win_delta = payload.win_rate_delta_pct / 100.0
    size_mult = 1.0 + (payload.deal_size_delta_pct / 100.0)
    # Faster cycle time pulls a modest slice of early-next-quarter pipeline into current quarter
    pull_in_rate = (payload.cycle_reduction_pct / 100.0) * 0.28
    recovery_rate = payload.at_risk_recovery_pct / 100.0

    baseline_weighted = 0.0
    sim_weighted = 0.0
    q4_pull_in = 0.0
    q4_risk_recovered = 0.0
    segment_deltas: dict[str, dict[str, float]] = {}

    for r in open_rows:
        seg = str(r["segment"])
        amt = float(r["amount"])
        p_base = float(r["ai_win_probability"])
        tier = str(r["risk_tier"])
        cq = str(r["close_quarter"])

        b_val = amt * p_base
        p_adj = max(0.03, min(0.97, p_base + win_delta))
        s_val = amt * size_mult * p_adj

        if tier == "High":
            recovered = amt * size_mult * max(0.0, 0.58 - p_adj) * recovery_rate
            s_val += recovered
            if cq == CURRENT_QUARTER_LABEL:
                q4_risk_recovered += recovered
        if cq == "Q1 2027":
            q4_pull_in += (s_val * pull_in_rate)

        baseline_weighted += b_val
        sim_weighted += s_val

        bucket = segment_deltas.setdefault(seg, {"segment": seg, "baseline": 0.0, "simulated": 0.0})
        bucket["baseline"] += b_val
        bucket["simulated"] += s_val

    # Share of total uplift impacting current quarter close window
    q4_win_size_uplift = (sim_weighted - baseline_weighted) * 0.24
    simulated_q4_forecast = max(q4_booked, baseline_q4_forecast + q4_win_size_uplift + q4_pull_in + (q4_risk_recovered * 0.5))
    q4_delta = simulated_q4_forecast - baseline_q4_forecast

    return {
        "quarter_label": CURRENT_QUARTER_LABEL,
        "q4_quota": round(q4_quota, 2),
        "baseline_q4_forecast": round(baseline_q4_forecast, 2),
        "simulated_q4_forecast": round(simulated_q4_forecast, 2),
        "q4_delta": round(q4_delta, 2),
        "baseline_attainment_pct": round((baseline_q4_forecast / max(q4_quota, 1.0)) * 100.0, 1),
        "simulated_attainment_pct": round((simulated_q4_forecast / max(q4_quota, 1.0)) * 100.0, 1),
        "baseline_pipeline_weighted": round(baseline_weighted, 2),
        "simulated_pipeline_weighted": round(sim_weighted, 2),
        "pipeline_delta": round(sim_weighted - baseline_weighted, 2),
        "breakdown_drivers": {
            "win_and_size_uplift": round(q4_win_size_uplift, 2),
            "velocity_pull_in": round(q4_pull_in, 2),
            "at_risk_recovery": round(q4_risk_recovered * 0.5, 2),
        },
        "by_segment": [
            {
                "segment": v["segment"],
                "baseline": round(v["baseline"], 2),
                "simulated": round(v["simulated"], 2),
                "delta": round(v["simulated"] - v["baseline"], 2),
            }
            for v in sorted(segment_deltas.values(), key=lambda x: x["baseline"], reverse=True)
        ],
    }


@app.get("/api/ml-lab")
def get_ml_lab() -> dict[str, Any]:
    metrics = _load_metrics()
    conn = _connect()
    try:
        anomaly_rows = conn.execute(
            """SELECT d.deal_id, d.account_name, d.segment, d.stage, d.amount,
                      d.discount_pct, d.stall_ratio, d.days_since_last_activity,
                      p.anomaly_score, p.risk_score, p.anomaly_reason
               FROM deals d
               JOIN deal_predictions p ON d.deal_id = p.deal_id
               WHERE d.is_open = 1 AND p.is_anomaly = 1
               ORDER BY p.anomaly_score DESC
               LIMIT 10"""
        ).fetchall()

        table_counts = {}
        for tbl in ("reps", "accounts", "deals", "crm_activities", "monthly_revenue", "deal_predictions"):
            table_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

        # Histogram of risk scores (5 buckets)
        hist_rows = conn.execute(
            """SELECT CASE
                   WHEN risk_score < 20 THEN '0–19'
                   WHEN risk_score < 40 THEN '20–39'
                   WHEN risk_score < 60 THEN '40–59'
                   WHEN risk_score < 80 THEN '60–79'
                   ELSE '80–100'
               END AS bucket,
               COUNT(*) AS count
               FROM deal_predictions
               GROUP BY bucket
               ORDER BY bucket"""
        ).fetchall()
    finally:
        conn.close()

    return {
        "metrics": metrics,
        "top_anomalies": [dict(r) for r in anomaly_rows],
        "risk_histogram": [dict(r) for r in hist_rows],
        "schema_counts": table_counts,
        "schema_tables": [
            {"name": "deals", "rows": table_counts["deals"], "pk": "deal_id", "purpose": "Historical closed & active open B2B opportunities"},
            {"name": "deal_predictions", "rows": table_counts["deal_predictions"], "pk": "deal_id", "purpose": "ML win probabilities, risk tiers & anomaly scores"},
            {"name": "crm_activities", "rows": table_counts["crm_activities"], "pk": "activity_id", "purpose": "Calls, demos, exec briefings & sentiment logs"},
            {"name": "monthly_revenue", "rows": table_counts["monthly_revenue"], "pk": "month", "purpose": "24M historical actuals + 6M forward quota targets"},
            {"name": "accounts", "rows": table_counts["accounts"], "pk": "account_id", "purpose": "Firmographics, segments & account health"},
            {"name": "reps", "rows": table_counts["reps"], "pk": "rep_id", "purpose": "Sales reps, regions, tenure & quarterly quotas"},
        ],
    }


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
