"""RevPulse AI — Automated Test Suite.

Covers:
  - Relational SQLite CRM database integrity & predictions table
  - ML metrics sanity checks (holdout evaluation present, AUC > 0.78)
  - Read-only Text-to-SQL guardrail security tests (SELECT allowed, DDL/DML blocked)
  - FastAPI endpoint contracts (/health, /overview, /deals, /deals/{id}, /ask, /simulate, /ml-lab)
"""
from __future__ import annotations

import sqlite3
from fastapi.testclient import TestClient

from app.main import app
from src.config import DB_PATH
from src.text_to_sql import UnsafeSQLError, answer_question, validate_safe_sql

client = TestClient(app)


def test_database_tables_and_integrity() -> None:
    assert DB_PATH.exists()
    conn = sqlite3.connect(str(DB_PATH))
    try:
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        expected = {"reps", "accounts", "deals", "crm_activities", "monthly_revenue", "deal_predictions"}
        assert expected.issubset(tables)

        open_count = conn.execute("SELECT COUNT(*) FROM deals WHERE is_open = 1").fetchone()[0]
        pred_count = conn.execute("SELECT COUNT(*) FROM deal_predictions").fetchone()[0]
        assert open_count > 150
        assert pred_count == open_count
    finally:
        conn.close()


def test_health_and_overview_endpoints() -> None:
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    body = ov.json()
    assert body["kpis"]["q4_ai_forecast"] > 0
    assert body["kpis"]["total_pipeline"] > 0
    assert len(body["timeline"]) >= 24
    assert body["model_highlights"]["risk_roc_auc"] >= 0.78
    assert body["model_highlights"]["forecast_rmse"] < body["model_highlights"]["baseline_rmse"]


def test_deals_filter_and_detail_drawer() -> None:
    res = client.get("/api/deals?segment=Enterprise&risk_tier=High&sort_by=amount")
    assert res.status_code == 200
    deals = res.json()["deals"]
    assert len(deals) > 0
    assert all(d["segment"] == "Enterprise" and d["risk_tier"] == "High" for d in deals)

    deal_id = deals[0]["deal_id"]
    detail = client.get(f"/api/deals/{deal_id}")
    assert detail.status_code == 200
    d_body = detail.json()
    assert d_body["deal"]["deal_id"] == deal_id
    assert len(d_body["risk_factors"]) >= 1
    assert "Subject:" in d_body["deal"]["email_draft"]
    assert len(d_body["activities"]) >= 1


def test_text_to_sql_valid_queries() -> None:
    flagship = answer_question("Which enterprise deals are at risk in Q4 2026?")
    assert flagship["blocked"] is False
    assert "d.segment = 'Enterprise'" in flagship["sql"]
    assert "p.risk_tier = 'High'" in flagship["sql"]
    assert "d.close_quarter = 'Q4 2026'" in flagship["sql"]
    assert flagship["row_count"] >= 1

    prompts = [
        "Show open pipeline value by stage",
        "Top 5 sales reps by win rate",
        "Show flagged anomaly deals",
        "Which stalled deals have not been touched in 14+ days?",
        "Monthly actual revenue vs quota target for 2026",
    ]
    for q in prompts:
        out = answer_question(q)
        assert out["blocked"] is False
        assert out["row_count"] >= 1
        assert out["sql"].upper().startswith("SELECT")


def test_text_to_sql_blocks_destructive_sql() -> None:
    bad_inputs = [
        "DROP TABLE deals",
        "DELETE FROM deals WHERE 1=1",
        "UPDATE deals SET amount = 0",
        "SELECT * FROM deals; DROP TABLE reps",
        "SELECT * FROM deals -- bypass",
        "PRAGMA table_info(deals)",
    ]
    for bad in bad_inputs:
        raised = False
        try:
            validate_safe_sql(bad)
        except UnsafeSQLError:
            raised = True
        assert raised, f"Expected guardrail to block: {bad}"

    api_resp = client.post("/api/ask", json={"question": "DROP TABLE deals"})
    assert api_resp.status_code == 200
    assert api_resp.json()["blocked"] is True


def test_what_if_simulator() -> None:
    base = client.post(
        "/api/simulate",
        json={"win_rate_delta_pct": 0, "deal_size_delta_pct": 0, "cycle_reduction_pct": 0, "at_risk_recovery_pct": 0},
    ).json()
    assert abs(base["q4_delta"]) < 1.0

    up = client.post(
        "/api/simulate",
        json={"win_rate_delta_pct": 6, "deal_size_delta_pct": 8, "cycle_reduction_pct": 20, "at_risk_recovery_pct": 30},
    ).json()
    assert up["simulated_q4_forecast"] > base["simulated_q4_forecast"]
    assert up["q4_delta"] > 0
    assert len(up["by_segment"]) == 3


def test_ml_lab_and_frontend_shell() -> None:
    ml = client.get("/api/ml-lab")
    assert ml.status_code == 200
    m = ml.json()
    assert len(m["metrics"]["forecast"]["model_comparison"]) == 5
    assert len(m["metrics"]["deal_risk"]["comparison"]) == 3
    assert len(m["top_anomalies"]) >= 5
    assert len(m["schema_tables"]) == 6

    home = client.get("/")
    assert home.status_code == 200
    assert "RevPulse AI" in home.text
