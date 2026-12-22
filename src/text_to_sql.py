"""Safe Read-Only Text-to-SQL engine for RevPulse AI ("Ask CRM").

Features:
  1. Works 100% offline with zero API keys via a flexible deterministic
     NL -> SQL intent compiler supporting dynamic filters (segment, region,
     stage, top-N, inactivity days, quarter).
  2. Optional live LLM upgrade (GEMINI_API_KEY or OPENAI_API_KEY in .env)
     using the exact same schema context and security guardrails.
  3. Strict read-only enforcement: SQL validation blocks DDL/DML/PRAGMA/
     multi-statement injection AND queries execute on a SQLite URI opened
     in read-only mode (mode=ro).
"""
from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import httpx

from src.config import CURRENT_QUARTER_LABEL, DB_PATH

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|GRANT|REVOKE|EXECUTE|EXEC)\b",
    re.IGNORECASE,
)

SCHEMA_DESCRIPTION = """
Tables in SQLite database crm_revenue.db:
- deals (deal_id, deal_name, account_id, account_name, rep_id, rep_name, segment, region, industry, product_line, lead_source, competitor, stage, is_open, is_won, amount, discount_pct, created_date, close_date, close_month, close_quarter, sales_cycle_days, days_in_stage, stall_ratio, days_since_last_activity, last_activity_date, activity_count, activity_velocity, stakeholders_count, exec_sponsor_engaged, push_count, sentiment_score, account_health, rep_skill_index)
- deal_predictions (deal_id, ai_win_probability, weighted_amount, risk_score, risk_tier, anomaly_score, is_anomaly, anomaly_reason, top_risk_factor, recommended_action)
- reps (rep_id, rep_name, title, region, quarterly_quota, tenure_months, skill_index)
- accounts (account_id, account_name, segment, region, industry, employees, existing_arr, account_health)
- crm_activities (activity_id, deal_id, rep_id, activity_type, activity_date, sentiment, duration_min, summary)
- monthly_revenue (month, year, month_num, quarter, actual_revenue, quota_target, pipeline_created, expansion_revenue, churned_arr, won_deals, closed_deals, win_rate, is_partial_month, is_future)
""".strip()

SUGGESTED_QUESTIONS = [
    f"Which enterprise deals are at risk in {CURRENT_QUARTER_LABEL}?",
    "Show open pipeline value and weighted forecast by stage",
    "Top 8 sales reps by win rate and closed revenue",
    "Which stalled deals have not been touched in 14+ days?",
    "Show flagged anomaly deals with unusual discounts or slippage",
    "Compare closed revenue and win rate by region",
    "Average deal size and sales cycle for won vs lost deals",
    "Which competitors appear most often in lost deals?",
    "Monthly actual revenue vs quota target for 2026",
]


class UnsafeSQLError(ValueError):
    """Raised when a query fails read-only SQL safety validation."""


def validate_safe_sql(sql: str) -> str:
    """Validate that a SQL query is a single read-only SELECT or WITH statement."""
    cleaned = sql.strip()
    # Remove single trailing semicolon only
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise UnsafeSQLError("Empty SQL query is not allowed.")
    # Reject SQL comments used for obfuscation
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise UnsafeSQLError("SQL comments are blocked for security.")
    # Reject stacked statements
    if ";" in cleaned:
        raise UnsafeSQLError("Multiple SQL statements are blocked.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise UnsafeSQLError("Only read-only SELECT / WITH queries are permitted.")
    if FORBIDDEN_SQL_KEYWORDS.search(cleaned):
        raise UnsafeSQLError("Query contains a blocked write/DDL SQL keyword.")
    return cleaned


def execute_readonly_sql(sql: str, db_path: Path = DB_PATH, max_rows: int = 100) -> tuple[list[str], list[dict[str, Any]]]:
    """Execute a validated SELECT query against SQLite in read-only URI mode."""
    safe_sql = validate_safe_sql(sql)
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.execute(safe_sql)
        cols = [d[0] for d in (cur.description or [])]
        raw_rows = cur.fetchmany(max_rows)
        rows = [dict(r) for r in raw_rows]
        return cols, rows
    finally:
        conn.close()


def _extract_segment(q: str) -> str | None:
    if "enterprise" in q:
        return "Enterprise"
    if "mid-market" in q or "mid market" in q or "midmarket" in q:
        return "Mid-Market"
    if "smb" in q or "small business" in q:
        return "SMB"
    return None


def _extract_region(q: str) -> str | None:
    if "north america" in q or re.search(r"\bna\b", q):
        return "North America"
    if "emea" in q or "europe" in q:
        return "EMEA"
    if "apac" in q or "asia" in q:
        return "APAC"
    if "latam" in q or "latin america" in q:
        return "LATAM"
    return None


def _extract_stage(q: str) -> str | None:
    for st in ("Prospecting", "Discovery", "Proposal", "Negotiation"):
        if st.lower() in q:
            return st
    return None


def _extract_limit(q: str, default: int = 12) -> int:
    m = re.search(r"\b(?:top|limit|first)\s+(\d{1,2})\b", q)
    if m:
        return max(1, min(30, int(m.group(1))))
    return default


def _extract_days(q: str, default: int = 14) -> int:
    m = re.search(r"(\d{1,3})\+?\s*(?:days?|d)\b", q)
    if m:
        return max(1, min(120, int(m.group(1))))
    return default


def _extract_quarter(q: str) -> str | None:
    m = re.search(r"\bq([1-4])\s*(202[5-7])\b", q)
    if m:
        return f"Q{m.group(1)} {m.group(2)}"
    if "this quarter" in q or "current quarter" in q:
        return CURRENT_QUARTER_LABEL
    if "next quarter" in q:
        return "Q1 2027"
    return None


def _try_llm_sql(question: str) -> tuple[str | None, str | None]:
    """Optionally call Gemini or OpenAI REST API if credentials exist in env."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()

    system_prompt = (
        "You are a SQLite analyst. Output ONLY a single safe read-only SELECT SQL query "
        "(no markdown fences, no commentary, no semicolon). Use the exact schema:\n"
        + SCHEMA_DESCRIPTION
    )

    try:
        if gemini_key and provider in ("auto", "gemini"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
            payload = {
                "contents": [{"parts": [{"text": f"{system_prompt}\n\nQuestion: {question}"}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": 300},
            }
            resp = httpx.post(url, json=payload, timeout=12.0)
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            text = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
            return text, "Gemini 2.0 Flash (Safe SQL)"

        if openai_key and provider in ("auto", "openai"):
            url = "https://api.openai.com/v1/chat/completions"
            headers = {"Authorization": f"Bearer {openai_key}"}
            payload = {
                "model": "gpt-4o-mini",
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
            }
            resp = httpx.post(url, headers=headers, json=payload, timeout=12.0)
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            text = re.sub(r"^```(?:sql)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
            return text, "OpenAI GPT-4o-mini (Safe SQL)"
    except Exception:
        return None, None
    return None, None


def _compile_deterministic_sql(question: str) -> tuple[str, str, dict[str, Any]]:
    """Compile natural-language sales questions to safe, accurate SQLite queries."""
    q = question.lower().strip()
    segment = _extract_segment(q)
    region = _extract_region(q)
    stage = _extract_stage(q)
    limit = _extract_limit(q, default=12)
    quarter = _extract_quarter(q)

    # Guardrail check: if user explicitly tries destructive SQL syntax, pass through to validator
    if FORBIDDEN_SQL_KEYWORDS.search(question) and (
        re.search(r"\b(table|database|from|into|deals|reps|accounts)\b", q)
        or question.strip().upper().startswith(("DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "PRAGMA"))
    ):
        return question.strip(), "blocked", {}

    # 1. Anomaly / outlier deals
    if any(k in q for k in ("anomal", "outlier", "unusual", "weird", "isolation")):
        clauses = ["d.is_open = 1", "p.is_anomaly = 1"]
        if segment:
            clauses.append(f"d.segment = '{segment}'")
        if region:
            clauses.append(f"d.region = '{region}'")
        where = " AND ".join(clauses)
        sql = f"""SELECT d.deal_id, d.account_name, d.segment, d.stage,
       ROUND(d.amount, 0) AS amount, d.discount_pct,
       d.days_in_stage, p.risk_score, p.anomaly_score, p.anomaly_reason
FROM deals d
JOIN deal_predictions p ON d.deal_id = p.deal_id
WHERE {where}
ORDER BY p.anomaly_score DESC, d.amount DESC
LIMIT {limit}"""
        chart = {"type": "bar", "x": "account_name", "y": "anomaly_score", "label": "Anomaly Score (0-100)", "format": "number"}
        return sql, "IsolationForest flagged anomalies ranked by unusualness score.", chart

    # 2. Stalled / dark / untouched deals
    if any(k in q for k in ("stalled", "untouched", "ghost", "dark", "not been touched", "no activity", "inactive")):
        days = _extract_days(q, default=14)
        clauses = ["d.is_open = 1", f"d.days_since_last_activity >= {days}"]
        if segment:
            clauses.append(f"d.segment = '{segment}'")
        if region:
            clauses.append(f"d.region = '{region}'")
        where = " AND ".join(clauses)
        sql = f"""SELECT d.deal_id, d.account_name, d.rep_name, d.segment, d.stage,
       ROUND(d.amount, 0) AS amount, d.days_since_last_activity AS days_dark,
       d.days_in_stage, p.risk_score, p.risk_tier
FROM deals d
JOIN deal_predictions p ON d.deal_id = p.deal_id
WHERE {where}
ORDER BY d.amount DESC, d.days_since_last_activity DESC
LIMIT {limit}"""
        chart = {"type": "bar", "x": "account_name", "y": "amount", "label": "Stalled Deal Amount ($)", "format": "currency"}
        return sql, f"Open deals with no CRM activity for {days}+ days, prioritized by revenue exposure.", chart

    # 3. Competitor impact / loss analysis
    if "competitor" in q or "rival" in q or "lose to" in q:
        sql = """SELECT competitor,
       COUNT(*) AS total_deals,
       SUM(CASE WHEN is_won = 0 THEN 1 ELSE 0 END) AS lost_deals,
       ROUND(100.0 * AVG(is_won), 1) AS win_rate_pct,
       ROUND(SUM(CASE WHEN is_won = 0 THEN amount ELSE 0 END), 0) AS lost_revenue
FROM deals
WHERE is_open = 0 AND competitor != 'None'
GROUP BY competitor
ORDER BY lost_revenue DESC"""
        chart = {"type": "bar", "x": "competitor", "y": "lost_revenue", "label": "Lost Revenue ($)", "format": "currency"}
        return sql, "Competitive win rates and total lost revenue by rival vendor.", chart

    # 4. Top reps / leaderboard
    if any(k in q for k in ("rep", "seller", "salesperson", "leaderboard", "owner", "ae ")):
        rep_limit = _extract_limit(q, default=8)
        clauses = ["d.is_open = 0"]
        if region:
            clauses.append(f"d.region = '{region}'")
        where = " AND ".join(clauses)
        sql = f"""SELECT d.rep_name, d.region,
       COUNT(*) AS closed_deals,
       SUM(d.is_won) AS won_deals,
       ROUND(100.0 * AVG(d.is_won), 1) AS win_rate_pct,
       ROUND(SUM(CASE WHEN d.is_won = 1 THEN d.amount ELSE 0 END), 0) AS won_revenue
FROM deals d
WHERE {where}
GROUP BY d.rep_name, d.region
ORDER BY won_revenue DESC
LIMIT {rep_limit}"""
        chart = {"type": "bar", "x": "rep_name", "y": "won_revenue", "label": "Closed-Won Revenue ($)", "format": "currency"}
        return sql, f"Top {rep_limit} sales reps ranked by closed-won revenue and historical win rate.", chart

    # 5. Monthly revenue vs quota (only when asking about monthly/quota/attainment trends, not Q4 2026 risk deals)
    if any(k in q for k in ("month", "quota", "target", "trend", "attainment")) or (
        ("2026" in q or "2025" in q) and not any(w in q for w in ("risk", "deal", "q1", "q2", "q3", "q4", "enterprise", "smb", "mid-market"))
    ):
        yr_filter = "WHERE year = 2026 AND is_future = 0" if "2026" in q else (
            "WHERE year = 2025 AND is_future = 0" if "2025" in q else "WHERE is_future = 0"
        )
        sql = f"""SELECT month, quarter,
       ROUND(actual_revenue, 0) AS actual_revenue,
       ROUND(quota_target, 0) AS quota_target,
       ROUND(100.0 * actual_revenue / NULLIF(quota_target, 0), 1) AS attainment_pct,
       won_deals
FROM monthly_revenue
{yr_filter}
ORDER BY month ASC"""
        chart = {"type": "line", "x": "month", "y": "actual_revenue", "y2": "quota_target", "label": "Actual Revenue ($)", "label2": "Quota Target ($)", "format": "currency"}
        return sql, "Monthly closed-won actuals compared against revenue quota targets.", chart

    # 6. Won vs Lost comparison (cycle, deal size, discount)
    if ("won" in q and "lost" in q) or "cycle" in q or ("average" in q and "deal" in q):
        sql = """SELECT CASE WHEN is_won = 1 THEN 'Closed Won' ELSE 'Closed Lost' END AS outcome,
       COUNT(*) AS deal_count,
       ROUND(AVG(amount), 0) AS avg_deal_size,
       ROUND(AVG(sales_cycle_days), 1) AS avg_cycle_days,
       ROUND(AVG(discount_pct), 1) AS avg_discount_pct,
       ROUND(AVG(sentiment_score), 2) AS avg_sentiment,
       ROUND(AVG(stakeholders_count), 1) AS avg_stakeholders
FROM deals
WHERE is_open = 0
GROUP BY is_won
ORDER BY is_won DESC"""
        chart = {"type": "bar", "x": "outcome", "y": "avg_deal_size", "label": "Avg Deal Size ($)", "format": "currency"}
        return sql, "Behavioral and commercial benchmark comparing Closed Won vs Closed Lost deals.", chart

    # 7. Pipeline by stage
    if "stage" in q or "funnel" in q:
        clauses = ["d.is_open = 1"]
        if segment:
            clauses.append(f"d.segment = '{segment}'")
        if region:
            clauses.append(f"d.region = '{region}'")
        where = " AND ".join(clauses)
        sql = f"""SELECT d.stage,
       COUNT(*) AS deal_count,
       ROUND(SUM(d.amount), 0) AS pipeline_value,
       ROUND(SUM(p.weighted_amount), 0) AS weighted_forecast,
       ROUND(AVG(p.risk_score), 1) AS avg_risk_score,
       ROUND(AVG(d.days_in_stage), 1) AS avg_days_in_stage
FROM deals d
JOIN deal_predictions p ON d.deal_id = p.deal_id
WHERE {where}
GROUP BY d.stage
ORDER BY CASE d.stage
    WHEN 'Prospecting' THEN 1
    WHEN 'Discovery' THEN 2
    WHEN 'Proposal' THEN 3
    WHEN 'Negotiation' THEN 4
END"""
        chart = {"type": "bar", "x": "stage", "y": "pipeline_value", "y2": "weighted_forecast", "label": "Total Pipeline ($)", "label2": "AI Weighted ($)", "format": "currency"}
        return sql, "Active open pipeline value, AI-weighted forecast, and average risk by stage.", chart

    # 8. Region breakdown
    if "region" in q or "geo" in q or "territory" in q:
        if "open" in q or "pipeline" in q or "risk" in q:
            sql = """SELECT d.region,
       COUNT(*) AS open_deals,
       ROUND(SUM(d.amount), 0) AS open_pipeline,
       ROUND(SUM(p.weighted_amount), 0) AS weighted_forecast,
       ROUND(SUM(CASE WHEN p.risk_tier = 'High' THEN d.amount ELSE 0 END), 0) AS high_risk_value
FROM deals d
JOIN deal_predictions p ON d.deal_id = p.deal_id
WHERE d.is_open = 1
GROUP BY d.region
ORDER BY open_pipeline DESC"""
            chart = {"type": "bar", "x": "region", "y": "open_pipeline", "label": "Open Pipeline ($)", "format": "currency"}
            return sql, "Open pipeline exposure and AI high-risk revenue grouped by region.", chart
        sql = """SELECT region,
       COUNT(*) AS closed_deals,
       SUM(is_won) AS won_deals,
       ROUND(100.0 * AVG(is_won), 1) AS win_rate_pct,
       ROUND(SUM(CASE WHEN is_won = 1 THEN amount ELSE 0 END), 0) AS won_revenue
FROM deals
WHERE is_open = 0
GROUP BY region
ORDER BY won_revenue DESC"""
        chart = {"type": "bar", "x": "region", "y": "won_revenue", "label": "Won Revenue ($)", "format": "currency"}
        return sql, "Historical closed-won revenue and win rate performance across regions.", chart

    # 9. Segment breakdown / product line / industry / lead source
    if "product" in q:
        sql = """SELECT product_line,
       COUNT(*) AS closed_deals,
       ROUND(100.0 * AVG(is_won), 1) AS win_rate_pct,
       ROUND(SUM(CASE WHEN is_won = 1 THEN amount ELSE 0 END), 0) AS won_revenue
FROM deals
WHERE is_open = 0
GROUP BY product_line
ORDER BY won_revenue DESC"""
        chart = {"type": "bar", "x": "product_line", "y": "won_revenue", "label": "Won Revenue ($)", "format": "currency"}
        return sql, "Closed-won revenue and win rate by product line.", chart

    if "source" in q or "channel" in q or "inbound" in q or "outbound" in q:
        sql = """SELECT lead_source,
       COUNT(*) AS closed_deals,
       ROUND(100.0 * AVG(is_won), 1) AS win_rate_pct,
       ROUND(AVG(amount), 0) AS avg_deal_size,
       ROUND(SUM(CASE WHEN is_won = 1 THEN amount ELSE 0 END), 0) AS won_revenue
FROM deals
WHERE is_open = 0
GROUP BY lead_source
ORDER BY win_rate_pct DESC"""
        chart = {"type": "bar", "x": "lead_source", "y": "win_rate_pct", "label": "Win Rate (%)", "format": "percent"}
        return sql, "Win rate and average deal size comparison across lead acquisition channels.", chart

    if "industry" in q:
        sql = """SELECT industry,
       COUNT(*) AS closed_deals,
       ROUND(100.0 * AVG(is_won), 1) AS win_rate_pct,
       ROUND(SUM(CASE WHEN is_won = 1 THEN amount ELSE 0 END), 0) AS won_revenue
FROM deals
WHERE is_open = 0
GROUP BY industry
ORDER BY won_revenue DESC"""
        chart = {"type": "bar", "x": "industry", "y": "won_revenue", "label": "Won Revenue ($)", "format": "currency"}
        return sql, "Closed-won revenue and win rate across customer industries.", chart

    # 10. Segment summary (when asking "by segment")
    if "by segment" in q:
        sql = """SELECT d.segment,
       COUNT(*) AS open_deals,
       ROUND(SUM(d.amount), 0) AS open_pipeline,
       ROUND(SUM(p.weighted_amount), 0) AS weighted_forecast,
       ROUND(AVG(p.risk_score), 1) AS avg_risk_score
FROM deals d
JOIN deal_predictions p ON d.deal_id = p.deal_id
WHERE d.is_open = 1
GROUP BY d.segment
ORDER BY open_pipeline DESC"""
        chart = {"type": "bar", "x": "segment", "y": "open_pipeline", "y2": "weighted_forecast", "label": "Open Pipeline ($)", "label2": "AI Weighted ($)", "format": "currency"}
        return sql, "Active open pipeline and AI-weighted forecast segmented by account tier.", chart

    # 11. At-risk deals (primary flagship query!)
    if any(k in q for k in ("risk", "slip", "danger", "urgent", "save", "threat", "enterprise", "mid-market", "smb")):
        clauses = ["d.is_open = 1"]
        if "risk" in q or "slip" in q or "danger" in q or "urgent" in q:
            clauses.append("p.risk_tier = 'High'")
        if segment:
            clauses.append(f"d.segment = '{segment}'")
        if region:
            clauses.append(f"d.region = '{region}'")
        if stage:
            clauses.append(f"d.stage = '{stage}'")
        if quarter:
            clauses.append(f"d.close_quarter = '{quarter}'")
        where = " AND ".join(clauses)
        sql = f"""SELECT d.deal_id, d.account_name, d.segment, d.region, d.stage,
       d.close_date, ROUND(d.amount, 0) AS amount,
       ROUND(100.0 * p.ai_win_probability, 1) AS win_prob_pct,
       p.risk_score, p.top_risk_factor
FROM deals d
JOIN deal_predictions p ON d.deal_id = p.deal_id
WHERE {where}
ORDER BY p.risk_score DESC, d.amount DESC
LIMIT {limit}"""
        chart = {"type": "bar", "x": "account_name", "y": "amount", "label": "At-Risk Deal Value ($)", "format": "currency"}
        desc_parts = [p for p in [segment, region, stage, quarter] if p]
        scope = " · ".join(desc_parts) if desc_parts else "all active segments"
        return sql, f"Highest-risk open deals across {scope}, ranked by AI risk score and deal value.", chart

    # 12. Default fallback: largest open deals in pipeline
    sql = f"""SELECT d.deal_id, d.account_name, d.segment, d.stage, d.close_quarter,
       ROUND(d.amount, 0) AS amount,
       ROUND(100.0 * p.ai_win_probability, 1) AS win_prob_pct,
       p.risk_tier, d.rep_name
FROM deals d
JOIN deal_predictions p ON d.deal_id = p.deal_id
WHERE d.is_open = 1
ORDER BY d.amount DESC
LIMIT {limit}"""
    chart = {"type": "bar", "x": "account_name", "y": "amount", "label": "Deal Amount ($)", "format": "currency"}
    return sql, "Showing largest active pipeline deals with AI win probabilities (try asking about stalled deals, reps, competitors, regions, or anomalies).", chart


def _auto_chart_spec(cols: list[str], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows or len(cols) < 2:
        return None
    label_col = next((c for c in cols if isinstance(rows[0].get(c), str)), cols[0])
    num_cols = [c for c in cols if c != label_col and isinstance(rows[0].get(c), (int, float))]
    if not num_cols:
        return None
    y_col = num_cols[0]
    fmt = "currency" if any(k in y_col.lower() for k in ("amount", "revenue", "pipeline", "forecast", "value", "quota", "size")) else (
        "percent" if "pct" in y_col.lower() or "rate" in y_col.lower() else "number"
    )
    return {
        "type": "line" if "month" in label_col.lower() else "bar",
        "x": label_col,
        "y": y_col,
        "y2": num_cols[1] if len(num_cols) > 1 and any(k in num_cols[1].lower() for k in ("quota", "weighted", "forecast")) else None,
        "label": y_col.replace("_", " ").title(),
        "format": fmt,
    }


def _summarize_result(base_explanation: str, cols: list[str], rows: list[dict[str, Any]]) -> str:
    if not rows:
        return base_explanation + " No matching records were found for those filters."
    total_amount = None
    for money_col in ("amount", "pipeline_value", "open_pipeline", "won_revenue", "lost_revenue", "actual_revenue"):
        if money_col in cols and all(isinstance(r.get(money_col), (int, float)) for r in rows if r.get(money_col) is not None):
            total_amount = sum(float(r[money_col]) for r in rows if r.get(money_col) is not None)
            break
    if total_amount is not None:
        return f"{base_explanation} Found {len(rows)} row(s) totaling ${total_amount:,.0f}."
    return f"{base_explanation} Returned {len(rows)} row(s)."


def answer_question(question: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Translate natural language into safe read-only SQL, run against SQLite, and return structured insight."""
    q_clean = question.strip()
    if not q_clean:
        raise UnsafeSQLError("Please enter a question about your CRM pipeline or revenue.")

    engine = "Deterministic Safe SQL Engine"
    explanation = "Generated live via LLM API and verified read-only."
    chart_spec: dict[str, Any] | None = None

    llm_sql, llm_label = _try_llm_sql(q_clean)
    if llm_sql and llm_label:
        sql = llm_sql
        engine = llm_label
    else:
        sql, explanation, chart_spec = _compile_deterministic_sql(q_clean)

    # Enforce strict read-only safety validation
    try:
        validated_sql = validate_safe_sql(sql)
        cols, rows = execute_readonly_sql(validated_sql, db_path=db_path, max_rows=100)
    except UnsafeSQLError as exc:
        return {
            "question": q_clean,
            "sql": sql,
            "engine": engine,
            "blocked": True,
            "explanation": f"Blocked by read-only SQL guardrail: {exc}",
            "chart_spec": None,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "safety_check": "BLOCKED",
        }
    except sqlite3.Error as exc:
        # If LLM SQL had a schema typo, fall back cleanly to deterministic SQL
        sql_fb, exp_fb, chart_fb = _compile_deterministic_sql(q_clean)
        validated_sql = validate_safe_sql(sql_fb)
        cols, rows = execute_readonly_sql(validated_sql, db_path=db_path, max_rows=100)
        engine = "Deterministic Safe SQL Engine (fallback)"
        explanation = f"{exp_fb} (LLM query adjusted: {exc})"
        chart_spec = chart_fb

    if chart_spec is None:
        chart_spec = _auto_chart_spec(cols, rows)

    return {
        "question": q_clean,
        "sql": validated_sql,
        "engine": engine,
        "blocked": False,
        "explanation": _summarize_result(explanation, cols, rows),
        "chart_spec": chart_spec,
        "columns": cols,
        "rows": rows,
        "row_count": len(rows),
        "safety_check": "PASSED (SELECT-only · SQLite mode=ro)",
    }
