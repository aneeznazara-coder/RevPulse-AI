"""Deterministic synthetic B2B SaaS CRM database generator for RevPulse AI.

Generates realistic relational CRM data:
  - reps (16 sales reps across 4 global regions)
  - accounts (180 B2B accounts across segments & industries)
  - deals (760+ closed historical deals + 220+ open pipeline deals)
  - crm_activities (3,000+ emails, calls, demos, exec briefings, reviews)
  - monthly_revenue (24 months historical actuals + 6 future quota months)

Closed deals follow a realistic latent logistic win-probability process so
downstream ML models learn genuine predictive patterns (stall ratio, ghosting
gap, exec sponsor engagement, discount pressure, multi-threading, sentiment).
"""
from __future__ import annotations

import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    AS_OF_DATE,
    DB_PATH,
    DEALS_CSV_PATH,
    FORECAST_HORIZON,
    HISTORY_MONTHS,
    HISTORY_START_YEAR,
    OPEN_STAGES,
    REGIONS,
    SEED,
    SEGMENTS,
    STAGE_BENCHMARK_DAYS,
)

INDUSTRIES = (
    "FinTech",
    "Healthcare",
    "SaaS",
    "Logistics",
    "Retail",
    "Cybersecurity",
    "Manufacturing",
    "EdTech",
)

LEAD_SOURCES = (
    "Inbound Demo",
    "Outbound SDR",
    "Partner Referral",
    "Executive Event",
    "Product-Led",
)

COMPETITORS = (
    "None",
    "ClariCore",
    "QuotaPulse",
    "PipelineIQ",
    "Legacy CRM",
)

FIRST_NAMES = [
    "Aarav", "Priya", "Marcus", "Elena", "David", "Sophia", "Rohan", "Maya",
    "Liam", "Ananya", "Lucas", "Chloe", "Vikram", "Hannah", "Noah", "Neha",
]
LAST_NAMES = [
    "Sharma", "Patel", "Chen", "Rodriguez", "Kim", "Brooks", "Nair", "Carter",
    "Mehta", "Bennett", "Singh", "Keller", "Iyer", "Wright", "Gupta", "Hayes",
]

COMPANY_PREFIXES = [
    "Apex", "Nova", "Vertex", "Pulse", "Strata", "Orbit", "Signal", "Beacon",
    "Summit", "Vanguard", "Harbor", "Meridian", "Lumen", "Kinetic", "Vector",
    "Nexus", "Cobalt", "Aegis", "Atlas", "Helios", "Prism", "Quantum", "Synergy",
    "Forge", "Zenith", "Clear", "Bridge", "Scale", "Cloud", "Nimbus",
]
COMPANY_SUFFIXES = [
    "Systems", "Labs", "Analytics", "Cloud", "Logistics", "Health", "FinTech",
    "Dynamics", "Networks", "Works", "Digital", "Solutions", "Technologies",
    "Soft", "Data", "AI", "Pay", "Secure", "Commerce", "Ops",
]

PRODUCT_LINES = (
    "RevOps Platform",
    "Forecast AI Suite",
    "Pipeline Intelligence",
    "Enterprise Data Sync",
)

DEAL_STAGE_PROGRESS = {
    "Prospecting": 0.15,
    "Discovery": 0.35,
    "Proposal": 0.65,
    "Negotiation": 0.85,
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-18.0, min(18.0, x))))


def _month_str(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def _add_months(year: int, month: int, delta: int) -> Tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta
    return total // 12, (total % 12) + 1


def _days_in_month(year: int, month: int) -> int:
    ny, nm = _add_months(year, month, 1)
    return (date(ny, nm, 1) - timedelta(days=1)).day


def _generate_reps(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    region_cycle = list(REGIONS) * 4
    titles = [
        "Enterprise AE", "Enterprise AE", "Senior AE", "Senior AE",
        "Mid-Market AE", "Mid-Market AE", "Mid-Market AE", "Mid-Market AE",
        "Commercial AE", "Commercial AE", "SMB AE", "SMB AE",
        "Strategic AE", "Senior AE", "Mid-Market AE", "SMB AE",
    ]
    for idx in range(16):
        rep_id = f"REP-{idx + 1:03d}"
        name = f"{FIRST_NAMES[idx]} {LAST_NAMES[(idx * 3 + 1) % len(LAST_NAMES)]}"
        region = region_cycle[idx]
        title = titles[idx]
        if "Enterprise" in title or "Strategic" in title:
            quota = float(rng.integers(580, 760) * 1000)
            skill = float(np.clip(rng.normal(0.32, 0.25), -0.35, 0.85))
        elif "Mid-Market" in title or "Senior" in title:
            quota = float(rng.integers(360, 500) * 1000)
            skill = float(np.clip(rng.normal(0.18, 0.25), -0.40, 0.75))
        else:
            quota = float(rng.integers(180, 290) * 1000)
            skill = float(np.clip(rng.normal(0.05, 0.25), -0.45, 0.65))
        tenure = int(rng.integers(6, 54))
        rows.append(
            {
                "rep_id": rep_id,
                "rep_name": name,
                "email": f"{FIRST_NAMES[idx].lower()}.{LAST_NAMES[(idx * 3 + 1) % len(LAST_NAMES)].lower()}@revpulse.io",
                "title": title,
                "region": region,
                "quarterly_quota": quota,
                "tenure_months": tenure,
                "skill_index": round(skill, 3),
            }
        )
    return pd.DataFrame(rows)


def _generate_accounts(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    used_names: set[str] = set()
    for idx in range(180):
        account_id = f"ACC-{idx + 1:03d}"
        while True:
            name = f"{rng.choice(COMPANY_PREFIXES)} {rng.choice(COMPANY_SUFFIXES)}"
            if name not in used_names:
                used_names.add(name)
                break
        segment = str(rng.choice(SEGMENTS, p=[0.24, 0.42, 0.34]))
        region = str(rng.choice(REGIONS, p=[0.46, 0.26, 0.18, 0.10]))
        industry = str(rng.choice(INDUSTRIES))
        if segment == "Enterprise":
            employees = int(rng.integers(1200, 25000))
            arr_band = float(rng.integers(120, 480) * 1000)
            health = float(np.clip(rng.normal(76, 13), 38, 98))
        elif segment == "Mid-Market":
            employees = int(rng.integers(180, 1200))
            arr_band = float(rng.integers(45, 130) * 1000)
            health = float(np.clip(rng.normal(72, 14), 35, 97))
        else:
            employees = int(rng.integers(25, 180))
            arr_band = float(rng.integers(12, 48) * 1000)
            health = float(np.clip(rng.normal(68, 16), 30, 96))
        rows.append(
            {
                "account_id": account_id,
                "account_name": name,
                "segment": segment,
                "region": region,
                "industry": industry,
                "employees": employees,
                "existing_arr": arr_band,
                "account_health": round(health, 1),
            }
        )
    return pd.DataFrame(rows)


def _sample_amount(rng: np.random.Generator, segment: str, growth_factor: float) -> float:
    if segment == "Enterprise":
        base = rng.lognormal(mean=np.log(148000), sigma=0.38)
        clipped = np.clip(base, 65000, 420000)
    elif segment == "Mid-Market":
        base = rng.lognormal(mean=np.log(54000), sigma=0.36)
        clipped = np.clip(base, 22000, 135000)
    else:
        base = rng.lognormal(mean=np.log(17500), sigma=0.34)
        clipped = np.clip(base, 6000, 48000)
    return round(float(clipped * growth_factor) / 500.0) * 500.0


def _compute_latent_win_logit(
    segment: str,
    stall_ratio: float,
    days_since_touch: float,
    exec_sponsor_engaged: int,
    stakeholders_count: int,
    discount_pct: float,
    sentiment_score: float,
    has_competitor: int,
    push_count: int,
    activity_velocity: float,
    account_health: float,
    rep_skill: float,
    lead_source: str,
    stage_bonus: float = 0.0,
) -> float:
    seg_bias = {"Enterprise": -0.35, "Mid-Market": 0.05, "SMB": 0.25}[segment]
    src_bias = {
        "Partner Referral": 0.45,
        "Inbound Demo": 0.30,
        "Executive Event": 0.20,
        "Product-Led": 0.15,
        "Outbound SDR": -0.35,
    }[lead_source]
    return (
        -0.15
        + seg_bias
        + src_bias
        + stage_bonus
        + 0.75 * rep_skill
        - 1.05 * max(0.0, stall_ratio - 1.0)
        - 0.085 * max(0.0, days_since_touch - 6.0)
        + 0.95 * exec_sponsor_engaged
        + 0.22 * min(stakeholders_count, 6)
        - 0.075 * max(0.0, discount_pct - 10.0)
        + 1.65 * (sentiment_score - 0.52)
        - 0.55 * has_competitor
        - 0.52 * push_count
        + 0.38 * np.log1p(activity_velocity * 4.0)
        + 0.025 * (account_health - 68.0)
    )


def _generate_deals_and_activities(
    rng: np.random.Generator,
    reps: pd.DataFrame,
    accounts: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    deals_rows = []
    activity_rows = []
    deal_counter = 1
    act_counter = 1

    reps_by_region = {
        r: reps[reps["region"] == r].to_dict("records") for r in REGIONS
    }
    acc_records = accounts.to_dict("records")

    # 1. Closed historical deals over 24 months (2025-01 through 2026-12)
    seasonality = {
        1: 0.78, 2: 0.84, 3: 1.18,
        4: 0.92, 5: 0.98, 6: 1.24,
        7: 0.88, 8: 0.93, 9: 1.22,
        10: 1.00, 11: 1.08, 12: 1.32,
    }

    for m_idx in range(HISTORY_MONTHS):
        year, month = _add_months(HISTORY_START_YEAR, 1, m_idx)
        # Realistic B2B SaaS growth (~40% YoY combined volume + ACV expansion)
        growth_factor = 1.0 + 0.008 * m_idx
        month_deals = int(round((38 + m_idx * 0.65) * seasonality[month] + rng.normal(0.0, 1.0)))
        max_day = _days_in_month(year, month)
        if year == AS_OF_DATE.year and month == AS_OF_DATE.month:
            # December 2026 still in progress through the 22nd
            month_deals = int(round(month_deals * 0.68))
            max_day = AS_OF_DATE.day - 1

        for _ in range(max(12, month_deals)):
            acc = acc_records[int(rng.integers(0, len(acc_records)))]
            rep = reps_by_region[acc["region"]][
                int(rng.integers(0, len(reps_by_region[acc["region"]])))
            ]
            segment = acc["segment"]
            lead_source = str(
                rng.choice(LEAD_SOURCES, p=[0.28, 0.25, 0.16, 0.14, 0.17])
            )
            competitor = str(
                rng.choice(COMPETITORS, p=[0.32, 0.22, 0.18, 0.16, 0.12])
            )
            has_competitor = 0 if competitor == "None" else 1
            product = str(rng.choice(PRODUCT_LINES))
            amount = _sample_amount(rng, segment, growth_factor)

            # Determine close date within month
            close_day = int(rng.integers(1, max_day + 1))
            close_dt = date(year, month, close_day)

            # Realistic cycle length
            base_cycle = {"Enterprise": 74, "Mid-Market": 44, "SMB": 24}[segment]
            sales_cycle = int(np.clip(rng.normal(base_cycle, base_cycle * 0.30), 9, 155))
            created_dt = close_dt - timedelta(days=sales_cycle)

            # Behavioral features (with realistic variation)
            archetype_healthy = rng.random() < 0.56
            if archetype_healthy:
                stall_ratio = float(np.clip(rng.normal(0.88, 0.30), 0.35, 2.2))
                days_since_touch = float(np.clip(rng.exponential(4.2), 1.0, 18.0))
                exec_sponsor = int(rng.random() < (0.76 if segment == "Enterprise" else 0.58))
                stakeholders = int(np.clip(rng.poisson(4.2 if segment == "Enterprise" else 3.0), 1, 8))
                discount_pct = float(np.clip(rng.normal(8.0, 5.0), 0.0, 26.0))
                sentiment = float(np.clip(rng.normal(0.71, 0.13), 0.25, 0.96))
                push_count = int(rng.choice([0, 1, 2], p=[0.74, 0.21, 0.05]))
                activity_count = int(np.clip(rng.normal(15 if segment == "Enterprise" else 10, 3.5), 4, 30))
            else:
                stall_ratio = float(np.clip(rng.normal(1.75, 0.65), 0.70, 4.4))
                days_since_touch = float(np.clip(rng.normal(15.5, 7.5), 3.0, 42.0))
                exec_sponsor = int(rng.random() < 0.22)
                stakeholders = int(np.clip(rng.poisson(1.8), 1, 6))
                discount_pct = float(np.clip(rng.normal(16.5, 7.5), 0.0, 38.0))
                sentiment = float(np.clip(rng.normal(0.41, 0.15), 0.08, 0.80))
                push_count = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.32, 0.25, 0.13]))
                activity_count = int(np.clip(rng.normal(6.5, 2.8), 2, 18))

            days_in_stage = round(
                stall_ratio * float(rng.choice(list(STAGE_BENCHMARK_DAYS.values()))), 1
            )
            activity_velocity = round(activity_count / max(1.0, sales_cycle / 14.0), 2)

            logit = _compute_latent_win_logit(
                segment=segment,
                stall_ratio=stall_ratio,
                days_since_touch=days_since_touch,
                exec_sponsor_engaged=exec_sponsor,
                stakeholders_count=stakeholders,
                discount_pct=discount_pct,
                sentiment_score=sentiment,
                has_competitor=has_competitor,
                push_count=push_count,
                activity_velocity=activity_velocity,
                account_health=acc["account_health"],
                rep_skill=rep["skill_index"],
                lead_source=lead_source,
            )
            win_prob_true = _sigmoid(logit)
            is_won = int(rng.random() < win_prob_true)
            stage = "Closed Won" if is_won else "Closed Lost"
            last_act_dt = close_dt - timedelta(days=min(sales_cycle - 1, max(1, int(days_since_touch))))

            deal_id = f"DL-{deal_counter:04d}"
            deal_counter += 1
            deals_rows.append(
                {
                    "deal_id": deal_id,
                    "deal_name": f"{acc['account_name']} — {product}",
                    "account_id": acc["account_id"],
                    "account_name": acc["account_name"],
                    "rep_id": rep["rep_id"],
                    "rep_name": rep["rep_name"],
                    "segment": segment,
                    "region": acc["region"],
                    "industry": acc["industry"],
                    "product_line": product,
                    "lead_source": lead_source,
                    "competitor": competitor,
                    "stage": stage,
                    "is_open": 0,
                    "is_won": is_won,
                    "amount": amount,
                    "discount_pct": round(discount_pct, 1),
                    "created_date": created_dt.isoformat(),
                    "close_date": close_dt.isoformat(),
                    "close_month": close_dt.strftime("%Y-%m"),
                    "close_quarter": f"Q{((close_dt.month - 1) // 3) + 1} {close_dt.year}",
                    "sales_cycle_days": sales_cycle,
                    "days_in_stage": days_in_stage,
                    "stall_ratio": round(stall_ratio, 2),
                    "days_since_last_activity": int(round(days_since_touch)),
                    "last_activity_date": last_act_dt.isoformat(),
                    "activity_count": activity_count,
                    "activity_velocity": activity_velocity,
                    "stakeholders_count": stakeholders,
                    "exec_sponsor_engaged": exec_sponsor,
                    "push_count": push_count,
                    "sentiment_score": round(sentiment, 3),
                    "account_health": acc["account_health"],
                    "rep_skill_index": rep["skill_index"],
                }
            )

            # Generate 2-4 representative CRM activities per closed deal
            for _a in range(int(rng.integers(2, 5))):
                a_type = str(
                    rng.choice(
                        ["Discovery Call", "Demo", "Email Follow-Up", "Executive Briefing", "Pricing Review", "Security Review"],
                        p=[0.18, 0.22, 0.28, 0.11, 0.12, 0.09],
                    )
                )
                offset = int(rng.integers(1, max(2, sales_cycle)))
                act_dt = created_dt + timedelta(days=offset)
                if act_dt > close_dt:
                    act_dt = close_dt
                act_sent = float(np.clip(rng.normal(sentiment, 0.10), 0.05, 0.99))
                activity_rows.append(
                    {
                        "activity_id": f"ACT-{act_counter:05d}",
                        "deal_id": deal_id,
                        "rep_id": rep["rep_id"],
                        "activity_type": a_type,
                        "activity_date": act_dt.isoformat(),
                        "sentiment": round(act_sent, 3),
                        "duration_min": int(rng.choice([0, 15, 30, 45, 60], p=[0.28, 0.14, 0.30, 0.18, 0.10])),
                        "summary": _activity_summary(a_type, act_sent, acc["account_name"]),
                    }
                )
                act_counter += 1

    # 2. Active Open Pipeline Deals (220 deals spanning Q4 2026 closing window + Q1/Q2 2027)
    for idx in range(220):
        acc = acc_records[int(rng.integers(0, len(acc_records)))]
        rep = reps_by_region[acc["region"]][
            int(rng.integers(0, len(reps_by_region[acc["region"]])))
        ]
        segment = acc["segment"]
        stage = str(rng.choice(OPEN_STAGES, p=[0.22, 0.29, 0.27, 0.22]))
        lead_source = str(rng.choice(LEAD_SOURCES, p=[0.27, 0.26, 0.16, 0.14, 0.17]))
        competitor = str(rng.choice(COMPETITORS, p=[0.30, 0.22, 0.19, 0.17, 0.12]))
        product = str(rng.choice(PRODUCT_LINES))
        amount = _sample_amount(rng, segment, 1.44)

        # ~36% closing in final days of Q4 2026, rest in Q1/Q2 2027
        bucket = rng.random()
        if bucket < 0.38:
            # Close between Dec 23 and Dec 31, 2026
            close_dt = date(2026, 12, int(rng.integers(23, 32)))
        elif bucket < 0.80:
            # Q1 2027
            close_dt = AS_OF_DATE + timedelta(days=int(rng.integers(12, 98)))
        else:
            # Q2 2027
            close_dt = AS_OF_DATE + timedelta(days=int(rng.integers(100, 175)))

        base_age = {"Prospecting": 16, "Discovery": 32, "Proposal": 49, "Negotiation": 64}[stage]
        deal_age = int(np.clip(rng.normal(base_age, 14), 5, 130))
        created_dt = AS_OF_DATE - timedelta(days=deal_age)
        bench = STAGE_BENCHMARK_DAYS[stage]

        # Mix healthy, watch, and high-risk + a few clear anomalies
        risk_roll = rng.random()
        if risk_roll < 0.44:
            # Healthy deal
            days_in_stage = float(np.clip(rng.normal(bench * 0.78, 4.0), 2.0, bench * 1.25))
            days_since_touch = int(np.clip(rng.integers(1, 7), 1, 10))
            exec_sponsor = int(rng.random() < (0.80 if segment == "Enterprise" else 0.62))
            stakeholders = int(np.clip(rng.poisson(4.3 if segment == "Enterprise" else 3.2), 2, 8))
            discount_pct = float(np.clip(rng.normal(7.5, 4.2), 0.0, 18.0))
            sentiment = float(np.clip(rng.normal(0.74, 0.11), 0.45, 0.96))
            push_count = int(rng.choice([0, 1], p=[0.84, 0.16]))
            activity_count = int(np.clip(rng.normal(14 if segment == "Enterprise" else 10, 3.0), 5, 26))
        elif risk_roll < 0.76:
            # Watch / moderate risk
            days_in_stage = float(np.clip(rng.normal(bench * 1.35, 5.5), bench * 0.8, bench * 2.2))
            days_since_touch = int(np.clip(rng.normal(10, 3.5), 4, 20))
            exec_sponsor = int(rng.random() < 0.42)
            stakeholders = int(np.clip(rng.poisson(2.4), 1, 5))
            discount_pct = float(np.clip(rng.normal(13.5, 5.0), 2.0, 26.0))
            sentiment = float(np.clip(rng.normal(0.54, 0.11), 0.28, 0.78))
            push_count = int(rng.choice([0, 1, 2], p=[0.42, 0.42, 0.16]))
            activity_count = int(np.clip(rng.normal(8.5, 2.5), 3, 17))
        else:
            # High-risk / stalled / anomalous deal
            days_in_stage = float(np.clip(rng.normal(bench * 2.35, 9.0), bench * 1.5, bench * 4.2))
            days_since_touch = int(np.clip(rng.normal(22, 7.0), 11, 44))
            exec_sponsor = int(rng.random() < 0.12)
            stakeholders = int(np.clip(rng.choice([1, 2], p=[0.65, 0.35]), 1, 3))
            discount_pct = float(np.clip(rng.normal(22.5, 6.5), 10.0, 42.0))
            sentiment = float(np.clip(rng.normal(0.32, 0.12), 0.08, 0.56))
            push_count = int(rng.choice([1, 2, 3, 4], p=[0.24, 0.38, 0.26, 0.12]))
            activity_count = int(np.clip(rng.normal(4.5, 1.8), 1, 10))
            # Inject 8 extreme mega-deal anomalies for IsolationForest showcase
            if idx % 26 == 0:
                amount = round(float(rng.integers(320, 560) * 1000), -3)
                discount_pct = round(float(rng.uniform(31.0, 44.0)), 1)
                days_in_stage = round(float(rng.uniform(46.0, 74.0)), 1)
                days_since_touch = int(rng.integers(24, 41))
                push_count = int(rng.integers(3, 5))

        stall_ratio = round(days_in_stage / bench, 2)
        activity_velocity = round(activity_count / max(1.0, deal_age / 14.0), 2)
        last_act_dt = AS_OF_DATE - timedelta(days=min(deal_age - 1, days_since_touch))

        deal_id = f"DL-{deal_counter:04d}"
        deal_counter += 1
        deals_rows.append(
            {
                "deal_id": deal_id,
                "deal_name": f"{acc['account_name']} — {product}",
                "account_id": acc["account_id"],
                "account_name": acc["account_name"],
                "rep_id": rep["rep_id"],
                "rep_name": rep["rep_name"],
                "segment": segment,
                "region": acc["region"],
                "industry": acc["industry"],
                "product_line": product,
                "lead_source": lead_source,
                "competitor": competitor,
                "stage": stage,
                "is_open": 1,
                "is_won": None,
                "amount": amount,
                "discount_pct": round(discount_pct, 1),
                "created_date": created_dt.isoformat(),
                "close_date": close_dt.isoformat(),
                "close_month": close_dt.strftime("%Y-%m"),
                "close_quarter": f"Q{((close_dt.month - 1) // 3) + 1} {close_dt.year}",
                "sales_cycle_days": deal_age,
                "days_in_stage": round(days_in_stage, 1),
                "stall_ratio": stall_ratio,
                "days_since_last_activity": days_since_touch,
                "last_activity_date": last_act_dt.isoformat(),
                "activity_count": activity_count,
                "activity_velocity": activity_velocity,
                "stakeholders_count": stakeholders,
                "exec_sponsor_engaged": exec_sponsor,
                "push_count": push_count,
                "sentiment_score": round(sentiment, 3),
                "account_health": acc["account_health"],
                "rep_skill_index": rep["skill_index"],
            }
        )

        # Generate 3-5 recent touchpoints for each open deal
        n_acts = int(rng.integers(3, 6))
        for a_i in range(n_acts):
            a_type = str(
                rng.choice(
                    ["Discovery Call", "Demo", "Email Follow-Up", "Executive Briefing", "Pricing Review", "Security Review"],
                    p=[0.18, 0.22, 0.28, 0.10, 0.12, 0.10],
                )
            )
            if a_i == 0:
                act_dt = last_act_dt
            else:
                act_dt = last_act_dt - timedelta(days=int(rng.integers(2, max(4, deal_age))))
                if act_dt < created_dt:
                    act_dt = created_dt
            act_sent = float(np.clip(rng.normal(sentiment, 0.09), 0.05, 0.99))
            activity_rows.append(
                {
                    "activity_id": f"ACT-{act_counter:05d}",
                    "deal_id": deal_id,
                    "rep_id": rep["rep_id"],
                    "activity_type": a_type,
                    "activity_date": act_dt.isoformat(),
                    "sentiment": round(act_sent, 3),
                    "duration_min": int(rng.choice([0, 15, 30, 45, 60], p=[0.26, 0.14, 0.30, 0.18, 0.12])),
                    "summary": _activity_summary(a_type, act_sent, acc["account_name"]),
                }
            )
            act_counter += 1

    return pd.DataFrame(deals_rows), pd.DataFrame(activity_rows)


def _activity_summary(act_type: str, sentiment: float, account_name: str) -> str:
    if sentiment >= 0.68:
        tone = "strong momentum"
        detail = {
            "Discovery Call": f"Aligned with {account_name} VP on Q1 forecasting pain points and KPI targets.",
            "Demo": f"Positive technical demo with {account_name}; stakeholders requested rollout timeline.",
            "Email Follow-Up": f"Shared ROI model and customer benchmark deck; prompt reply confirming next step.",
            "Executive Briefing": f"CFO endorsed business case and confirmed budget availability for approval.",
            "Pricing Review": f"Agreed on multi-year tier structure with standard volume discount.",
            "Security Review": f"InfoSec questionnaire cleared with no blockers; moving to redlines.",
        }[act_type]
    elif sentiment >= 0.45:
        tone = "neutral"
        detail = {
            "Discovery Call": f"Initial scoping completed with {account_name}; decision criteria still forming.",
            "Demo": f"Product walkthrough went well, though team asked to compare against incumbent tool.",
            "Email Follow-Up": f"Sent follow-up recap with requested case study; awaiting calendar confirmation.",
            "Executive Briefing": f"Brief intro with director; VP sponsor has not yet joined evaluation.",
            "Pricing Review": f"Customer requested additional flexibility on payment terms and ramp seats.",
            "Security Review": f"Pending SOC 2 documentation review by legal and IT procurement.",
        }[act_type]
    else:
        tone = "risk signal"
        detail = {
            "Discovery Call": f"Limited urgency from {account_name}; competing internal priority flagged.",
            "Demo": f"Key technical stakeholder dropped early; follow-up objections unresolved.",
            "Email Follow-Up": f"Second check-in email without response; contact noted budget freeze risk.",
            "Executive Briefing": f"Sponsor rescheduled meeting twice; requested steep discount to proceed.",
            "Pricing Review": f"Procurement pushed back heavily on annual commitment and list pricing.",
            "Security Review": f"Extended compliance review holding up signature; timeline slipped.",
        }[act_type]
    return f"{detail} ({tone})"


def _build_monthly_revenue(deals: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Aggregate clean monthly revenue actuals + 6 months of forward quota targets."""
    closed = deals[deals["is_open"] == 0].copy()
    won = closed[closed["is_won"] == 1].copy()

    monthly_rows = []
    # Smooth historical target curve for realistic attainment tracking
    season_factor = {
        1: 0.84, 2: 0.88, 3: 1.15,
        4: 0.94, 5: 0.98, 6: 1.20,
        7: 0.92, 8: 0.96, 9: 1.18,
        10: 1.02, 11: 1.08, 12: 1.28,
    }

    hist_actuals = []
    for m_idx in range(HISTORY_MONTHS):
        year, month = _add_months(HISTORY_START_YEAR, 1, m_idx)
        ym = _month_str(year, month)
        m_all = closed[closed["close_month"] == ym]
        m_won = won[won["close_month"] == ym]
        actual = float(m_won["amount"].sum())
        if ym == "2026-12":
            # In-progress month (through Dec 22)
            is_partial = 1
        else:
            is_partial = 0
        # Quota calibrated smoothly to realistic growth
        pipeline_created = float(m_all["amount"].sum() * rng.uniform(1.02, 1.18))
        expansion_rev = round(actual * float(rng.uniform(0.14, 0.24)), 0)
        churned_arr = round(actual * float(rng.uniform(0.03, 0.07)), 0)
        hist_actuals.append((ym, year, month, actual, pipeline_created, expansion_rev, churned_arr, len(m_won), len(m_all), is_partial))

    # Calibrate quota trend from completed months (exclude partial Dec 2026)
    completed = [(i, r[3] / season_factor[r[2]]) for i, r in enumerate(hist_actuals) if r[9] == 0]
    xs = np.array([c[0] for c in completed], dtype=float)
    ys = np.array([c[1] for c in completed], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)

    for m_idx, (ym, year, month, actual, pipe_created, expansion, churn, won_cnt, total_cnt, is_partial) in enumerate(hist_actuals):
        quota = max(550000.0, round(((intercept + slope * m_idx) * season_factor[month] * 1.04) / 10000.0) * 10000.0)
        monthly_rows.append(
            {
                "month": ym,
                "year": year,
                "month_num": month,
                "quarter": f"Q{((month - 1) // 3) + 1} {year}",
                "actual_revenue": round(actual, 2),
                "quota_target": round(quota, 2),
                "pipeline_created": round(pipe_created, 2),
                "expansion_revenue": expansion,
                "churned_arr": churn,
                "won_deals": int(won_cnt),
                "closed_deals": int(total_cnt),
                "win_rate": round(won_cnt / max(1, total_cnt), 4),
                "is_partial_month": is_partial,
                "is_future": 0,
            }
        )

    # 6 future quota months (2027-01 through 2027-06)
    for f_idx in range(FORECAST_HORIZON):
        m_idx = HISTORY_MONTHS + f_idx
        year, month = _add_months(HISTORY_START_YEAR, 1, m_idx)
        ym = _month_str(year, month)
        quota = max(650000.0, round(((intercept + slope * m_idx) * season_factor[month] * 1.05) / 10000.0) * 10000.0)
        monthly_rows.append(
            {
                "month": ym,
                "year": year,
                "month_num": month,
                "quarter": f"Q{((month - 1) // 3) + 1} {year}",
                "actual_revenue": None,
                "quota_target": round(quota, 2),
                "pipeline_created": None,
                "expansion_revenue": None,
                "churned_arr": None,
                "won_deals": None,
                "closed_deals": None,
                "win_rate": None,
                "is_partial_month": 0,
                "is_future": 1,
            }
        )

    return pd.DataFrame(monthly_rows)


def generate_database(db_path: Path = DB_PATH, csv_path: Path = DEALS_CSV_PATH, seed: int = SEED) -> dict:
    """Build SQLite CRM database and CSV export deterministically."""
    rng = np.random.default_rng(seed)
    reps = _generate_reps(rng)
    accounts = _generate_accounts(rng)
    deals, activities = _generate_deals_and_activities(rng, reps, accounts)
    monthly_revenue = _build_monthly_revenue(deals, rng)

    # Ensure clean database creation
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        reps.to_sql("reps", conn, if_exists="replace", index=False)
        accounts.to_sql("accounts", conn, if_exists="replace", index=False)
        deals.to_sql("deals", conn, if_exists="replace", index=False)
        activities.to_sql("crm_activities", conn, if_exists="replace", index=False)
        monthly_revenue.to_sql("monthly_revenue", conn, if_exists="replace", index=False)

        # Helpful indexes for fast CRM analytics and Text-to-SQL queries
        cursor = conn.cursor()
        cursor.execute("CREATE INDEX idx_deals_open_stage ON deals(is_open, stage)")
        cursor.execute("CREATE INDEX idx_deals_close_quarter ON deals(close_quarter)")
        cursor.execute("CREATE INDEX idx_deals_segment_region ON deals(segment, region)")
        cursor.execute("CREATE INDEX idx_deals_rep ON deals(rep_id)")
        cursor.execute("CREATE INDEX idx_activities_deal ON crm_activities(deal_id)")
        cursor.execute("CREATE INDEX idx_monthly_month ON monthly_revenue(month)")
        conn.commit()
    finally:
        conn.close()

    deals.to_csv(csv_path, index=False)

    return {
        "reps": len(reps),
        "accounts": len(accounts),
        "deals_total": len(deals),
        "deals_closed": int((deals["is_open"] == 0).sum()),
        "deals_open": int((deals["is_open"] == 1).sum()),
        "activities": len(activities),
        "monthly_rows": len(monthly_revenue),
        "db_path": str(db_path),
        "csv_path": str(csv_path),
    }


if __name__ == "__main__":
    summary = generate_database()
    print("Generated RevPulse AI CRM database:", summary)
