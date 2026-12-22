# RevPulse AI — Revenue Forecasting & Deal-Risk Intelligence Platform

An end-to-end **AI + Sales Revenue Intelligence** web application built for **final-year AI & Data Science** portfolios. It combines time-series revenue forecasting, calibrated deal-risk classification, IsolationForest anomaly detection, What-If pipeline simulation, and a **safe read-only Text-to-SQL ("Ask CRM")** assistant backed by a relational SQLite CRM database.

> Works **100% offline with zero API keys required** — and supports an optional `GEMINI_API_KEY` or `OPENAI_API_KEY` upgrade for live LLM-generated SQL.

---

## Key Features

1. **Overview & AI Revenue Forecast**
   - Tracks Q4 2026 MTD bookings, quota attainment gap, YoY growth, open pipeline, and AI-weighted revenue.
   - Interactive SVG forecast chart with **80% / 95% confidence bands**, **quota target line**, **3M naive baseline toggle**, and hover tooltips across 24 historical months + 6-month H1 2027 forecast.
   - Stage-level pipeline funnel, segment exposure table, and regional win-rate chart.

2. **Deal-Risk Radar & Explainable Inspection Drawer**
   - Multi-filter table (Segment, Region, Stage, Risk Tier, Anomalies Only, live search, dynamic sorting) over 220 active deals.
   - Slide-out **Deal Inspection Drawer** with **signed risk-factor point attributions** (`+pts` risk vs `-pts` strength), IsolationForest anomaly flags, account context, CRM activity timeline, **next-best sales action**, and a **copy-ready follow-up email draft**.

3. **Ask CRM (Safe Read-Only Text-to-SQL)**
   - Plain-English sales Q&A compiled to validated `SELECT` SQLite queries executed in **read-only URI mode (`mode=ro`)**.
   - Auto-generates an insight banner, syntax-styled SQL query (Copy SQL), interactive chart, and table with **CSV export**.
   - Built-in security guardrail blocks DDL/DML/comment/stacked-statement injections (try clicking **Test SQL Guardrail: DROP TABLE**).

4. **What-If Forecast Simulator**
   - Live sliders for win-rate shift, average deal-size uplift, sales-cycle reduction (Q1 pull-in), and high-risk deal recovery.
   - Recomputes Q4 2026 attainment gauge, segment comparison chart, and dollar-impact waterfall drivers in real time.

5. **ML Lab & Evaluation**
   - Chronological 5-month holdout forecasting benchmark, 5-fold CV deal-risk model comparison, live **ROC Curve SVG**, **Confusion Matrix**, risk distribution histogram, top predictive features, top **IsolationForest anomalies**, and relational SQLite schema reference.

---

## Architecture

```mermaid
flowchart LR
    A["Synthetic B2B CRM Generator\n(src/data_generator.py)"] --> B[("SQLite CRM DB\n1,333 deals · 4,171 activities")]
    B --> C["ML Engine\n(src/ml_engine.py)"]
    C --> D["Forecast Ensemble\n(Seasonal Trend + Holt + Ridge)"]
    C --> E["Deal-Risk Classifier\n(LogReg · RF · GB + 5-fold CV)"]
    C --> F["IsolationForest\nAnomaly Detector"]
    C -->|"Persists deal_predictions"| B
    B --> G["Safe Read-Only Text-to-SQL\n(src/text_to_sql.py · mode=ro)"]
    B & D & E & F & G --> H["FastAPI REST API\n(app/main.py)"]
    H --> I["Zero-Dep SaaS Dashboard\n(Vanilla JS + SVG Charts)"]
```

---

## Verified Model Benchmarks

Run `python -m src.train_and_eval` to reproduce every metric below on the deterministic seed (`SEED = 42`).

### 1. Revenue Forecasting (5-Month Chronological Holdout: `2026-07` – `2026-11`)

| Model | Role | MAPE | RMSE | MAE | R² |
| --- | --- | ---: | ---: | ---: | ---: |
| Moving Avg Baseline (3M) | Baseline | 19.70% | \$690,687 | \$491,900 | -0.029 |
| Seasonal Trend Regression | Statistical | 23.05% | \$603,771 | \$521,321 | 0.214 |
| Damped Holt Seasonal | Time-Series | 22.42% | \$612,435 | \$529,658 | 0.191 |
| Ridge Calendar ML | ML | 22.04% | \$603,733 | \$515,162 | 0.214 |
| **RevPulse AI Ensemble** | **Champion** | **21.23%** | **\$598,742** | **\$496,222** | **0.227** |

> **Why this matters in interviews:** Every individual model struggles slightly with monthly Enterprise deal lumpiness, yet the ensemble achieves a **13.3% RMSE reduction** over the 3-month moving-average baseline (`$598,742` vs `$690,687`) and lifts R² from `-0.029` to `+0.227` with zero future leakage.

### 2. Deal-Risk Classification (1,113 Closed Deals · Stratified Holdout + 5-Fold CV)

| Model | Holdout AUC | 5-Fold CV AUC | PR-AUC | F1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **0.860** | **0.863** | **0.885** | **0.835** | **0.146** |
| Random Forest | 0.845 | 0.844 | 0.870 | 0.827 | 0.155 |
| Gradient Boosting | 0.834 | 0.835 | 0.864 | 0.819 | 0.162 |

> **Key ML decision:** Regularized **Logistic Regression** outperformed both tree ensembles on 5-fold CV ROC-AUC (`0.863`) and Brier probability calibration (`0.146`), while enabling exact, transparent per-deal log-odds risk factor explanations.

### 3. Open Pipeline Snapshot (`2026-12-22`)
- **220 open deals** scored and persisted in `deal_predictions`
- **86 High-Risk deals** (**\$11.31M** exposed)
- **12 pipeline anomalies** flagged by `IsolationForest` (heavy discounting, stage stalls, close-date pushes)

---

## Quick Start (Run Locally on Your Laptop)

### Prerequisites
- Python **3.10+** (works on Windows, macOS, and Linux — no Node.js or Docker required)

### Installation & Launch

```bash
# 1. Open the project folder
cd revpulse-ai

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the one-command launcher (builds DB + trains models if missing)
python run.py
```

Open **http://127.0.0.1:8000** in your browser.

### Optional CLI Commands

```bash
# Rebuild CRM database and retrain all ML models + print benchmarks
python -m src.train_and_eval

# Run exploratory data analysis & feature correlations
python notebooks/eda_and_modeling.py

# Run automated pytest suite (DB integrity, ML metrics, API routes, SQL guardrails)
python -m pytest -v
```

### Optional: Enable Live LLM Text-to-SQL
Copy `.env.example` to `.env` and add either `GEMINI_API_KEY` or `OPENAI_API_KEY`. When blank, RevPulse AI automatically runs its built-in deterministic safe SQL engine. All LLM-generated queries still pass through `validate_safe_sql()` and execute on SQLite in read-only `mode=ro`.

---

## Project Structure

```text
revpulse-ai/
├── run.py                      # One-command launcher
├── requirements.txt            # Lightweight Python dependencies
├── .env.example                # Optional LLM key template
├── README.md                   # Documentation, benchmarks & resume bullets
├── LINKEDIN_POST.md            # Ready-to-post LinkedIn caption, carousel & demo script
├── src/
│   ├── config.py               # Central paths & domain constants
│   ├── data_generator.py       # Deterministic synthetic B2B SaaS CRM generator
│   ├── ml_engine.py            # Forecast ensemble, classifiers, explainability & anomalies
│   ├── text_to_sql.py          # Safe read-only Text-to-SQL engine (+ optional LLM hook)
│   └── train_and_eval.py       # End-to-end training & metrics CLI
├── app/
│   ├── main.py                 # FastAPI backend API & static server
│   ├── schemas.py              # Pydantic request validation
│   └── static/                 # Zero-dependency HTML, Vanilla CSS & interactive SVG JS UI
├── data/
│   ├── crm_revenue.db          # Relational SQLite CRM database
│   └── raw_deals_export.csv    # Exported deals CSV for Excel / Jupyter
├── models/
│   ├── metrics.json            # Reproduced holdout & CV evaluation metrics
│   └── *.joblib                # Serialized trained model bundles
├── notebooks/
│   └── eda_and_modeling.py     # Feature correlation & EDA walkthrough
└── tests/
    └── test_revpulse.py        # 7 automated tests (including SQL injection blocking)
```

---

## Resume Bullet Points (Copy-Paste Ready)

Pick 2–3 bullets tailored to your target role:

- **Built RevPulse AI**, an end-to-end B2B Revenue Forecasting & Deal-Risk Intelligence platform (**Python, FastAPI, scikit-learn, SQLite, JS/SVG**), modeling **1,333 deals** and **4,171 CRM activities** across 6 relational tables.
- Engineered a **time-series revenue forecasting ensemble** (Seasonal Trend + Damped Holt + Ridge Calendar ML) with **80%/95% prediction intervals**, reducing 5-month chronological holdout RMSE by **13.3%** vs. a 3-month baseline (`$598K` vs. `$691K`, R² = `0.227`).
- Trained and compared **Logistic Regression, Random Forest, and Gradient Boosting** deal-win classifiers using 5-fold CV; deployed the best-calibrated model (**ROC-AUC `0.860`, CV-AUC `0.863`, Brier `0.146`**) with per-deal signed risk-factor attribution and **IsolationForest** anomaly detection (**12 outliers, \$11.3M high-risk flagged**).
- Developed **Ask CRM**, a **safe read-only Text-to-SQL assistant** (`SELECT`-only validation + SQLite `mode=ro`) with automated CSV export and interactive chart generation, backed by a **7-test `pytest` suite** covering ML bounds, API contracts, and SQL-injection defense.

---

## License
MIT — free to customize, showcase, and deploy in your personal portfolio.
