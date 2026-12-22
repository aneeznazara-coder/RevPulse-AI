# LinkedIn Showcase Kit — RevPulse AI

Use the ready-to-post caption, 6-slide carousel plan, and 60-second demo script below to showcase **RevPulse AI** on LinkedIn.

---

## 1. Ready-to-Post LinkedIn Caption

> Most AI sales demos stop at a wrapper around a chat prompt.  
> For my final-year **AI & Data Science** portfolio, I wanted to build something closer to what real RevOps & Sales Leaders actually pay for — with measurable ML rigor underneath.
>
> Introducing **RevPulse AI** — an end-to-end **Revenue Forecasting & Deal-Risk Intelligence** platform built with Python, FastAPI, scikit-learn, SQLite, and a custom interactive SVG dashboard.
>
> **What it does:**
> • **Time-Series Revenue Forecasting**: Ensemble (Seasonal Trend + Damped Holt + Ridge Calendar ML) with 80% / 95% confidence bands & quota tracking — cutting 5-month chronological holdout RMSE by **13.3%** vs. a 3-month baseline.
> • **Explainable Deal-Risk Scoring**: Compared Logistic Regression, Random Forest & Gradient Boosting on 1,113 closed deals (5-fold CV). Regularized Logistic Regression won on both **ROC-AUC (`0.863` CV)** and **Brier calibration (`0.146`)** — proving simpler, better-calibrated models often beat complex ensembles — and powers per-deal signed risk-factor attribution + follow-up email drafts.
> • **Pipeline Anomaly Detection**: `IsolationForest` flags the most unusual active deals (heavy discounting, stage stalls, close-date pushes) — catching **12 outliers** and **$11.3M in high-risk revenue**.
> • **Ask CRM (Safe Read-Only Text-to-SQL)**: Ask plain-English questions over SQLite (`mode=ro`) with automatic charts, CSV export, and built-in SQL-injection guardrails that block `DROP` / `DELETE` / `UPDATE`.
> • **What-If Simulator**: Interactive sliders to test how win-rate lift, deal sizing, cycle reduction, or rescuing stalled deals move Q4 quota attainment live.
>
> Every prediction is persisted back into SQLite, verified with automated `pytest` checks, and runs locally with **one command (`python run.py`) — zero API keys required**.
>
> Open to **Data Science / AI Engineer / Data Analyst** internships and full-time roles!  
> Feedback is always welcome — which metric or feature would you add next?
>
> #ArtificialIntelligence #DataScience #MachineLearning #SalesTech #RevOps #Python #FastAPI #PortfolioProject #OpenToWork

---

## 2. High-Engagement Carousel Slide Plan (5–6 Screenshots)

Take clean `1440×900` screenshots of each tab in your browser (`http://127.0.0.1:8000`) and pair them with short bold captions:

1. **Slide 1 (Hook / Overview & Forecast)**: Screenshot the KPI cards + Revenue Forecast chart with 80%/95% confidence bands & Quota line.
   - Caption: *"RevPulse AI: Forecasting Q4 Revenue & Flagging $11.3M in Deal Risk."*
2. **Slide 2 (Deal-Risk Radar + Slide-Out Drawer)**: Open a High-Risk Enterprise Anomaly deal drawer so the signed risk-factor bars & follow-up email draft are clearly visible.
   - Caption: *"Not just a black-box score — exact risk drivers + recommended next action."*
3. **Slide 3 (Ask CRM — Text-to-SQL)**: Screenshot the flagship *"Which enterprise deals are at risk in Q4 2026?"* result showing the insight banner, dark SQL block, and bar chart.
   - Caption: *"Plain English -> Read-Only SQLite Query -> Live Chart & CSV Export."*
4. **Slide 4 (SQL Guardrail Demo — Bonus Trust Signal)**: Click the red **Test SQL Guardrail: DROP TABLE** chip and screenshot the blocked state.
   - Caption: *"Security matters: DDL/DML & stacked SQL injection blocked automatically."*
5. **Slide 5 (What-If Simulator)**: Move sliders up (`+6%` win rate, `25%` risk recovery) and screenshot the updated Q4 quota attainment gauge.
   - Caption: *"Live Scenario Planning: What does +6% win rate do to Q4 quota?"*
6. **Slide 6 (ML Lab & Evaluation)**: Screenshot the Forecast Benchmark + Classifier Comparison + ROC Curve + Confusion Matrix.
   - Caption: *"Full ML transparency: Why Logistic Regression (CV AUC 0.863) beat tree models on calibration."*

---

## 3. 60-Second Screen-Recording Script

- **0:00–0:10**: *"Hey everyone, I built RevPulse AI — an end-to-end Revenue Forecasting & Deal-Risk platform for my final-year AI & Data Science portfolio."*
- **0:10–0:22**: *(Scroll Overview chart, toggle 3M Baseline & CI bands)* *"Here's our ensemble forecast across 24 months of bookings and a 6-month H1 2027 outlook with 80 and 95% confidence bands."*
- **0:22–0:34**: *(Open Deal-Risk Radar, click top Enterprise anomaly)* *"Every open deal gets a calibrated win probability, an IsolationForest anomaly flag, exact risk-factor attribution, and a copy-ready follow-up email."*
- **0:34–0:46**: *(Switch to Ask CRM, run query, then click DROP TABLE guardrail)* *"Sales managers can ask CRM questions in plain English — it compiles to verified read-only SQL, and blocks destructive queries automatically."*
- **0:46–0:55**: *(Switch to What-If Simulator, drag Win Rate slider)* *"Finally, the What-If simulator lets leaders stress-test how small win-rate or recovery lifts close the quarterly quota gap."*
- **0:55–1:00**: *(Show ML Lab briefly)* *"All benchmarks, ROC curves, and automated pytest tests live in the repo. Link in the comments!"*
