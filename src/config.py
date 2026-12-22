"""Central configuration and filesystem paths for RevPulse AI."""
from pathlib import Path
from datetime import date

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = DATA_DIR / "crm_revenue.db"
DEALS_CSV_PATH = DATA_DIR / "raw_deals_export.csv"
METRICS_PATH = MODELS_DIR / "metrics.json"
DEAL_RISK_MODEL_PATH = MODELS_DIR / "deal_risk_model.joblib"
ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_model.joblib"
FORECAST_MODEL_PATH = MODELS_DIR / "forecast_model.joblib"

# Deterministic anchor date for reproducible synthetic CRM snapshots
AS_OF_DATE = date(2026, 12, 22)
CURRENT_QUARTER_LABEL = "Q4 2026"
CURRENT_QUARTER_MONTHS = ("2026-10", "2026-11", "2026-12")
HISTORY_START_YEAR = 2025
HISTORY_MONTHS = 24  # 2025-01 through 2026-12
FORECAST_HORIZON = 6  # 2027-01 through 2027-06

SEED = 42

SEGMENTS = ("Enterprise", "Mid-Market", "SMB")
REGIONS = ("North America", "EMEA", "APAC", "LATAM")
OPEN_STAGES = ("Prospecting", "Discovery", "Proposal", "Negotiation")
STAGE_ORDER = {
    "Prospecting": 1,
    "Discovery": 2,
    "Proposal": 3,
    "Negotiation": 4,
    "Closed Won": 5,
    "Closed Lost": 6,
}

# Expected typical days inside each open stage (used for stall ratio features)
STAGE_BENCHMARK_DAYS = {
    "Prospecting": 12.0,
    "Discovery": 18.0,
    "Proposal": 16.0,
    "Negotiation": 14.0,
}

DEFAULT_STAGE_PROBABILITY = {
    "Prospecting": 0.14,
    "Discovery": 0.30,
    "Proposal": 0.54,
    "Negotiation": 0.78,
}

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
