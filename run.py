"""One-command launcher for RevPulse AI.

Usage:
    python run.py
"""
from __future__ import annotations

import os
import uvicorn

from src.config import DB_PATH, METRICS_PATH
from src.train_and_eval import main as train_main


def main() -> None:
    if not DB_PATH.exists() or not METRICS_PATH.exists():
        print("First run detected — generating CRM dataset and training ML models...")
        train_main(regenerate_db=True)

    host = os.getenv("REVPULSE_HOST", "127.0.0.1")
    port = int(os.getenv("REVPULSE_PORT", "8000"))
    print(f"\nRevPulse AI running at http://{host}:{port}")
    print("Press CTRL+C to stop.\n")
    uvicorn.run("app.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
