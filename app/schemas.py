"""Pydantic request schemas for RevPulse AI REST API."""
from pydantic import BaseModel, Field


class AskCRMRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=400)


class WhatIfRequest(BaseModel):
    win_rate_delta_pct: float = Field(0.0, ge=-15.0, le=20.0)
    deal_size_delta_pct: float = Field(0.0, ge=-20.0, le=30.0)
    cycle_reduction_pct: float = Field(0.0, ge=0.0, le=45.0)
    at_risk_recovery_pct: float = Field(0.0, ge=0.0, le=65.0)
