"""FastAPI scoring service: churn risk, reasons, and the most profitable retention action per subscriber.

Run locally:  uvicorn churn_retention.api:app --app-dir src --port 8000
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .features import prepare
from .models import reason_codes
from .policy import OfferEconomics, expected_profit

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"

risk_model = joblib.load(MODEL_DIR / "churn_risk_lgbm.joblib")
uplift_model = joblib.load(MODEL_DIR / "uplift_t_learner.joblib")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
ECON = OfferEconomics(horizon_months=12)

app = FastAPI(title="Subscriber churn & retention scoring", version="1.0.0")


class Subscriber(BaseModel):
    subscriber_id: str = "demo-0001"
    region: Literal["us_canada", "emea", "latam", "apac"]
    plan: Literal["basic_with_ads", "standard", "premium"]
    monthly_price: float = Field(gt=0)
    tenure_months: int = Field(ge=1)
    signup_channel: Literal["organic", "free_trial_promo", "partner_bundle"]
    payment_method: Literal["credit_card", "debit_card", "paypal", "gift_card", "partner_billing"]
    profiles_active: int = Field(ge=1, le=5)
    devices_used: int = Field(ge=1)
    watch_hours_30d: float = Field(ge=0)
    watch_hours_prev_30d: float = Field(ge=0)
    engagement_trend: float
    days_since_last_watch: int = Field(ge=0)
    distinct_titles_30d: int = Field(ge=0)
    completed_series_30d: int = Field(ge=0, le=1)
    originals_share: float = Field(ge=0, le=1)
    payment_failures_90d: int = Field(ge=0)
    support_contacts_90d: int = Field(ge=0)
    recent_price_increase: int = Field(ge=0, le=1)
    extra_member_prompt: int = Field(ge=0, le=1)


class Score(BaseModel):
    subscriber_id: str
    churn_probability_30d: float
    risk_band: Literal["low", "medium", "high"]
    top_reasons: list[str]
    recommended_action: Literal["none", "discount", "nudge"]
    expected_gain_usd: dict[str, float]


def score_frame(df: pd.DataFrame) -> list[Score]:
    X = prepare(df)
    risk = risk_model.predict_proba(X)[:, 1]
    reasons = reason_codes(risk_model, X)
    gains = expected_profit(uplift_model.predict_churn(X), df["monthly_price"], ECON)
    th = metadata["risk_band_thresholds"]
    out = []
    for i in range(len(df)):
        band = "high" if risk[i] >= th["high"] else "medium" if risk[i] >= th["medium"] else "low"
        g = gains.iloc[i]
        out.append(
            Score(
                subscriber_id=str(df["subscriber_id"].iloc[i]),
                churn_probability_30d=round(float(risk[i]), 4),
                risk_band=band,
                top_reasons=reasons[i],
                recommended_action=str(g.idxmax()),
                expected_gain_usd={k: round(float(v), 2) for k, v in g.items()},
            )
        )
    return out


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_train_month": metadata["train_month"]}


@app.post("/score", response_model=Score)
def score(subscriber: Subscriber) -> Score:
    return score_frame(pd.DataFrame([subscriber.model_dump()]))[0]


@app.post("/score/batch", response_model=list[Score])
def score_batch(subscribers: list[Subscriber]) -> list[Score]:
    return score_frame(pd.DataFrame([s.model_dump() for s in subscribers]))
