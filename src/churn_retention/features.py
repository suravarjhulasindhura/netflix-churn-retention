"""Feature definitions shared by training, the notebook and the scoring API."""
from __future__ import annotations

import pandas as pd

CATEGORICAL = ["region", "plan", "signup_channel", "payment_method"]
NUMERIC = [
    "monthly_price",
    "tenure_months",
    "profiles_active",
    "devices_used",
    "watch_hours_30d",
    "watch_hours_prev_30d",
    "engagement_trend",
    "days_since_last_watch",
    "distinct_titles_30d",
    "completed_series_30d",
    "originals_share",
    "payment_failures_90d",
    "support_contacts_90d",
    "recent_price_increase",
    "extra_member_prompt",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "churned_30d"

CATEGORY_LEVELS = {
    "region": ["us_canada", "emea", "latam", "apac"],
    "plan": ["basic_with_ads", "standard", "premium"],
    "signup_channel": ["organic", "free_trial_promo", "partner_bundle"],
    "payment_method": ["credit_card", "debit_card", "paypal", "gift_card", "partner_billing"],
}

# Plain-language labels used for per-subscriber "reason codes".
REASON_LABELS = {
    "watch_hours_30d": "Low viewing in the last 30 days",
    "watch_hours_prev_30d": "Low viewing the month before",
    "engagement_trend": "Viewing is falling month over month",
    "days_since_last_watch": "Has not watched recently",
    "distinct_titles_30d": "Watching few different titles",
    "completed_series_30d": "Just finished a series",
    "payment_failures_90d": "Recent failed payments",
    "support_contacts_90d": "Recent contacts with customer support",
    "recent_price_increase": "Received a price increase",
    "extra_member_prompt": "Asked to pay for an extra member",
    "tenure_months": "New subscriber",
    "monthly_price": "Price paid",
    "plan": "Plan type",
    "signup_channel": "How they signed up",
    "payment_method": "Payment method",
    "region": "Region",
    "profiles_active": "Few active profiles",
    "devices_used": "Few devices",
    "originals_share": "Watches few originals",
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix: fixed column order and fixed category levels."""
    X = df[FEATURES].copy()
    for col in CATEGORICAL:
        X[col] = pd.Categorical(X[col], categories=CATEGORY_LEVELS[col])
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col])
    return X
