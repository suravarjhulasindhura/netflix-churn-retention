from fastapi.testclient import TestClient

from churn_retention.api import app

client = TestClient(app)

LAPSING_PRICE_HIKE = {
    "subscriber_id": "test-001",
    "region": "us_canada",
    "plan": "basic_with_ads",
    "monthly_price": 7.99,
    "tenure_months": 3,
    "signup_channel": "free_trial_promo",
    "payment_method": "credit_card",
    "profiles_active": 1,
    "devices_used": 1,
    "watch_hours_30d": 1.5,
    "watch_hours_prev_30d": 9.0,
    "engagement_trend": -1.3,
    "days_since_last_watch": 21,
    "distinct_titles_30d": 1,
    "completed_series_30d": 1,
    "originals_share": 0.2,
    "payment_failures_90d": 0,
    "support_contacts_90d": 1,
    "recent_price_increase": 1,
    "extra_member_prompt": 0,
}

LOYAL = {
    **LAPSING_PRICE_HIKE,
    "subscriber_id": "test-002",
    "plan": "premium",
    "monthly_price": 24.99,
    "tenure_months": 60,
    "signup_channel": "organic",
    "profiles_active": 4,
    "devices_used": 5,
    "watch_hours_30d": 70.0,
    "watch_hours_prev_30d": 65.0,
    "engagement_trend": 0.07,
    "days_since_last_watch": 0,
    "distinct_titles_30d": 18,
    "completed_series_30d": 0,
    "originals_share": 0.6,
    "support_contacts_90d": 0,
    "recent_price_increase": 0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_score_shape_and_ranges():
    body = client.post("/score", json=LAPSING_PRICE_HIKE).json()
    assert 0 <= body["churn_probability_30d"] <= 1
    assert body["recommended_action"] in {"none", "discount", "nudge"}
    assert set(body["expected_gain_usd"]) == {"none", "discount", "nudge"}
    assert body["expected_gain_usd"]["none"] == 0
    assert len(body["top_reasons"]) >= 1


def test_risky_subscriber_scores_above_loyal_one():
    risky, loyal = client.post("/score/batch", json=[LAPSING_PRICE_HIKE, LOYAL]).json()
    assert risky["churn_probability_30d"] > 3 * loyal["churn_probability_30d"]
    assert risky["risk_band"] == "high" and loyal["risk_band"] == "low"


def test_invalid_input_rejected():
    r = client.post("/score", json={**LAPSING_PRICE_HIKE, "plan": "platinum"})
    assert r.status_code == 422
