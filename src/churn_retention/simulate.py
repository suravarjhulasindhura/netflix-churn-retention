"""Simulated subscriber snapshots for a video-streaming service.

Real subscriber-level churn data from a streaming company is not public, so this
module generates a realistic, fully documented stand-in. Each snapshot is one
month: features describe the subscriber at the snapshot date, and the label says
whether they cancelled in the following 30 days.

Each snapshot also contains a randomized retention test: 50% of subscribers got
no offer (control), 25% got a 50%-off-next-month discount, and 25% got a
personalized "new season / what to watch next" content nudge. Randomization is
what makes it possible to measure what each offer actually changes.

Because the data is simulated, the true churn probability of every subscriber
under every action is known. Those columns start with ``_true_`` and are used
only for an oracle check of the estimates, never as model features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLANS = ["basic_with_ads", "standard", "premium"]
PLAN_PRICE_USD = {"basic_with_ads": 7.99, "standard": 17.99, "premium": 24.99}
REGIONS = ["us_canada", "emea", "latam", "apac"]
REGION_PRICE_FACTOR = {"us_canada": 1.0, "emea": 0.9, "latam": 0.55, "apac": 0.6}
ACTIONS = ["none", "discount", "nudge"]
ASSIGNMENT_PROB = {"none": 0.5, "discount": 0.25, "nudge": 0.25}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_snapshot(n: int, month: str, seed: int, price_increase_share: float) -> pd.DataFrame:
    """Generate one monthly snapshot of ``n`` subscribers.

    ``price_increase_share`` is the share of eligible subscribers (US/Canada and
    EMEA, not billed through a partner bundle) who received a price-increase
    notice in the previous 60 days. Changing it between months creates the kind
    of drift a real model faces after a pricing change.
    """
    rng = np.random.default_rng(seed)

    region = rng.choice(REGIONS, n, p=[0.40, 0.30, 0.15, 0.15])
    plan = rng.choice(PLANS, n, p=[0.35, 0.45, 0.20])
    monthly_price = np.round(
        np.array([PLAN_PRICE_USD[p] for p in plan]) * np.array([REGION_PRICE_FACTOR[r] for r in region]), 2
    )

    is_new = rng.random(n) < 0.25
    tenure = np.where(is_new, rng.integers(1, 7, n), 1 + rng.gamma(2.0, 15.0, n))
    tenure_months = np.clip(np.round(tenure), 1, 120).astype(int)

    signup_channel = rng.choice(["organic", "free_trial_promo", "partner_bundle"], n, p=[0.6, 0.2, 0.2])
    bundle = signup_channel == "partner_bundle"
    payment_method = np.where(
        bundle,
        "partner_billing",
        rng.choice(["credit_card", "debit_card", "paypal", "gift_card"], n, p=[0.55, 0.2, 0.15, 0.10]),
    )

    profiles_active = np.clip(
        rng.poisson(np.where(plan == "premium", 2.6, np.where(plan == "standard", 1.8, 1.2))) + 1, 1, 5
    )
    devices_used = np.clip(profiles_active + rng.integers(-1, 3, n), 1, 6)

    # Engagement: a latent taste for the catalogue, higher for long-tenured and multi-profile homes.
    latent = rng.normal(0, 1, n) + 0.15 * np.log(tenure_months) + 0.1 * (profiles_active - 1)
    watch_hours_prev_30d = rng.gamma(2.0, 10.0 * np.exp(0.6 * latent), n)
    completed_series_30d = (rng.random(n) < 0.25).astype(int)
    trend = rng.normal(0, 0.35, n) - 0.35 * completed_series_30d
    watch_hours_30d = np.round(watch_hours_prev_30d * np.exp(trend) * rng.lognormal(0, 0.15, n), 1)
    watch_hours_prev_30d = np.round(watch_hours_prev_30d, 1)
    engagement_trend = np.round(np.log1p(watch_hours_30d) - np.log1p(watch_hours_prev_30d), 3)
    days_since_last_watch = np.clip(
        np.round(rng.exponential(30.0 / (1.0 + watch_hours_30d / 3.0))), 0, 60
    ).astype(int)
    distinct_titles_30d = rng.poisson(1 + watch_hours_30d / 4.0)
    originals_share = np.round(rng.beta(2, 3, n), 2)

    payment_failures_90d = rng.poisson(np.where(np.isin(payment_method, ["gift_card", "debit_card"]), 0.35, 0.12))
    support_contacts_90d = rng.poisson(0.3 + 0.5 * payment_failures_90d)

    eligible_for_increase = np.isin(region, ["us_canada", "emea"]) & ~bundle
    recent_price_increase = (eligible_for_increase & (rng.random(n) < price_increase_share)).astype(int)
    extra_member_prompt = (rng.random(n) < 0.08).astype(int)  # asked to pay for an out-of-household member

    hours = watch_hours_30d
    low_eng = (hours < 10).astype(float)
    basic = (plan == "basic_with_ads").astype(float)
    new_sub = (tenure_months <= 6).astype(float)

    # Voluntary churn (the subscriber decides to cancel).
    logit_vol = (
        -1.9
        + 0.9 * (hours < 2)
        - 0.35 * np.log1p(hours)
        + 0.03 * days_since_last_watch
        - 0.8 * engagement_trend
        + 0.5 * completed_series_30d * (engagement_trend < 0)
        + 0.6 * recent_price_increase
        + 0.5 * recent_price_increase * low_eng
        + 0.25 * support_contacts_90d
        - 0.25 * np.log(tenure_months)
        + 0.5 * ((signup_channel == "free_trial_promo") & (tenure_months <= 3))
        - 0.9 * bundle
        + 0.3 * basic
        - 0.15 * (profiles_active - 1)
        + 0.7 * extra_member_prompt
        - 0.6 * originals_share
    )
    # Involuntary churn (failed payments the subscriber never fixes). Offers cannot prevent it.
    p_invol = _sigmoid(-5.2 + 1.5 * payment_failures_90d + 0.8 * (payment_method == "gift_card"))

    # Heterogeneous offer effects on the voluntary-churn log-odds (negative = fewer cancellations).
    price_sensitive = (
        0.15 + 0.9 * recent_price_increase + 0.4 * basic + 0.4 * new_sub + 0.3 * np.isin(region, ["latam", "apac"])
    )
    effect_discount = -price_sensitive * np.where(hours < 20, 1.0, 0.3)
    effect_nudge = -(0.05 + 0.8 * completed_series_30d + 0.5 * (engagement_trend < -0.3)) * np.where(
        days_since_last_watch < 30, 1.0, 0.4
    )
    effect_nudge = effect_nudge + 0.25 * (days_since_last_watch > 40)  # a reminder you are still paying

    def p_churn(delta):
        p_vol = _sigmoid(logit_vol + delta)
        return 1 - (1 - p_vol) * (1 - p_invol)

    p_none, p_disc, p_nudge = p_churn(0.0), p_churn(effect_discount), p_churn(effect_nudge)

    offer = rng.choice(ACTIONS, n, p=[ASSIGNMENT_PROB[a] for a in ACTIONS])
    p_assigned = np.select([offer == "none", offer == "discount"], [p_none, p_disc], p_nudge)
    churned_30d = (rng.random(n) < p_assigned).astype(int)

    # Among churners, label the type (as a billing system would record it).
    p_vol_assigned = 1 - (1 - p_assigned) / (1 - p_invol)
    share_invol = p_invol / (p_invol + p_vol_assigned + 1e-12)
    churn_type = np.where(churned_30d == 0, "", np.where(rng.random(n) < share_invol, "involuntary", "voluntary"))

    return pd.DataFrame(
        {
            "subscriber_id": [f"{month.replace('-', '')}-{i:06d}" for i in range(n)],
            "snapshot_month": month,
            "region": region,
            "plan": plan,
            "monthly_price": monthly_price,
            "tenure_months": tenure_months,
            "signup_channel": signup_channel,
            "payment_method": payment_method,
            "profiles_active": profiles_active,
            "devices_used": devices_used,
            "watch_hours_30d": watch_hours_30d,
            "watch_hours_prev_30d": watch_hours_prev_30d,
            "engagement_trend": engagement_trend,
            "days_since_last_watch": days_since_last_watch,
            "distinct_titles_30d": distinct_titles_30d,
            "completed_series_30d": completed_series_30d,
            "originals_share": originals_share,
            "payment_failures_90d": payment_failures_90d,
            "support_contacts_90d": support_contacts_90d,
            "recent_price_increase": recent_price_increase,
            "extra_member_prompt": extra_member_prompt,
            "offer": offer,
            "churned_30d": churned_30d,
            "churn_type": churn_type,
            "_true_p_churn_none": np.round(p_none, 5),
            "_true_p_churn_discount": np.round(p_disc, 5),
            "_true_p_churn_nudge": np.round(p_nudge, 5),
        }
    )


def generate(out_dir: str = "data", n: int = 80_000) -> None:
    """Write the two snapshots used in the project: October (train) and November (test).

    November follows a wider price-increase rollout, so the test month is
    deliberately different from the training month.
    """
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    simulate_snapshot(n, "2026-10", seed=101, price_increase_share=0.15).to_csv(
        out / "subscribers_2026_10.csv.gz", index=False
    )
    simulate_snapshot(n, "2026-11", seed=202, price_increase_share=0.45).to_csv(
        out / "subscribers_2026_11.csv.gz", index=False
    )


if __name__ == "__main__":
    generate()
