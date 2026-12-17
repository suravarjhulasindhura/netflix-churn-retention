"""Offer economics: which save offer (if any) is worth sending to each subscriber.

Every number here is an explicit, adjustable assumption. The notebook runs a
sensitivity analysis over the most uncertain ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulate import ACTIONS, ASSIGNMENT_PROB


@dataclass(frozen=True)
class OfferEconomics:
    contribution_margin: float = 0.45  # share of the subscription price left after content and delivery costs
    horizon_months: float = 6.0  # months of margin a saved subscriber is expected to keep paying
    discount_share: float = 0.50  # the discount offer is 50% off next month
    nudge_cost: float = 0.05  # cost of sending a personalized content nudge (USD)

    def value_if_retained(self, price) -> np.ndarray:
        return np.asarray(price) * self.contribution_margin * self.horizon_months

    def cost(self, action: str, price, p_churn) -> np.ndarray:
        """Expected cost of an action. The discount is only paid by subscribers who stay."""
        price, p_churn = np.asarray(price, float), np.asarray(p_churn, float)
        if action == "discount":
            return self.discount_share * price * (1 - p_churn)
        if action == "nudge":
            return np.full_like(price, self.nudge_cost)
        return np.zeros_like(price)


def expected_profit(p_churn: pd.DataFrame, price, econ: OfferEconomics) -> pd.DataFrame:
    """Expected profit of each action per subscriber, relative to sending nothing.

    ``p_churn`` needs columns ``p_churn_none``, ``p_churn_discount``, ``p_churn_nudge``.
    """
    value = econ.value_if_retained(price)
    base = (1 - p_churn["p_churn_none"].to_numpy()) * value
    out = {}
    for a in ACTIONS:
        p = p_churn[f"p_churn_{a}"].to_numpy()
        out[a] = (1 - p) * value - econ.cost(a, price, p) - base
    return pd.DataFrame(out, index=p_churn.index)


def best_action(p_churn: pd.DataFrame, price, econ: OfferEconomics) -> np.ndarray:
    gain = expected_profit(p_churn, price, econ)
    return gain.columns.to_numpy()[np.argmax(gain.to_numpy(), axis=1)]


def true_policy_value(actions, df: pd.DataFrame, econ: OfferEconomics) -> float:
    """Average profit per subscriber vs. no offers, using the simulator's true probabilities (oracle check)."""
    truth = df[[f"_true_p_churn_{a}" for a in ACTIONS]].rename(columns=lambda c: c.replace("_true_", ""))
    gain = expected_profit(truth, df["monthly_price"], econ)
    actions = np.asarray(actions)
    return float(np.mean(gain.to_numpy()[np.arange(len(df)), [ACTIONS.index(a) for a in actions]]))


def realized_profit(df: pd.DataFrame, econ: OfferEconomics) -> np.ndarray:
    """Profit actually realized by each subscriber under the offer they received in the randomized test."""
    stayed = 1 - df["churned_30d"].to_numpy()
    price = df["monthly_price"].to_numpy()
    value = econ.value_if_retained(price) * stayed
    cost = np.where(
        df["offer"] == "discount",
        econ.discount_share * price * stayed,
        np.where(df["offer"] == "nudge", econ.nudge_cost, 0.0),
    )
    return value - cost


def ipw_policy_value(actions, df: pd.DataFrame, econ: OfferEconomics, n_boot: int = 300, seed: int = 0) -> dict:
    """Off-policy estimate of a targeting policy from the randomized test (no simulator truth needed).

    Subscribers whose random offer matches what the policy would have sent stand
    in for everyone the policy would treat that way (inverse-propensity
    weighting, self-normalized). The result is profit per subscriber relative to
    sending no offers, with a bootstrap 95% interval.
    """
    actions = np.asarray(actions)
    received = df["offer"].to_numpy()
    y = realized_profit(df, econ)
    e = np.array([ASSIGNMENT_PROB[a] for a in received])

    def estimate(idx):
        w_pol = (received[idx] == actions[idx]) / e[idx]
        w_none = (received[idx] == "none") / e[idx]
        return np.sum(w_pol * y[idx]) / np.sum(w_pol) - np.sum(w_none * y[idx]) / np.sum(w_none)

    all_idx = np.arange(len(df))
    rng = np.random.default_rng(seed)
    boots = [estimate(rng.integers(0, len(df), len(df))) for _ in range(n_boot)]
    return {"estimate": float(estimate(all_idx)), "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5))}
