"""Uplift (treatment-effect) modeling for retention offers.

A churn model answers "who is likely to cancel?". A retention budget needs a
different answer: "whose decision will this offer actually change?". With a
randomized test, a T-learner fits one churn model per arm and compares their
predictions for the same subscriber.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURES
from .models import build_lgbm
from .simulate import ACTIONS


class TLearner:
    """One gradient-boosted churn model per action; uplift = P(churn | none) - P(churn | action)."""

    def __init__(self, **lgbm_overrides):
        params = dict(n_estimators=300, num_leaves=7, min_child_samples=200, learning_rate=0.03)
        params.update(lgbm_overrides)
        self.params = params
        self.models: dict[str, object] = {}

    def fit(self, X: pd.DataFrame, action: pd.Series, y: pd.Series) -> "TLearner":
        for a in ACTIONS:
            mask = (action == a).to_numpy()
            self.models[a] = build_lgbm(**self.params).fit(X.loc[mask, FEATURES], y[mask])
        return self

    def predict_churn(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {f"p_churn_{a}": m.predict_proba(X[FEATURES])[:, 1] for a, m in self.models.items()}, index=X.index
        )


def uplift_curve(uplift_score, action, y, arm: str, control: str = "none", n_bins: int = 20) -> pd.DataFrame:
    """Cumulative churn prevented when an arm is given to the top-scored share of subscribers.

    Uses only randomized subscribers in ``arm`` and ``control``. At each cut-off
    the effect is (control churn rate - arm churn rate) among the top-scored
    subscribers, scaled to the number of subscribers targeted.
    """
    score = np.asarray(uplift_score)
    action, y = np.asarray(action), np.asarray(y)
    keep = np.isin(action, [arm, control])
    score, action, y = score[keep], action[keep], y[keep]
    order = np.argsort(-score, kind="stable")
    action, y = action[order], y[order]
    rows = []
    n = len(y)
    for frac in np.linspace(0, 1, n_bins + 1)[1:]:
        k = int(round(frac * n))
        a, yy = action[:k], y[:k]
        t, c = a == arm, a == control
        if t.sum() == 0 or c.sum() == 0:
            continue
        effect = yy[c].mean() - yy[t].mean()
        rows.append({"share_targeted": frac, "churn_prevented_per_100_targeted": 100 * effect, "cum_prevented_share": effect * frac})
    return pd.DataFrame(rows)
