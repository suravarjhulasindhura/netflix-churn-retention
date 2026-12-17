"""Churn-risk models, evaluation metrics and per-subscriber reason codes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, FEATURES, NUMERIC, REASON_LABELS

LGBM_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=7,
    verbose=-1,
)


def build_lgbm(**overrides) -> LGBMClassifier:
    return LGBMClassifier(**{**LGBM_PARAMS, **overrides})


def build_logistic() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """A simple business rule many teams start with: inactive for 14+ days or a failed payment."""
    return ((df["days_since_last_watch"] >= 14) | (df["payment_failures_90d"] > 0)).astype(float).to_numpy()


def top_k_lift(y, p, k: float = 0.1) -> tuple[float, float]:
    """Churn rate in the top ``k`` share of scores divided by the overall rate, and the share of churners captured."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p), kind="stable")
    n_top = int(np.ceil(k * len(y)))
    top = y[order[:n_top]]
    return float(top.mean() / y.mean()), float(top.sum() / y.sum())


def evaluate(y, p) -> dict:
    lift, capture = top_k_lift(y, p, 0.1)
    out = {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "top10_lift": lift,
        "top10_capture": capture,
    }
    if np.unique(p).size > 2:
        out["brier"] = brier_score_loss(y, p)
    return out


def bootstrap_auc_ci(y, p, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        stats.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def reason_codes(model: LGBMClassifier, X: pd.DataFrame, k: int = 3) -> list[list[str]]:
    """Top ``k`` features pushing each subscriber's churn risk up (TreeSHAP contributions from LightGBM)."""
    contrib = model.booster_.predict(X[FEATURES], pred_contrib=True)[:, :-1]  # last column is the bias term
    out = []
    for row in contrib:
        top = np.argsort(-row)[:k]
        out.append([REASON_LABELS.get(FEATURES[j], FEATURES[j]) for j in top if row[j] > 0])
    return out


def mean_abs_contributions(model: LGBMClassifier, X: pd.DataFrame) -> pd.Series:
    contrib = model.booster_.predict(X[FEATURES], pred_contrib=True)[:, :-1]
    return pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES).sort_values(ascending=False)
