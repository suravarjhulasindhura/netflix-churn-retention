"""Train the churn-risk and uplift models, track runs in MLflow, and save the artifacts the API serves.

Usage (from the repo root):
    python -m churn_retention.train            # with PYTHONPATH=src, or after `pip install -e .`

Train month: October 2026 snapshot. Test month: November 2026 (out of time, after a wider price increase).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from .features import FEATURES, TARGET, prepare
from .models import bootstrap_auc_ci, build_lgbm, build_logistic, evaluate, rule_score
from .uplift import TLearner

ROOT = Path(__file__).resolve().parents[2]


def load(month: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / f"subscribers_{month}.csv.gz")


def train_and_log(tracking_uri: str | None = None, experiment: str = "netflix-churn-retention") -> pd.DataFrame:
    """Fit three churn-risk candidates plus the uplift model, log each to MLflow, and save the winners."""
    mlflow.set_tracking_uri(tracking_uri or f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment(experiment)

    train, test = load("2026_10"), load("2026_11")
    # The risk model predicts churn with no offer, so it learns only from the randomized control group.
    tr, te = train[train["offer"] == "none"], test[test["offer"] == "none"]
    X_tr, X_te = prepare(tr), prepare(te)

    rows = []
    candidates = {"rule_inactive_or_failed_payment": None, "logistic_regression": build_logistic(), "lightgbm": build_lgbm()}
    fitted = {}
    for name, model in candidates.items():
        with mlflow.start_run(run_name=name):
            if model is None:
                p = rule_score(te)
                mlflow.log_param("rule", "days_since_last_watch >= 14 OR payment_failures_90d > 0")
            else:
                model.fit(X_tr, tr[TARGET])
                p = model.predict_proba(X_te)[:, 1]
                fitted[name] = model
                if name == "lightgbm":
                    mlflow.log_params({k: v for k, v in model.get_params().items() if v is not None})
            metrics = evaluate(te[TARGET], p)
            lo, hi = bootstrap_auc_ci(te[TARGET], p, n_boot=300)
            metrics.update({"roc_auc_ci_low": lo, "roc_auc_ci_high": hi})
            mlflow.log_params({"train_month": "2026-10", "test_month": "2026-11", "n_train": len(tr), "n_test": len(te)})
            mlflow.log_metrics(metrics)
            rows.append({"model": name, **metrics})

    with mlflow.start_run(run_name="uplift_t_learner"):
        uplift = TLearner().fit(prepare(train), train["offer"], train[TARGET])
        mlflow.log_params({f"uplift_{k}": v for k, v in uplift.params.items()})
        mlflow.log_param("arms", "none, discount, nudge")

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(fitted["lightgbm"], out / "churn_risk_lgbm.joblib")
    joblib.dump(uplift, out / "uplift_t_learner.joblib")
    risk_test = fitted["lightgbm"].predict_proba(X_te)[:, 1]
    thresholds = {"high": float(pd.Series(risk_test).quantile(0.9)), "medium": float(pd.Series(risk_test).quantile(0.7))}
    (out / "metadata.json").write_text(
        json.dumps({"features": FEATURES, "train_month": "2026-10", "risk_band_thresholds": thresholds}, indent=2)
    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI (default: local sqlite file)")
    args = parser.parse_args()
    print(train_and_log(args.tracking_uri).round(4).to_string(index=False))
