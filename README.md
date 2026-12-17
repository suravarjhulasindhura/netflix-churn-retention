# Subscriber Churn Prediction & Retention Targeting

**Company problem (Netflix):** subscription streaming lives and dies by churn. Every month a few percent of subscribers cancel, and retention teams can send save offers. But a discount is paid by every subscriber who would have stayed anyway, and some cancellations come from failed payments that no offer can fix. The real question is not just *who will leave*, but *whose decision an offer will actually change, and whether that is worth the cost*.

**This project** answers the three questions a retention lead would ask:
1. **Who** is likely to cancel in the next 30 days?
2. **Why**: what drives each subscriber's risk?
3. **Which save offer is worth it**, and for whom: a 50%-off month, a personalized content nudge, or nothing?

It ships as a working service: a **FastAPI** scoring endpoint (risk, reason codes, recommended action), a **Dockerfile**, and **MLflow** experiment tracking.

## Key results

All results are on the **November** snapshot, a month the models never saw, following a wider price increase (out-of-time test). Dollar figures are incremental profit per 100,000 subscribers per month, relative to sending no offers.

| | |
|---|---|
| **Churn-risk model** | LightGBM ROC AUC **0.762** (95% CI 0.752–0.771). The top 10% riskiest subscribers contain **39.5%** of all cancellations (**3.95× lift**), vs. **18.3%** for a simple inactivity/failed-payment rule |
| **Discount to everyone** | **−$458k**: the subsidy paid to subscribers who would have stayed dwarfs the saves |
| **Discount to the riskiest 20%** | **+$1k**, 95% CI −$26k to +$32k: at best break-even (true value in the simulation: −$12k) |
| **Content nudge to everyone** | **+$79k** (CI $25k–$137k) |
| **Uplift-targeted policy** | **+$90k** (CI $41k–$138k): nudge 69%, discount only 2%, no contact 30%. Reaches **91%** of the perfect-information ceiling in the simulation check |
| **Involuntary churn** | Failed payments cause **17%** of cancellations; offers cannot prevent them |
| **Real-data check** (IBM Telco, 7,043 customers) | Same modeling approach: LightGBM ROC AUC **0.846** vs. logistic regression **0.845** (5-fold CV) |

![Policy value](figures/04_policy_value.png)

## Recommendation

1. **Stop using discounts as the default save offer.** Aimed at everyone it loses about $458k per 100k subscribers a month; aimed at the riskiest 20% it is at best break-even.
2. **Adopt the uplift policy**, which is worth about **$90k per 100k subscribers per month**:
   - Send a $0.05 personalized content nudge to subscribers who just finished a series or whose viewing is slipping.
   - Send a discount only to the ~2% who are both price-sensitive and persuadable. These are mostly new, low-viewing subscribers who just received a price increase.
   - Send **nothing** to everyone else, including lapsed subscribers, for whom a reminder that they are still paying can backfire.
3. **Send failed-payment churn to payment recovery**, not marketing: card-updater services, smart retries and payment reminders.
4. **Keep a 10% randomized holdout** in every campaign, so uplift models can be retrained and policy value re-measured each month.

**What did *not* work as expected:**
- Ranking by churn risk found persuadable subscribers almost as well as ranking by predicted uplift (72% overlap in the top 10%; see the uplift curves below).
- The uplift policy's gain over "nudge everyone" (+$11k) is within the margin of error.
- Most of the value comes from choosing the *cheap* action and not paying discounts to people who would stay.
- On real Telco data, logistic regression matched LightGBM, so a simple model is a credible production choice.

![Sensitivity](figures/05_sensitivity.png)

Discounts aimed at the riskiest subscribers lose money at a 3- or 6-month value horizon, break even at 12 months, and only pay clearly at 24 months. The uplift policy is the best of the three at every horizon tested.

## Approach

| Step | Method | Why |
|---|---|---|
| Data | Two monthly snapshots (80,000 subscribers each), each with a **randomized retention test**: 50% control, 25% discount, 25% nudge | Randomization is the only clean way to measure what an offer changes |
| Validation design | Train on October, test on November (after a wider price increase) | Tests the model under the kind of drift it will face in production |
| Churn risk | Rule baseline → logistic regression → **LightGBM**, trained on the control arm; 5-fold CV for stability; bootstrap CI on AUC | Predicts churn *with no offer*, the right baseline for targeting |
| Why | **TreeSHAP** contributions from LightGBM → plain-language reason codes per subscriber | Tells the retention team what to address, not just who |
| Who can be saved | **T-learner uplift model**, one LightGBM per arm; validated with **uplift curves** on the randomized test | Being at risk is not the same as being persuadable |
| Which offer | Per-subscriber **expected-profit optimization** across none / discount / nudge | Turns predictions into a decision with a dollar value |
| Policy evaluation | **Off-policy inverse-propensity estimate** from the randomized test with bootstrap 95% CIs, plus an oracle check against the simulator's true probabilities | Estimates a policy's value before rolling it out, and checks that estimate against the truth |
| Sensitivity | Value of a saved subscriber: 3, 6, 12, 24 months | The most uncertain business assumption |
| Real-data check | Same modeling on the IBM Telco churn sample | Confirms the churn-modeling approach on real customer records |
| MLOps | **MLflow** tracking of every candidate (params, metrics, CIs) | Reproducible model selection |
| Serving | **FastAPI** `/score` and `/score/batch`, **Dockerfile**, pytest tests | Production-shaped: other systems can call it |

| Who will cancel | What drives risk |
|---|---|
| ![Gains](figures/01_cumulative_gains.png) | ![Drivers](figures/02_churn_drivers.png) |

![Uplift curves](figures/03_uplift_curves.png)

### Offer economics (assumptions, all in `src/churn_retention/policy.py`)

- A saved subscriber is worth **monthly price × 45% contribution margin × 12 months**.
- The discount gives **50% off next month**, and it is paid by every recipient who stays.
- A content nudge costs **$0.05** to send.

## Data

- **Main dataset: simulated.** Subscriber-level churn data from a streaming company is not public, so `src/churn_retention/simulate.py` generates a documented, seeded stand-in. It includes the main ways streaming subscribers really leave:
  - viewing that drops off, or finishing a series ("binge and cancel")
  - a price-increase rollout
  - a prompt to pay for an extra household member
  - new subscribers who joined through a free trial
  - partner bundles, which churn less
  - failed payments (involuntary churn)

  Offer effects differ by subscriber, and churn averages about 5% a month. Because the data is simulated, the true churn probability of every subscriber under every action is known (`_true_*` columns). Those columns are used **only** for oracle checks, never as features. See [`data/README.md`](data/README.md).
- **Real-data check:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) sample (Apache-2.0), downloaded at runtime by `data/download_telco.py`.

## Limitations

- The main results come from **simulated** data: they show that the method works, not how any real company performs. The simulation is built to be realistic, and the recovered effects are checked against the known truth. Even so, real subscriber behavior will differ.
- The economics (margin, value horizon, discount cost) are assumptions. The sensitivity analysis shows how the conclusions move.
- The T-learner is a simple uplift method. X-learners or causal forests may rank better with more data.
- The real-data check validates churn-risk modeling only. The Telco data has no randomized offers, so uplift was not validated on real data.
- The Docker image and FastAPI service were tested in-process (pytest + FastAPI TestClient). The container itself was not built here.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook netflix_churn_retention.ipynb      # full analysis, ~1 minute on a laptop
PYTHONPATH=src python -m churn_retention.train      # retrain, log to MLflow, save models/
python -m pytest tests                              # API and policy tests
```

## Run on real infrastructure

```bash
# Scoring service in Docker
docker build -t churn-retention-api .
docker run -p 8000:8000 churn-retention-api
# open http://localhost:8000/docs and try POST /score

# MLflow UI for the experiment runs (after running the notebook or the training script)
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://localhost:5000
```

| File | Contents |
|---|---|
| `netflix_churn_retention.ipynb` | Full analysis with outputs |
| `src/churn_retention/simulate.py` | Subscriber simulator with the randomized retention test |
| `src/churn_retention/features.py` | Feature definitions shared by training and serving |
| `src/churn_retention/models.py` | Churn-risk models, metrics, bootstrap CIs, SHAP reason codes |
| `src/churn_retention/uplift.py` | T-learner uplift model and uplift curves |
| `src/churn_retention/policy.py` | Offer economics, policy selection, off-policy evaluation |
| `src/churn_retention/train.py` | Training with MLflow tracking; saves `models/` |
| `src/churn_retention/api.py` | FastAPI scoring service |
| `Dockerfile`, `requirements-api.txt` | Container for the scoring service |
| `tests/` | pytest tests for the API and the offer economics |

**Skills shown:** Python, pandas, scikit-learn, LightGBM, SHAP explanations, uplift / causal modeling, A/B test analysis, off-policy evaluation, bootstrap uncertainty, cost-benefit optimization, MLflow, FastAPI, Docker, pytest

**Author:** Sindhura Suravarjhula · M.S. Applied Statistics & Data Science, UT Arlington · [LinkedIn](https://www.linkedin.com/in/sindhura-suravarjhula-a69aab215/)
