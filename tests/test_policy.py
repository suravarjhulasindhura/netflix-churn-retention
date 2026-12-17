import numpy as np
import pandas as pd

from churn_retention.policy import OfferEconomics, best_action, expected_profit


def frame(none, discount, nudge):
    return pd.DataFrame({"p_churn_none": [none], "p_churn_discount": [discount], "p_churn_nudge": [nudge]})


def test_no_effect_means_no_offer():
    econ = OfferEconomics()
    assert best_action(frame(0.3, 0.3, 0.3), [10.0], econ)[0] == "none"


def test_discount_chosen_only_when_saving_pays_for_the_subsidy():
    econ = OfferEconomics(horizon_months=12, contribution_margin=0.45, discount_share=0.5)
    # Value of a saved subscriber = 10 * 0.45 * 12 = 54. Subsidy is paid by everyone who stays.
    big_effect = frame(0.40, 0.20, 0.40)  # +0.20 retention -> +10.8 vs subsidy 0.5*10*0.8 = 4.0
    small_effect = frame(0.10, 0.08, 0.10)  # +0.02 retention -> +1.08 vs subsidy 4.6
    assert best_action(big_effect, [10.0], econ)[0] == "discount"
    assert best_action(small_effect, [10.0], econ)[0] == "none"


def test_expected_profit_is_relative_to_no_offer():
    gain = expected_profit(frame(0.2, 0.1, 0.15), np.array([10.0]), OfferEconomics())
    assert gain["none"].iloc[0] == 0
