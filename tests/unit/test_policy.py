import numpy as np
import pandas as pd

from uplift.config import load_config
from uplift.policy import choose_arm, ipw_policy_value, recommend_arms, score_policies


def test_choose_arm_picks_best_net_of_cost():
    uplift = {"reminder_only": 0.10, "discount_20": 1.00, "discount_40": 0.80}
    assert choose_arm(uplift, sending_cost_eur=0.05) == "discount_20"


def test_choose_arm_falls_back_to_control_when_all_below_cost():
    uplift = {"reminder_only": 0.01, "discount_20": 0.02, "discount_40": 0.03}
    assert choose_arm(uplift, sending_cost_eur=0.05) == "no_offer"


def test_ipw_policy_value_simple():
    rewards = np.array([10.0, 0.0, 5.0])
    assigned = np.array(["a", "b", "a"])
    propensity = np.array([0.5, 0.5, 0.5])
    recommended = np.array(["a", "a", "a"])
    value = ipw_policy_value(rewards, assigned, propensity, recommended)
    assert value == 7.5


def test_recommend_arms_uses_revenue_uplift():
    uplift = pd.DataFrame(
        {
            "reminder_only": [0.01, 0.20],
            "discount_20": [0.02, 1.50],
            "discount_40": [0.03, 0.40],
        }
    )
    chosen = recommend_arms(uplift, sending_cost_eur=0.05)
    assert chosen.tolist() == ["no_offer", "discount_20"]


def test_score_policies_recovers_blanket_arm_on_toy_rct():
    cfg = load_config()
    rng = np.random.default_rng(0)
    n = 400
    arms = rng.choice(
        ["no_offer", "reminder_only", "discount_20", "discount_40"],
        size=n,
        p=[0.3, 0.2, 0.25, 0.25],
    )
    propensity = pd.Series(arms).map(
        {"no_offer": 0.3, "reminder_only": 0.2, "discount_20": 0.25, "discount_40": 0.25}
    )
    revenue = np.where(arms == "discount_20", 4.0, 1.0)
    frame = pd.DataFrame(
        {
            "offer_arm": arms,
            "assignment_propensity": propensity,
            "outcome_revenue_90d_eur": revenue,
            "outcome_returned_30d": (revenue > 2).astype(int),
            "outcome_discount_cost_eur": np.where(arms == "discount_20", 1.0, 0.0),
        }
    )
    table = score_policies(
        frame,
        cfg,
        policies=["no_offer", "discount_20"],
        n_bootstrap=20,
        seed=0,
    )
    values = table.set_index("policy")["revenue_90d_per_customer"]
    assert values["discount_20"] > values["no_offer"]
