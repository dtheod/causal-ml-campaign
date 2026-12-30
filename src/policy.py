"""Offer decision rule and inverse-propensity policy value.

A recommended arm is the treatment with the highest predicted revenue uplift
after the sending cost. Policy value is the Hajek IPW estimate of mean reward
when the assigned arm matches the recommendation.

Usage: imported by `src.score`. Holdout scoring is `python -m src.score holdout`.
"""

import numpy as np
import pandas as pd

from src.data import (
	CONTROL_ARM,
	DECISION_OUTCOME,
	PROPENSITY_COL,
	RANKING_OUTCOME,
	TREATMENT_ARMS,
	TREATMENT_COL,
)

SENDING_COST_EUR = 0.05
REVENUE_FLOOR_EUR = 0.0
REPORT_PER_N = 1000
BOOTSTRAP_SAMPLES = 500
BOOTSTRAP_SEED = 42
REQUIRE_SIGNIFICANT_GAIN = True
BASELINES = [
	"no_offer",
	"reminder_only",
	"discount_20",
	"discount_40",
	"free_bucket",
	"bundle_3",
	"random",
	"model",
]


def choose_arm(
	uplift_revenue: dict[str, float],
	sending_cost_eur: float = SENDING_COST_EUR,
	revenue_floor_eur: float = REVENUE_FLOOR_EUR,
	control_arm: str = CONTROL_ARM,
) -> str:
	"""Pick the arm with the best incremental revenue net of sending cost."""
	best_arm = control_arm
	best_value = revenue_floor_eur
	for arm, value in uplift_revenue.items():
		net = value - sending_cost_eur
		if net > best_value:
			best_arm = arm
			best_value = net
	return best_arm


def recommend_arms(
	uplift_revenue: pd.DataFrame,
	sending_cost_eur: float = SENDING_COST_EUR,
	revenue_floor_eur: float = REVENUE_FLOOR_EUR,
	control_arm: str = CONTROL_ARM,
) -> pd.Series:
	"""Recommended arm for each row of predicted revenue uplift."""
	chosen = [
		choose_arm(
			record,
			sending_cost_eur=sending_cost_eur,
			revenue_floor_eur=revenue_floor_eur,
			control_arm=control_arm,
		)
		for record in uplift_revenue.to_dict(orient="records")
	]
	return pd.Series(chosen, index=uplift_revenue.index, name="recommended_arm")


def ipw_policy_value(
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
) -> float:
	"""Hajek inverse-propensity estimate of policy value."""
	mask = assigned == recommended
	if not np.any(mask):
		return 0.0
	weights = 1.0 / propensity[mask]
	return float(np.sum(rewards[mask] * weights) / np.sum(weights))


def _policy_recommendations(
	frame: pd.DataFrame,
	uplift_revenue: pd.DataFrame | None,
	policy_name: str,
	rng: np.random.Generator,
) -> np.ndarray:
	n = len(frame)
	arms = [CONTROL_ARM, *TREATMENT_ARMS]
	if policy_name == "no_offer":
		return np.repeat(CONTROL_ARM, n)
	if policy_name in set(TREATMENT_ARMS):
		return np.repeat(policy_name, n)
	if policy_name == "random":
		return rng.choice(np.array(arms, dtype=object), size=n)
	if policy_name == "model":
		if uplift_revenue is None:
			raise ValueError("Model policy needs revenue uplift predictions.")
		return recommend_arms(uplift_revenue).to_numpy()
	raise ValueError(f"Unknown policy: {policy_name}")


def score_policies(
	frame: pd.DataFrame,
	uplift_revenue: pd.DataFrame | None = None,
	policies: list[str] | None = None,
	n_bootstrap: int | None = None,
	seed: int | None = None,
) -> pd.DataFrame:
	"""IPW value of baseline and model policies, with bootstrap intervals."""
	if policies is None:
		known = {CONTROL_ARM, *TREATMENT_ARMS, "random", "model"}
		policies = [name for name in BASELINES if name in known]
	n_bootstrap = BOOTSTRAP_SAMPLES if n_bootstrap is None else n_bootstrap
	seed = BOOTSTRAP_SEED if seed is None else seed
	rng = np.random.default_rng(seed)
	assigned = frame[TREATMENT_COL].astype(str).to_numpy()
	propensity = frame[PROPENSITY_COL].astype(float).to_numpy()
	revenue = frame[DECISION_OUTCOME].astype(float).to_numpy()
	reactivation = frame[RANKING_OUTCOME].astype(float).to_numpy()
	discount_spend = (
		frame["outcome_discount_cost_eur"].astype(float).to_numpy()
		if "outcome_discount_cost_eur" in frame.columns
		else np.zeros(len(frame))
	)

	needed = list(dict.fromkeys(["no_offer", *policies]))
	recs = {
		name: _policy_recommendations(frame, uplift_revenue, name, rng)
		for name in needed
	}
	rows = []
	no_offer_value = ipw_policy_value(revenue, assigned, propensity, recs["no_offer"])
	no_offer_react = ipw_policy_value(
		reactivation, assigned, propensity, recs["no_offer"]
	)
	for name in policies:
		recommended = recs[name]
		value = ipw_policy_value(revenue, assigned, propensity, recommended)
		react = ipw_policy_value(reactivation, assigned, propensity, recommended)
		spend = ipw_policy_value(discount_spend, assigned, propensity, recommended)
		boot = []
		if n_bootstrap > 0:
			for _ in range(n_bootstrap):
				idx = rng.integers(0, len(frame), len(frame))
				boot.append(
					ipw_policy_value(
						revenue[idx],
						assigned[idx],
						propensity[idx],
						recommended[idx],
					)
				)
		rows.append(
			{
				"policy": name,
				"revenue_90d_per_customer": value,
				"incremental_revenue_vs_no_offer": value - no_offer_value,
				"revenue_90d_per_1k": value * REPORT_PER_N,
				"incremental_returns_per_1k": (react - no_offer_react) * REPORT_PER_N,
				"discount_spend_per_1k": spend * REPORT_PER_N,
				"revenue_ci_low": float(np.quantile(boot, 0.025)) if boot else np.nan,
				"revenue_ci_high": float(np.quantile(boot, 0.975)) if boot else np.nan,
				"offer_share_no_offer": float(np.mean(recommended == CONTROL_ARM)),
			}
		)
	return pd.DataFrame(rows)
