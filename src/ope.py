"""Optional off-policy evaluation of uplift policies.

The default champion rule still uses the Hajek IPW estimator in `src.policy`.
This module adds Horvitz-Thompson IPW, SNIPW, the direct method, doubly robust
estimation, and Switch-DR, with bootstrap intervals. It is inspired by the
Open Bandit Pipeline (OBP): https://github.com/st-tech/zr-obp

`obp` 0.5.7 pins Python <3.11, numpy 1.23, pandas 1.5, scikit-learn 1.1 and
torch 1.12, so it does not install on this repo's Python 3.12 stack. The
estimators follow the OBP definitions and the papers cited there:
Dudik, Erhan, Langford and Li (2014); Swaminathan and Joachims (2015);
Wang, Agarwal and Dudik (2017).

Usage: python -m src.ope
Reads:  outputs/features/, outputs/labels/, outputs/predictions/val/,
        outputs/models/candidates.joblib
Writes: outputs/ope/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

from src.data import (
	CONTROL_ARM,
	DECISION_OUTCOME,
	OUTPUTS,
	PROPENSITY_COL,
	ROOT,
	TREATMENT_ARMS,
	TREATMENT_COL,
	modelling_splits,
	scored_frame,
)
from src.features import build_features
from src.policy import ipw_policy_value, recommend_arms
from src.train_model import (
	PARAMS,
	encode_features,
	fit_encoding,
	fit_learner,
	list_decision_learners,
	load_candidates,
	predict_uplift,
)

OPE_DIR = OUTPUTS / "ope"
ARMS = [CONTROL_ARM, *TREATMENT_ARMS]
ESTIMATORS = ("ipw", "ht_ipw", "snipw", "dm", "dr", "switch_dr")
SWITCH_TAU = 10.0
N_BOOTSTRAP = 200
BOOTSTRAP_SEED = 42
CROSS_FIT_FOLDS = 3
STRESS_N = 20_000
STRESS_REPS = 5
SEED_VARIATION = (42, 43, 44)
GENERATOR_PATH = ROOT / "scripts" / "generate_pareanight_host_data.py"


def _generator() -> Any:
	spec = importlib.util.spec_from_file_location(
		"generate_pareanight_host_data", GENERATOR_PATH
	)
	if spec is None or spec.loader is None:
		raise ImportError(f"Cannot load generator from {GENERATOR_PATH}")
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	return module


def _arm_index(arms: np.ndarray) -> np.ndarray:
	lookup = {arm: i for i, arm in enumerate(ARMS)}
	return np.array([lookup[str(arm)] for arm in arms], dtype=int)


def _match_weights(
	assigned: np.ndarray, propensity: np.ndarray, recommended: np.ndarray
) -> np.ndarray:
	matched = assigned == recommended
	weights = np.zeros(len(assigned), dtype=float)
	weights[matched] = 1.0 / propensity[matched]
	return weights


def ht_ipw_value(
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
) -> float:
	"""Horvitz-Thompson IPW: mean of importance-weighted rewards."""
	weights = _match_weights(assigned, propensity, recommended)
	return float(np.mean(weights * rewards))


def snipw_value(
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
) -> float:
	"""Self-normalised IPW. Matches the pipeline Hajek estimator."""
	weights = _match_weights(assigned, propensity, recommended)
	total = float(np.sum(weights))
	if total == 0.0:
		return 0.0
	return float(np.sum(weights * rewards) / total)


def _q_for_policy(q_hat: np.ndarray, recommended: np.ndarray) -> np.ndarray:
	return q_hat[np.arange(len(recommended)), _arm_index(recommended)]


def dm_value(q_hat: np.ndarray, recommended: np.ndarray) -> float:
	"""Direct method: mean predicted reward of the recommended arm."""
	return float(np.mean(_q_for_policy(q_hat, recommended)))


def dr_scores(
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
	q_hat: np.ndarray,
	switch_tau: float | None = None,
) -> np.ndarray:
	"""Per-row DR scores. Switch-DR drops the IPW correction when weight > tau."""
	weights = _match_weights(assigned, propensity, recommended)
	if switch_tau is not None:
		weights = np.where(weights <= switch_tau, weights, 0.0)
	q_pi = _q_for_policy(q_hat, recommended)
	q_a = q_hat[np.arange(len(assigned)), _arm_index(assigned)]
	return q_pi + weights * (rewards - q_a)


def dr_value(
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
	q_hat: np.ndarray,
) -> float:
	"""Doubly robust policy value."""
	return float(np.mean(dr_scores(rewards, assigned, propensity, recommended, q_hat)))


def switch_dr_value(
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
	q_hat: np.ndarray,
	switch_tau: float = SWITCH_TAU,
) -> float:
	"""Switch-DR policy value with a fixed importance-weight threshold."""
	return float(
		np.mean(
			dr_scores(
				rewards,
				assigned,
				propensity,
				recommended,
				q_hat,
				switch_tau=switch_tau,
			)
		)
	)


def estimate_value(
	name: str,
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
	q_hat: np.ndarray | None,
) -> float:
	"""Point estimate of one named estimator."""
	if name == "ipw":
		return ipw_policy_value(rewards, assigned, propensity, recommended)
	if name == "ht_ipw":
		return ht_ipw_value(rewards, assigned, propensity, recommended)
	if name == "snipw":
		return snipw_value(rewards, assigned, propensity, recommended)
	if q_hat is None:
		raise ValueError(f"{name} needs an outcome model")
	if name == "dm":
		return dm_value(q_hat, recommended)
	if name == "dr":
		return dr_value(rewards, assigned, propensity, recommended, q_hat)
	if name == "switch_dr":
		return switch_dr_value(rewards, assigned, propensity, recommended, q_hat)
	raise ValueError(f"Unknown estimator: {name}")


def bootstrap_interval(
	name: str,
	rewards: np.ndarray,
	assigned: np.ndarray,
	propensity: np.ndarray,
	recommended: np.ndarray,
	q_hat: np.ndarray | None,
	n_bootstrap: int,
	seed: int,
) -> tuple[float, float, float]:
	"""Percentile bootstrap interval and width of one estimator."""
	point = estimate_value(name, rewards, assigned, propensity, recommended, q_hat)
	if n_bootstrap <= 0:
		return point, float("nan"), float("nan")
	rng = np.random.default_rng(seed)
	n = len(rewards)
	draws = []
	for _ in range(n_bootstrap):
		idx = rng.integers(0, n, n)
		q_boot = None if q_hat is None else q_hat[idx]
		draws.append(
			estimate_value(
				name,
				rewards[idx],
				assigned[idx],
				propensity[idx],
				recommended[idx],
				q_boot,
			)
		)
	low = float(np.quantile(draws, 0.025))
	high = float(np.quantile(draws, 0.975))
	return point, low, high


def _lgbm() -> LGBMRegressor:
	return LGBMRegressor(verbosity=-1, **PARAMS)


def fit_arm_models(
	features: pd.DataFrame, assigned: np.ndarray, rewards: np.ndarray
) -> dict[str, LGBMRegressor]:
	"""One LightGBM reward model per arm, trained on rows that received it."""
	models: dict[str, LGBMRegressor] = {}
	for arm in ARMS:
		mask = assigned == arm
		model = _lgbm()
		if int(mask.sum()) < 20:
			model.fit(features, rewards)
		else:
			model.fit(features.loc[mask], rewards[mask])
		models[arm] = model
	return models


def predict_q(models: dict[str, LGBMRegressor], features: pd.DataFrame) -> np.ndarray:
	"""Predicted mean reward for every arm, shape (n, n_arms)."""
	cols = [np.asarray(models[arm].predict(features), dtype=float) for arm in ARMS]
	return np.column_stack(cols)


def fit_q_on_train(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
	"""Fit arm models on the training months and score another split."""
	encoding = fit_encoding(train)
	x_train = encode_features(train, encoding)
	x_target = encode_features(target, encoding)
	models = fit_arm_models(
		x_train,
		train[TREATMENT_COL].astype(str).to_numpy(),
		train[DECISION_OUTCOME].astype(float).to_numpy(),
	)
	return predict_q(models, x_target)


def cross_fit_q(
	frame: pd.DataFrame, n_folds: int = CROSS_FIT_FOLDS, seed: int = BOOTSTRAP_SEED
) -> np.ndarray:
	"""Cross-fitted reward predictions for every arm."""
	encoding = fit_encoding(frame)
	features = encode_features(frame, encoding)
	assigned = frame[TREATMENT_COL].astype(str).to_numpy()
	rewards = frame[DECISION_OUTCOME].astype(float).to_numpy()
	q_hat = np.zeros((len(frame), len(ARMS)), dtype=float)
	folds = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
	for train_idx, test_idx in folds.split(frame):
		models = fit_arm_models(
			features.iloc[train_idx], assigned[train_idx], rewards[train_idx]
		)
		q_hat[test_idx] = predict_q(models, features.iloc[test_idx])
	return q_hat


def _policy_recs(
	frame: pd.DataFrame,
	uplift_by_model: dict[str, pd.DataFrame],
) -> dict[str, np.ndarray]:
	n = len(frame)
	recs = {arm: np.repeat(arm, n) for arm in ARMS}
	for name, uplift in uplift_by_model.items():
		recs[name] = recommend_arms(uplift).to_numpy()
	return recs


def evaluate_policies(
	frame: pd.DataFrame,
	recs: dict[str, np.ndarray],
	q_hat: np.ndarray,
	n_bootstrap: int = N_BOOTSTRAP,
	seed: int = BOOTSTRAP_SEED,
	estimators: tuple[str, ...] = ESTIMATORS,
) -> pd.DataFrame:
	"""Policy values and bootstrap intervals for every policy and estimator."""
	assigned = frame[TREATMENT_COL].astype(str).to_numpy()
	propensity = frame[PROPENSITY_COL].astype(float).to_numpy()
	rewards = frame[DECISION_OUTCOME].astype(float).to_numpy()
	rows = []
	for policy, recommended in recs.items():
		for estimator in estimators:
			value, low, high = bootstrap_interval(
				estimator,
				rewards,
				assigned,
				propensity,
				recommended,
				q_hat,
				n_bootstrap=n_bootstrap,
				seed=seed,
			)
			rows.append(
				{
					"policy": policy,
					"estimator": estimator,
					"revenue_90d_per_customer": value,
					"ci_low": low,
					"ci_high": high,
					"ci_width": high - low if np.isfinite(low) else np.nan,
				}
			)
	return pd.DataFrame(rows)


def champion_by_estimator(table: pd.DataFrame) -> pd.DataFrame:
	"""Highest point estimate among model policies and blanket arms."""
	rows = []
	for estimator, group in table.groupby("estimator", sort=False):
		ranked = group.sort_values("revenue_90d_per_customer", ascending=False)
		winner = ranked.iloc[0]
		best_blanket = (
			group.loc[group["policy"].isin(ARMS)]
			.sort_values("revenue_90d_per_customer", ascending=False)
			.iloc[0]
		)
		rows.append(
			{
				"estimator": estimator,
				"champion": winner["policy"],
				"champion_value": float(winner["revenue_90d_per_customer"]),
				"best_blanket": best_blanket["policy"],
				"best_blanket_value": float(best_blanket["revenue_90d_per_customer"]),
			}
		)
	return pd.DataFrame(rows)


def ci_width_summary(table: pd.DataFrame) -> pd.DataFrame:
	"""Mean CI width of each estimator across evaluated policies."""
	return (
		table.groupby("estimator", as_index=False)["ci_width"]
		.mean()
		.rename(columns={"ci_width": "mean_ci_width"})
	)


def _read_val_uplift(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
	from src.score import read_uplift

	return {
		name: read_uplift("val", "decision", name, frame)
		for name in list_decision_learners()
	}


def evaluate_validation(
	n_bootstrap: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED
) -> dict[str, Any]:
	"""OPE of saved validation policies. Does not change the frozen champion."""
	train = scored_frame("train")
	valid = scored_frame("val")
	q_hat = fit_q_on_train(train, valid)
	uplift = _read_val_uplift(valid)
	recs = _policy_recs(valid, uplift)
	table = evaluate_policies(valid, recs, q_hat, n_bootstrap=n_bootstrap, seed=seed)
	return {
		"estimates": table,
		"champions": champion_by_estimator(table),
		"ci_widths": ci_width_summary(table),
		"n_val": int(len(valid)),
	}


def _stress_policies(hosts: pd.DataFrame) -> dict[str, np.ndarray]:
	gen = _generator()
	n = len(hosts)
	recs = {arm: np.repeat(arm, n) for arm in ARMS}
	recs["reason_oracle"] = gen.reason_oracle_arms(hosts)
	return recs


def _ground_truth_values(
	po: pd.DataFrame, recs: dict[str, np.ndarray]
) -> dict[str, float]:
	values = {}
	for name, recommended in recs.items():
		picked = po.to_numpy()[np.arange(len(po)), _arm_index(recommended)]
		values[name] = float(np.mean(picked))
	return values


def run_stress_test(
	n: int = STRESS_N,
	n_reps: int = STRESS_REPS,
	seed: int = BOOTSTRAP_SEED,
	n_bootstrap: int = 0,
) -> pd.DataFrame:
	"""Estimator bias and spread under skewed logging, against synthetic truth."""
	gen = _generator()
	rows = []
	schemes = ("uniform", "global_skew", "targeted")
	for scheme in schemes:
		hosts, po = gen.potential_outcome_revenues(n, seed, outcome_seed=seed)
		recs = _stress_policies(hosts)
		truth = _ground_truth_values(po, recs)
		for rep in range(n_reps):
			logged = gen.generate_logged(
				n,
				seed,
				scheme=scheme,
				assignment_seed=seed + 100 * (rep + 1),
				outcome_seed=seed + 200 * (rep + 1),
			)
			featured = build_features(logged)
			q_hat = cross_fit_q(featured, seed=seed + rep)
			assigned = featured[TREATMENT_COL].astype(str).to_numpy()
			propensity = featured[PROPENSITY_COL].astype(float).to_numpy()
			rewards = featured[DECISION_OUTCOME].astype(float).to_numpy()
			for policy, recommended in recs.items():
				for estimator in ESTIMATORS:
					value = estimate_value(
						estimator,
						rewards,
						assigned,
						propensity,
						recommended,
						q_hat,
					)
					rows.append(
						{
							"scheme": scheme,
							"rep": rep,
							"policy": policy,
							"estimator": estimator,
							"estimate": value,
							"truth": truth[policy],
							"error": value - truth[policy],
						}
					)
			if n_bootstrap > 0:
				# One bootstrap pass on the first replication, for CI width.
				if rep == 0:
					table = evaluate_policies(
						featured,
						recs,
						q_hat,
						n_bootstrap=n_bootstrap,
						seed=seed,
					)
					table["scheme"] = scheme
					table.to_parquet(
						OPE_DIR / f"stress_bootstrap_{scheme}.parquet",
						index=False,
					)
	return pd.DataFrame(rows)


def stress_summary(stress: pd.DataFrame) -> pd.DataFrame:
	"""Bias, RMSE, and standard deviation of each estimator and scheme."""
	grouped = stress.groupby(["scheme", "estimator"], as_index=False).agg(
		bias=("error", "mean"),
		rmse=("error", lambda s: float(np.sqrt(np.mean(np.square(s))))),
		std=("estimate", "std"),
		n=("estimate", "size"),
	)
	return grouped


def _decision_uplift_for_seed(
	raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
	"""Train decision models on one synthetic draw and score validation."""
	splits = modelling_splits(raw)
	train = build_features(splits["train"])
	valid = build_features(splits["val"])
	encoding = fit_encoding(train)
	x_train = encode_features(train, encoding)
	x_val = encode_features(valid, encoding)
	uplift = {}
	for name in list_decision_learners():
		model = fit_learner(
			name,
			x_train,
			train[TREATMENT_COL].astype(str),
			train[DECISION_OUTCOME].astype(float),
			task="regression",
		)
		uplift[name] = predict_uplift(model, x_val)
	return train, valid, uplift


def run_seed_variation(
	seeds: tuple[int, ...] = SEED_VARIATION,
	n_bootstrap: int = N_BOOTSTRAP,
) -> pd.DataFrame:
	"""Validation policy values across generator seeds. Seed 42 uses saved models."""
	gen = _generator()
	rows = []
	for seed in seeds:
		if seed == 42 and (OUTPUTS / "predictions" / "val").exists():
			result = evaluate_validation(n_bootstrap=n_bootstrap, seed=seed)
			table = result["estimates"]
		else:
			raw = gen.generate(60_000, seed)
			train, valid, uplift = _decision_uplift_for_seed(raw)
			q_hat = fit_q_on_train(train, valid)
			recs = _policy_recs(valid, uplift)
			table = evaluate_policies(
				valid, recs, q_hat, n_bootstrap=n_bootstrap, seed=seed
			)
		table = table.copy()
		table["seed"] = seed
		rows.append(table)
		print(f"seed {seed}: scored {table['policy'].nunique()} policies")
	return pd.concat(rows, ignore_index=True)


def _jsonable(value: Any) -> Any:
	if isinstance(value, dict):
		return {str(k): _jsonable(v) for k, v in value.items()}
	if isinstance(value, list):
		return [_jsonable(v) for v in value]
	if isinstance(value, (np.floating, float)):
		return float(value)
	if isinstance(value, (np.integer, int)):
		return int(value)
	return value


def write_outputs(payload: dict[str, Any]) -> None:
	"""Write OPE tables under outputs/ope/."""
	OPE_DIR.mkdir(parents=True, exist_ok=True)
	payload["estimates"].to_parquet(OPE_DIR / "val_estimates.parquet", index=False)
	payload["champions"].to_parquet(
		OPE_DIR / "champion_by_estimator.parquet", index=False
	)
	payload["ci_widths"].to_parquet(OPE_DIR / "ci_widths.parquet", index=False)
	if payload.get("stress") is not None:
		payload["stress"].to_parquet(OPE_DIR / "stress.parquet", index=False)
		payload["stress_summary"].to_parquet(
			OPE_DIR / "stress_summary.parquet", index=False
		)
	if payload.get("seeds") is not None:
		payload["seeds"].to_parquet(OPE_DIR / "seed_variation.parquet", index=False)
	summary = {
		"n_val": payload["n_val"],
		"switch_tau": SWITCH_TAU,
		"n_bootstrap": payload["n_bootstrap"],
		"obp_installed": False,
		"champions": payload["champions"].to_dict(orient="records"),
		"ci_widths": payload["ci_widths"].to_dict(orient="records"),
		"pipeline_ipw_note": (
			"src.policy.ipw_policy_value is the Hajek / SNIPW estimator; "
			"ht_ipw is the unnormalised Horvitz-Thompson IPW estimator."
		),
	}
	if payload.get("stress_summary") is not None:
		summary["stress"] = payload["stress_summary"].to_dict(orient="records")
	if payload.get("seeds") is not None:
		champ_rows = []
		for seed, group in payload["seeds"].groupby("seed"):
			champ_rows.extend(
				champion_by_estimator(group)
				.assign(seed=int(seed))
				.to_dict(orient="records")
			)
		summary["seed_champions"] = champ_rows
	(OPE_DIR / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2))
	print(f"wrote {OPE_DIR / 'summary.json'}")


def run_ope(
	n_bootstrap: int = N_BOOTSTRAP,
	skip_stress: bool = False,
	skip_seeds: bool = False,
	stress_n: int = STRESS_N,
	stress_reps: int = STRESS_REPS,
) -> dict[str, Any]:
	"""Run validation OPE and the optional stress and seed checks."""
	if not (OUTPUTS / "models" / "candidates.joblib").exists():
		raise FileNotFoundError("Missing trained models. Run make train first.")
	load_candidates()
	val = evaluate_validation(n_bootstrap=n_bootstrap)
	payload: dict[str, Any] = {
		**val,
		"n_bootstrap": n_bootstrap,
		"stress": None,
		"stress_summary": None,
		"seeds": None,
	}
	print("validation champions by estimator:")
	print(val["champions"].to_string(index=False))
	print("mean CI widths:")
	print(val["ci_widths"].to_string(index=False))
	if not skip_stress:
		OPE_DIR.mkdir(parents=True, exist_ok=True)
		stress = run_stress_test(
			n=stress_n, n_reps=stress_reps, n_bootstrap=n_bootstrap
		)
		payload["stress"] = stress
		payload["stress_summary"] = stress_summary(stress)
		print("stress test:")
		print(payload["stress_summary"].to_string(index=False))
	if not skip_seeds:
		payload["seeds"] = run_seed_variation(n_bootstrap=n_bootstrap)
	write_outputs(payload)
	return payload


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
	parser.add_argument("--skip-stress", action="store_true")
	parser.add_argument("--skip-seeds", action="store_true")
	parser.add_argument("--stress-n", type=int, default=STRESS_N)
	parser.add_argument("--stress-reps", type=int, default=STRESS_REPS)
	args = parser.parse_args()
	run_ope(
		n_bootstrap=args.n_bootstrap,
		skip_stress=args.skip_stress,
		skip_seeds=args.skip_seeds,
		stress_n=args.stress_n,
		stress_reps=args.stress_reps,
	)


if __name__ == "__main__":
	main()
