"""Fixed uplift metrics and champion selection from saved predictions.

AUUC and Qini rank hosts by predicted uplift of one arm against control.
Higher predicted uplift means a larger expected gain from that arm.
The champion is chosen on validation policy value. Holdout is scored only
after that choice is frozen.

Usage: python -m src.score val|holdout
Reads:  outputs/predictions/<split>/, outputs/labels/<split>.parquet,
        outputs/features/<split>.parquet, outputs/models/candidates.joblib
Writes: outputs/scores/<split>/, outputs/models/champion.joblib
"""

import json
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from causalml.metrics import auuc_score, get_cumgain, qini_score

from src.data import (
	CONTROL_ARM,
	DECISION_OUTCOME,
	KEYS,
	OUTPUTS,
	PROPENSITY_COL,
	RANKING_OUTCOME,
	TREATMENT_ARMS,
	TREATMENT_COL,
	load_labels,
	scored_frame,
)
from src.policy import (
	REQUIRE_SIGNIFICANT_GAIN,
	ipw_policy_value,
	recommend_arms,
	score_policies,
)
from src.train_model import (
	SELECTION_BOOTSTRAP,
	list_decision_learners,
	list_ranking_learners,
	load_candidates,
	prediction_path,
)

SCORES_DIR = OUTPUTS / "scores"
MODELS_DIR = OUTPUTS / "models"


def _check_predictions(labels: pd.DataFrame, predictions: pd.DataFrame) -> None:
	"""Fail if predictions are incomplete, duplicated, or not finite."""
	if predictions[KEYS[0]].duplicated().any():
		raise ValueError("predictions must hold one row per host_id")
	merged = labels[[KEYS[0]]].merge(predictions, on=KEYS[0], how="left")
	uplift_cols = [arm for arm in TREATMENT_ARMS if arm in predictions.columns]
	if not uplift_cols:
		raise ValueError("predictions must include one uplift column per treatment arm")
	bad = int((~np.isfinite(merged[uplift_cols].to_numpy())).sum())
	if bad:
		raise ValueError(
			f"predictions must hold finite uplift for every host ({bad} missing or not finite)"
		)


def arm_vs_control_frame(
	frame: pd.DataFrame,
	uplift: pd.DataFrame,
	arm: str,
	outcome_col: str,
) -> pd.DataFrame:
	"""Binary evaluation frame for one treatment arm against control."""
	mask = frame[TREATMENT_COL].isin([CONTROL_ARM, arm])
	subset = frame.loc[mask, [TREATMENT_COL, outcome_col]].copy()
	subset["y"] = subset[outcome_col].astype(float)
	subset["w"] = (subset[TREATMENT_COL] == arm).astype(int)
	# CausalML treats `tau` as the true effect column. The model score must use
	# another name, otherwise AUUC finds no prediction column to rank.
	subset["model"] = uplift.loc[mask, arm].astype(float)
	return subset[["y", "w", "model"]]


def score_arm(
	frame: pd.DataFrame,
	uplift: pd.DataFrame,
	arm: str,
	outcome_col: str,
) -> dict[str, float | str]:
	"""AUUC and Qini of one arm against control."""
	eval_df = arm_vs_control_frame(frame, uplift, arm, outcome_col)
	auuc = float(
		auuc_score(
			eval_df,
			outcome_col="y",
			treatment_col="w",
			normalize=True,
		).iloc[0]
	)
	qini = float(
		qini_score(
			eval_df,
			outcome_col="y",
			treatment_col="w",
			normalize=True,
		).iloc[0]
	)
	return {"arm": arm, "auuc": auuc, "qini": qini, "n": float(len(eval_df))}


def score_model(
	name: str,
	frame: pd.DataFrame,
	uplift: pd.DataFrame,
	outcome_col: str,
	family: str = "ranking",
) -> pd.DataFrame:
	"""AUUC and Qini of one model, one row per treatment arm."""
	rows = [score_arm(frame, uplift, arm, outcome_col) for arm in TREATMENT_ARMS]
	scored = pd.DataFrame(rows)
	scored.insert(0, "model", name)
	scored.insert(1, "family", family)
	return scored


def gain_curve(
	frame: pd.DataFrame,
	uplift: pd.DataFrame,
	arm: str,
	model_name: str,
	outcome_col: str,
	family: str = "ranking",
) -> pd.DataFrame:
	"""Normalised cumulative gain of one arm, ranked by predicted uplift."""
	eval_df = arm_vs_control_frame(frame, uplift, arm, outcome_col)
	curve = get_cumgain(
		eval_df,
		outcome_col="y",
		treatment_col="w",
		normalize=True,
	).reset_index(names="population_share")
	value_col = "model" if "model" in curve.columns else curve.columns[-1]
	return curve.rename(columns={value_col: "gain"}).assign(
		model=model_name, arm=arm, family=family
	)[["model", "family", "arm", "population_share", "gain"]]


def read_uplift(
	split: str, family: str, name: str, frame: pd.DataFrame
) -> pd.DataFrame:
	"""Saved uplift predictions aligned to the scored frame."""
	predictions = pd.read_parquet(prediction_path(split, family, name))
	_check_predictions(frame, predictions)
	aligned = frame[[KEYS[0]]].merge(predictions, on=KEYS[0], how="left")
	return aligned[TREATMENT_ARMS].set_axis(frame.index)


def _summarise_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
	return (
		metrics.groupby(["family", "model"], as_index=False)
		.agg(mean_auuc=("auuc", "mean"), mean_qini=("qini", "mean"))
		.sort_values(["family", "mean_auuc"], ascending=[True, False])
	)


def gain_over_blanket(
	frame: pd.DataFrame,
	uplift: pd.DataFrame,
	blanket_arm: str,
	n_bootstrap: int,
) -> dict[str, float]:
	"""Paired bootstrap of model policy value minus a blanket arm's value."""
	assigned = frame[TREATMENT_COL].astype(str).to_numpy()
	propensity = frame[PROPENSITY_COL].astype(float).to_numpy()
	revenue = frame[DECISION_OUTCOME].astype(float).to_numpy()
	model_recs = recommend_arms(uplift).to_numpy()
	blanket_recs = np.repeat(blanket_arm, len(frame))

	def gain(idx: np.ndarray) -> float:
		args = (revenue[idx], assigned[idx], propensity[idx])
		return ipw_policy_value(*args, model_recs[idx]) - ipw_policy_value(
			*args, blanket_recs[idx]
		)

	rng = np.random.default_rng(42)
	boot = [gain(rng.integers(0, len(frame), len(frame))) for _ in range(n_bootstrap)]
	return {
		"gain": gain(np.arange(len(frame))),
		"gain_ci_low": float(np.quantile(boot, 0.025)) if boot else np.nan,
		"gain_ci_high": float(np.quantile(boot, 0.975)) if boot else np.nan,
	}


def select_champion(
	valid: pd.DataFrame,
	decision_uplift: dict[str, pd.DataFrame],
	n_bootstrap: int,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
	"""Rank every model policy and every blanket arm by validation policy value.

	The best model only becomes champion if it beats the best blanket arm. With
	REQUIRE_SIGNIFICANT_GAIN, the lower end of the paired bootstrap interval of
	that gain must be above zero; otherwise the simpler blanket arm wins.
	"""
	rows = []
	for name, uplift in decision_uplift.items():
		table = score_policies(
			valid, uplift_revenue=uplift, policies=["model"], n_bootstrap=n_bootstrap
		)
		rows.append(table.iloc[0].to_dict() | {"model": name, "kind": "model"})
	blanket_arms = [CONTROL_ARM, *TREATMENT_ARMS]
	blanket = score_policies(valid, policies=blanket_arms, n_bootstrap=n_bootstrap)
	for row in blanket.to_dict(orient="records"):
		rows.append(row | {"model": row["policy"], "kind": "blanket"})
	candidates = pd.DataFrame(rows).sort_values(
		"revenue_90d_per_customer", ascending=False, ignore_index=True
	)
	best_model = candidates.loc[candidates["kind"] == "model"].iloc[0]
	best_blanket = candidates.loc[candidates["kind"] == "blanket"].iloc[0]
	gate: dict[str, Any] = {
		"best_model": str(best_model["model"]),
		"best_blanket": str(best_blanket["policy"]),
		**gain_over_blanket(
			valid,
			decision_uplift[str(best_model["model"])],
			str(best_blanket["policy"]),
			n_bootstrap=n_bootstrap,
		),
	}
	if REQUIRE_SIGNIFICANT_GAIN:
		gate["model_wins"] = bool(gate["gain_ci_low"] > 0)
	else:
		gate["model_wins"] = bool(gate["gain"] > 0)
	winner = best_model if gate["model_wins"] else best_blanket
	return candidates, winner, gate


def champion_artefact(
	artifact: dict[str, Any],
	champion_name: str,
	champion_kind: str,
	champion_policy: str,
	ranking_champion: str,
) -> dict[str, Any]:
	"""Champion bundle with the fitted decision model and the encoding."""
	return {
		"name": champion_name,
		"kind": champion_kind,
		"policy": champion_policy,
		"model": artifact["decision_models"][champion_name],
		"encoding": artifact["encoding"],
		"arms": list(artifact["arms"]),
		"control_arm": artifact["control_arm"],
		"ranking_model": ranking_champion,
		"ranking_estimator": artifact["ranking_models"][ranking_champion],
		"feature_names": artifact["feature_names"],
		"selection_metric": "policy_value",
	}


def _family_tables(
	split: str,
	frame: pd.DataFrame,
	names: list[str],
	family: str,
	outcome_col: str,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], dict[str, pd.DataFrame]]:
	metric_tables = []
	curve_tables = []
	uplift_by_model: dict[str, pd.DataFrame] = {}
	for name in names:
		uplift = read_uplift(split, family, name, frame)
		uplift_by_model[name] = uplift
		metric_tables.append(
			score_model(name, frame, uplift, outcome_col, family=family)
		)
		for arm in TREATMENT_ARMS:
			curve_tables.append(
				gain_curve(frame, uplift, arm, name, outcome_col, family=family)
			)
	return metric_tables, curve_tables, uplift_by_model


def score_val() -> dict[str, Any]:
	"""Score every candidate on validation and freeze the champion."""
	frame = scored_frame("val")
	load_labels("val")  # fail early if labels were not written
	ranking_metrics, ranking_curves, _ = _family_tables(
		"val", frame, list_ranking_learners(), "ranking", RANKING_OUTCOME
	)
	decision_metrics, decision_curves, decision_uplift = _family_tables(
		"val", frame, list_decision_learners(), "decision", DECISION_OUTCOME
	)
	metrics = pd.concat(ranking_metrics + decision_metrics, ignore_index=True)
	summary = _summarise_metrics(metrics)
	policy_summary, winner, gate = select_champion(
		frame, decision_uplift, n_bootstrap=SELECTION_BOOTSTRAP
	)
	# Keep the best model even when a blanket arm wins, so holdout can still
	# compare the model policy with the champion.
	champion_name = str(
		policy_summary.loc[policy_summary["kind"] == "model", "model"].iloc[0]
	)
	champion_kind = str(winner["kind"])
	champion_policy = "model" if champion_kind == "model" else str(winner["policy"])
	ranking_champion = str(
		summary.loc[summary["family"] == "ranking"]
		.sort_values("mean_auuc", ascending=False)
		.iloc[0]["model"]
	)

	out = SCORES_DIR / "val"
	out.mkdir(parents=True, exist_ok=True)
	metrics.to_parquet(out / "metrics.parquet", index=False)
	summary.to_parquet(out / "summary.parquet", index=False)
	policy_summary.to_parquet(out / "policy_value.parquet", index=False)
	pd.concat(ranking_curves + decision_curves, ignore_index=True).to_parquet(
		out / "gain_curves.parquet", index=False
	)
	(out / "champion_selection.json").write_text(json.dumps(gate, indent=2))

	artifact = load_candidates()
	champion = champion_artefact(
		artifact,
		champion_name,
		champion_kind,
		champion_policy,
		ranking_champion,
	)
	joblib.dump(champion, MODELS_DIR / "champion.joblib")
	print(
		f"val policy_value champion={champion_policy} ({champion_kind}); "
		f"best model {gate['best_model']} vs blanket {gate['best_blanket']}: "
		f"gain {gate['gain']:.3f} "
		f"(95% CI {gate['gain_ci_low']:.3f} to {gate['gain_ci_high']:.3f})"
	)
	return {
		"metrics": metrics,
		"summary": summary,
		"policy_summary": policy_summary,
		"champion": champion,
		"gate": gate,
	}


def score_holdout() -> dict[str, Any]:
	"""Score the frozen champion once on the holdout months."""
	champion_path = MODELS_DIR / "champion.joblib"
	if not champion_path.exists():
		raise FileNotFoundError("No champion found. Run python -m src.score val first.")
	champion = joblib.load(champion_path)
	frame = scored_frame("holdout")
	decision_uplift = read_uplift("holdout", "decision", champion["name"], frame)
	ranking_uplift = read_uplift("holdout", "ranking", champion["ranking_model"], frame)
	test_metrics = score_model(
		champion["name"], frame, decision_uplift, DECISION_OUTCOME, family="decision"
	)
	ranking_metrics = score_model(
		champion["ranking_model"],
		frame,
		ranking_uplift,
		RANKING_OUTCOME,
		family="ranking",
	)
	test_policy = score_policies(frame, uplift_revenue=decision_uplift)
	test_policy["champion"] = test_policy["policy"] == champion["policy"]

	out = SCORES_DIR / "holdout"
	out.mkdir(parents=True, exist_ok=True)
	test_metrics.to_parquet(out / "metrics.parquet", index=False)
	ranking_metrics.to_parquet(out / "ranking_metrics.parquet", index=False)
	test_policy.to_parquet(out / "policy.parquet", index=False)
	model_value = float(
		test_policy.loc[
			test_policy["policy"] == "model", "revenue_90d_per_customer"
		].iloc[0]
	)
	print(f"holdout policy_value {model_value:.4f}")
	return {
		"metrics": test_metrics,
		"ranking_metrics": ranking_metrics,
		"policy": test_policy,
		"champion": champion,
	}


if __name__ == "__main__":
	if len(sys.argv) != 2 or sys.argv[1] not in ("val", "holdout"):
		sys.exit("usage: python -m src.score val|holdout")
	if sys.argv[1] == "val":
		score_val()
	else:
		score_holdout()
