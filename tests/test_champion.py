import numpy as np
import pandas as pd

from src.score import champion_artefact, select_champion

ARMS = ["no_offer", "reminder_only", "discount_20"]
PROPENSITY = {"no_offer": 0.4, "reminder_only": 0.3, "discount_20": 0.3}


def _toy_rct(n: int = 3000) -> pd.DataFrame:
	"""Segment A responds to discount_20, segment B to reminder_only."""
	rng = np.random.default_rng(0)
	arm = rng.choice(ARMS, size=n, p=list(PROPENSITY.values()))
	segment_a = rng.random(n) < 0.5
	best = np.where(segment_a, "discount_20", "reminder_only")
	revenue = np.where(arm == best, 4.0, np.where(arm == "no_offer", 1.0, 1.5))
	return pd.DataFrame(
		{
			"offer_arm": arm,
			"assignment_propensity": pd.Series(arm).map(PROPENSITY).to_numpy(),
			"outcome_revenue_90d_eur": revenue,
			"outcome_returned_30d": (revenue > 2).astype(int),
			"segment_a": segment_a,
		}
	)


def _uplift(frame: pd.DataFrame, discount_for_a: bool) -> pd.DataFrame:
	a = (
		frame["segment_a"].to_numpy()
		if discount_for_a
		else np.zeros(len(frame), dtype=bool)
	)
	return pd.DataFrame(
		{
			"reminder_only": np.where(a, 0.5, 3.0),
			"discount_20": np.where(a, 3.0, 0.5),
			"discount_40": 0.0,
			"free_bucket": 0.0,
			"bundle_3": 0.0,
		},
		index=frame.index,
	)


def test_model_is_champion_when_it_beats_every_blanket_arm():
	frame = _toy_rct()
	candidates, winner, gate = select_champion(
		frame, {"good": _uplift(frame, discount_for_a=True)}, n_bootstrap=100
	)
	assert gate["gain_ci_low"] > 0
	assert winner["kind"] == "model"
	assert winner["model"] == "good"
	assert set(candidates.loc[candidates["kind"] == "blanket", "policy"]) >= set(ARMS)


def test_blanket_arm_is_champion_when_the_model_does_not_beat_it():
	frame = _toy_rct()
	# Negative uplift sends no offer to everyone, so a blanket paid arm wins.
	_, winner, gate = select_champion(
		frame,
		{"weak": _uplift(frame, discount_for_a=False) - 10.0},
		n_bootstrap=100,
	)
	assert gate["model_wins"] is False
	assert winner["kind"] == "blanket"
	assert winner["policy"] in {"reminder_only", "discount_20"}


def test_champion_artefact_keeps_the_fitted_model_and_encoding():
	model = object()
	ranking = object()
	encoding = {"feature_names": ["age"]}
	artifact = {
		"decision_models": {"x_learner": model},
		"ranking_models": {"s_learner": ranking},
		"encoding": encoding,
		"arms": ["reminder_only", "discount_20"],
		"control_arm": "no_offer",
		"feature_names": ["age"],
	}
	bundle = champion_artefact(artifact, "x_learner", "model", "model", "s_learner")
	assert bundle["model"] is model
	assert bundle["encoding"] is encoding
	assert bundle["ranking_estimator"] is ranking
	assert bundle["name"] == "x_learner"
	assert bundle["policy"] == "model"
