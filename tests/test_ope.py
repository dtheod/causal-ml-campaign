import importlib.util

import numpy as np
import pandas as pd

from src.data import ROOT
from src.ope import (
	cross_fit_q,
	dm_value,
	dr_value,
	evaluate_policies,
	ht_ipw_value,
	snipw_value,
	switch_dr_value,
)
from src.policy import ipw_policy_value

GENERATOR_PATH = ROOT / "scripts" / "generate_pareanight_host_data.py"


def _generator():
	spec = importlib.util.spec_from_file_location(
		"generate_pareanight_host_data", GENERATOR_PATH
	)
	assert spec is not None and spec.loader is not None
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	return module


def test_snipw_matches_pipeline_hajek_ipw():
	rewards = np.array([10.0, 0.0, 5.0, 2.0])
	assigned = np.array(["a", "b", "a", "b"])
	propensity = np.array([0.5, 0.5, 0.25, 0.5])
	recommended = np.array(["a", "a", "a", "b"])
	assert snipw_value(rewards, assigned, propensity, recommended) == ipw_policy_value(
		rewards, assigned, propensity, recommended
	)


def test_ht_ipw_and_snipw_recover_blanket_value_on_toy_rct():
	rng = np.random.default_rng(0)
	n = 2000
	assigned = rng.choice(["no_offer", "discount_20"], size=n, p=[0.5, 0.5])
	propensity = np.full(n, 0.5)
	rewards = np.where(assigned == "discount_20", 4.0, 1.0)
	recommended = np.repeat("discount_20", n)
	ht = ht_ipw_value(rewards, assigned, propensity, recommended)
	sn = snipw_value(rewards, assigned, propensity, recommended)
	assert abs(ht - 4.0) < 0.15
	assert abs(sn - 4.0) < 0.15


def test_dr_equals_dm_when_residuals_are_zero():
	rewards = np.array([1.0, 3.0, 2.0])
	assigned = np.array(["no_offer", "discount_20", "no_offer"])
	propensity = np.array([0.5, 0.5, 0.5])
	recommended = np.array(["discount_20", "discount_20", "no_offer"])
	# Columns follow ARMS: no_offer, reminder_only, discount_20, ...
	q_hat = np.array(
		[
			[1.0, 0.0, 3.0, 0.0, 0.0, 0.0],
			[1.0, 0.0, 3.0, 0.0, 0.0, 0.0],
			[2.0, 0.0, 4.0, 0.0, 0.0, 0.0],
		]
	)
	assert dr_value(rewards, assigned, propensity, recommended, q_hat) == dm_value(
		q_hat, recommended
	)


def test_switch_dr_matches_dm_when_tau_is_zero_and_dr_when_tau_is_large():
	rewards = np.array([1.0, 4.0, 2.0, 0.0])
	assigned = np.array(["no_offer", "discount_20", "no_offer", "discount_20"])
	propensity = np.array([0.2, 0.2, 0.2, 0.2])
	recommended = np.repeat("discount_20", 4)
	q_hat = np.tile(np.array([1.5, 2.5, 0.0, 0.0, 0.0, 0.0]), (4, 1))
	dm = dm_value(q_hat, recommended)
	dr = dr_value(rewards, assigned, propensity, recommended, q_hat)
	assert (
		switch_dr_value(
			rewards, assigned, propensity, recommended, q_hat, switch_tau=0.0
		)
		== dm
	)
	assert (
		switch_dr_value(
			rewards, assigned, propensity, recommended, q_hat, switch_tau=100.0
		)
		== dr
	)


def test_default_generator_csv_schema_is_unchanged():
	gen = _generator()
	df = gen.generate(200, 42)
	assert df.shape[1] == 54
	assert "z" not in df.columns
	logged, latents = gen.generate(200, 42, return_latents=True)
	assert list(logged.columns) == list(df.columns)
	assert latents["z"].shape == (200,)


def test_targeted_propensities_are_positive_and_sum_to_one():
	gen = _generator()
	hosts, _ = gen.host_features(300, 0)
	probs = gen.assignment_probabilities(hosts, "targeted")
	assert probs.shape == (300, 6)
	assert np.all(probs > 0)
	np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_cross_fit_q_and_evaluate_policies_on_toy_frame():
	rng = np.random.default_rng(1)
	n = 240
	arms = rng.choice(
		[
			"no_offer",
			"reminder_only",
			"discount_20",
			"discount_40",
			"free_bucket",
			"bundle_3",
		],
		size=n,
	)
	frame = pd.DataFrame(
		{
			"host_id": [f"H{i}" for i in range(n)],
			"campaign_id": "PN-2026-W01",
			"country": rng.choice(["GR", "GB"], size=n),
			"app_language": rng.choice(["el", "en"], size=n),
			"platform": rng.choice(["ios", "android"], size=n),
			"gender": rng.choice(["female", "male"], size=n),
			"acquisition_channel": rng.choice(["tiktok", "friend_invite"], size=n),
			"last_bucket": rng.choice(["icebreaker", "trivia"], size=n),
			"lapse_type": rng.choice(["voluntary", "involuntary"], size=n),
			"lapse_reason": rng.choice(["too_expensive", "payment_failed"], size=n),
			"campaign_month": 6,
			"is_holiday_period": 0,
			"local_price_index": 1.0,
			"age": rng.integers(18, 40, size=n),
			"typical_group_size": rng.integers(3, 10, size=n),
			"budget_preference": rng.integers(1, 4, size=n),
			"n_past_purchases": 2,
			"ever_used_discount": 0,
			"last_discount_pct": 0,
			"last_price_paid_eur": 4.99,
			"lifetime_revenue_eur": 9.98,
			"days_since_lapse": rng.integers(10, 120, size=n),
			"tenure_days": 80,
			"games_hosted_total": 4,
			"games_hosted_last_90d": 2,
			"avg_game_rating": 4.1,
			"last_game_rating": 4.0,
			"days_since_last_game": 40.0,
			"last_nps_score": 7.0,
			"app_opens_30d": rng.integers(0, 6, size=n),
			"packs_browsed_30d": 1,
			"paywall_views_30d": 0,
			"push_opt_in": 1,
			"email_opt_in": 1,
			"email_open_rate_90d": 0.3,
			"offer_arm": arms,
			"assignment_propensity": 1.0 / 6.0,
			"outcome_revenue_90d_eur": np.where(arms == "discount_40", 3.0, 1.0)
			+ rng.normal(0, 0.1, n),
		}
	)
	from src.features import build_features

	featured = build_features(frame)
	q_hat = cross_fit_q(featured, n_folds=3, seed=0)
	assert q_hat.shape == (n, 6)
	recs = {
		"discount_40": np.repeat("discount_40", n),
		"no_offer": np.repeat("no_offer", n),
	}
	table = evaluate_policies(featured, recs, q_hat, n_bootstrap=20, seed=0)
	values = table.pivot(
		index="policy", columns="estimator", values="revenue_90d_per_customer"
	)
	assert values.loc["discount_40", "dr"] > values.loc["no_offer", "dr"]
	assert set(table["estimator"]) == {
		"ipw",
		"ht_ipw",
		"snipw",
		"dm",
		"dr",
		"switch_dr",
	}
