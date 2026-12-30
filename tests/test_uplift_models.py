import numpy as np
import pandas as pd
import pytest

from src.data import TREATMENT_ARMS
from src.features import build_features
from src.score import arm_vs_control_frame, score_arm
from src.train_model import encode_features, fit_encoding, fit_learner, predict_uplift


def _toy_frame(n: int = 400) -> pd.DataFrame:
	rng = np.random.default_rng(0)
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
	return pd.DataFrame(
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
			"campaign_month": rng.integers(1, 7, size=n),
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
			"assignment_propensity": 0.15,
			"outcome_returned_30d": (rng.random(n) < 0.15).astype(int),
		}
	)


def test_encoding_is_numeric_and_aligned():
	df = build_features(_toy_frame())
	encoding = fit_encoding(df.iloc[:300])
	transformed = encode_features(df.iloc[300:], encoding)
	assert transformed.shape[0] == 100
	assert list(transformed.columns) == encoding["feature_names"]
	assert transformed.isna().sum().sum() == 0
	assert "offer_arm" not in transformed.columns
	assert "outcome_returned_30d" not in transformed.columns


def test_t_learner_predicts_one_column_per_arm(monkeypatch: pytest.MonkeyPatch):
	from src import train_model

	monkeypatch.setitem(train_model.PARAMS, "n_estimators", 10)
	df = build_features(_toy_frame())
	encoding = fit_encoding(df)
	features = encode_features(df, encoding)
	model = fit_learner(
		"t_learner",
		features,
		df["offer_arm"],
		df["outcome_returned_30d"],
	)
	uplift = predict_uplift(model, features)
	assert list(uplift.columns) == TREATMENT_ARMS
	assert uplift.shape == (len(df), 5)

	eval_df = arm_vs_control_frame(df, uplift, "discount_20", "outcome_returned_30d")
	assert set(eval_df["w"].unique()) <= {0, 1}
	scored = score_arm(df, uplift, "discount_20", "outcome_returned_30d")
	assert np.isfinite(scored["auuc"])


def test_revenue_t_learner_predicts_one_column_per_arm(monkeypatch: pytest.MonkeyPatch):
	from src import train_model

	monkeypatch.setitem(train_model.PARAMS, "n_estimators", 10)
	raw = _toy_frame()
	raw["outcome_revenue_90d_eur"] = raw["outcome_returned_30d"] * 4.99
	df = build_features(raw)
	encoding = fit_encoding(df)
	features = encode_features(df, encoding)
	model = fit_learner(
		"t_learner",
		features,
		df["offer_arm"],
		df["outcome_revenue_90d_eur"],
		task="regression",
	)
	uplift = predict_uplift(model, features)
	assert list(uplift.columns) == TREATMENT_ARMS
	assert uplift.shape == (len(df), 5)
