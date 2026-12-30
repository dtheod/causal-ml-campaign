import pandas as pd
import pytest

from src.data import assign_split
from src.features import (
	FEATURE_GROUPS,
	assert_feature_list_is_clean,
	build_features,
	feature_columns,
	leakage_columns,
)
from src.train_model import encode_features, fit_encoding


def _row(**overrides: object) -> dict[str, object]:
	row: dict[str, object] = {col: 1.0 for col in feature_columns()}
	row.update(
		{
			"host_id": "H1",
			"campaign_id": "PN-2026-W01",
			"campaign_month": 1,
			"country": "GR",
			"app_language": "el",
			"platform": "ios",
			"gender": "female",
			"acquisition_channel": "tiktok",
			"last_bucket": "trivia",
			"lapse_type": "voluntary",
			"lapse_reason": "too_expensive",
			"offer_arm": "no_offer",
			"assignment_propensity": 0.25,
			"avg_game_rating": None,
			"last_game_rating": 4.0,
			"days_since_last_game": 40.0,
			"last_nps_score": None,
			"email_open_rate_90d": 0.3,
			"outcome_returned_30d": 1,
		}
	)
	row.update(overrides)
	return row


def test_assign_split_by_campaign_month():
	df = pd.DataFrame({"campaign_month": [1, 7, 8, 9, 6]})
	assert assign_split(df).tolist() == ["train", "val", "holdout", "holdout", "val"]


def test_assign_split_rejects_unknown_month():
	with pytest.raises(ValueError, match="campaign_month"):
		assign_split(pd.DataFrame({"campaign_month": [10]}))


def test_leakage_columns_flags_discount_pct(monkeypatch: pytest.MonkeyPatch):
	from src import features

	monkeypatch.setattr(features, "NUMERIC", [*features.NUMERIC, "discount_pct"])
	df = pd.DataFrame({col: [0] for col in features.feature_columns()})
	df["discount_pct"] = 20
	assert "discount_pct" in features.leakage_columns(df)


def test_clean_feature_list_has_no_leakage():
	df = pd.DataFrame({col: [1] for col in feature_columns()})
	df["offer_arm"] = "no_offer"
	assert leakage_columns(df) == []
	assert_feature_list_is_clean(df)


def test_build_features_keeps_rows_and_missing_flags():
	raw = pd.DataFrame([_row(), _row(host_id="H2", avg_game_rating=4.2)])
	out = build_features(raw)
	assert out["host_id"].tolist() == ["H1", "H2"]
	assert out["avg_game_rating_missing"].tolist() == [1.0, 0.0]
	assert pd.isna(out.loc[0, "avg_game_rating"])
	assert set(FEATURE_GROUPS["missing"]) <= set(out.columns)
	assert "offer_arm" in out.columns


def test_build_features_works_without_label():
	raw = pd.DataFrame([_row()]).drop(columns=["outcome_returned_30d"])
	out = build_features(raw)
	assert "outcome_returned_30d" not in out.columns
	assert len(out) == 1


def test_encoding_is_fit_on_train_and_aligns_unseen_categories():
	train = build_features(pd.DataFrame([_row(), _row(host_id="H2", country="GB")]))
	encoding = fit_encoding(train)
	later = build_features(pd.DataFrame([_row(host_id="H3", country="US")]))
	encoded = encode_features(later, encoding)
	assert list(encoded.columns) == encoding["feature_names"]
	assert encoded.isna().sum().sum() == 0
	assert "country_US" not in encoded.columns
	assert encoded.filter(like="country_").to_numpy().sum() == 0.0
