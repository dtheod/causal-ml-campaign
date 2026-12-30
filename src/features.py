"""Feature definitions for the Pareanight winback experiment.

One row is one lapsed host in a weekly campaign. `build_features` keeps the
pre-campaign columns and adds a missing-value flag for each rating, NPS, and
e-mail field that can be unknown. Treatment, propensity, identifiers, dates,
and outcome columns stay in the frame when they are present, but they are not
model inputs.

FEATURE_GROUPS is the allowlist of raw model inputs. Training fills numeric
medians and one-hot encodes categories from the training split only.

Usage: imported by `src.data`. Not run as its own stage.
"""

import pandas as pd

OUTCOME_PREFIX = "outcome_"

# Pre-campaign numeric attributes. Original names are kept.
NUMERIC = [
	"campaign_month",
	"is_holiday_period",
	"local_price_index",
	"age",
	"typical_group_size",
	"budget_preference",
	"n_past_purchases",
	"ever_used_discount",
	"last_discount_pct",
	"last_price_paid_eur",
	"lifetime_revenue_eur",
	"days_since_lapse",
	"tenure_days",
	"games_hosted_total",
	"games_hosted_last_90d",
	"avg_game_rating",
	"last_game_rating",
	"days_since_last_game",
	"last_nps_score",
	"app_opens_30d",
	"packs_browsed_30d",
	"paywall_views_30d",
	"push_opt_in",
	"email_opt_in",
	"email_open_rate_90d",
]

# Original category values are kept. Training encodes them later.
CATEGORICAL = [
	"country",
	"app_language",
	"platform",
	"gender",
	"acquisition_channel",
	"last_bucket",
	"lapse_type",
	"lapse_reason",
]

# These fields are missing when the host has no games, no NPS, or no e-mail.
MISSING_FLAGS = [
	"avg_game_rating",
	"last_game_rating",
	"days_since_last_game",
	"last_nps_score",
	"email_open_rate_90d",
]

FEATURE_GROUPS: dict[str, list[str]] = {
	"numeric": NUMERIC,
	"categorical": CATEGORICAL,
	"missing": [f"{col}_missing" for col in MISSING_FLAGS],
}

KEYS = ["host_id", "campaign_id"]
DATE_COLS = ["campaign_date", "lapse_date", "signup_date"]
TREATMENT_COL = "offer_arm"
PROPENSITY_COL = "assignment_propensity"
# Assigned with the arm, so they are not features.
LEAKAGE_COLS = [
	"offer_arm",
	"assignment_propensity",
	"discount_pct",
	"delivery_channel",
]


def feature_columns() -> list[str]:
	"""Raw numeric and categorical model inputs, before encoding."""
	return [*NUMERIC, *CATEGORICAL]


def model_feature_names() -> list[str]:
	"""Every name listed in FEATURE_GROUPS, in group order."""
	return [name for cols in FEATURE_GROUPS.values() for name in cols]


def leakage_columns(df: pd.DataFrame) -> list[str]:
	"""Return model inputs that are treatments, outcomes, IDs, or dates."""
	forbidden = set(LEAKAGE_COLS)
	forbidden.update(KEYS)
	forbidden.update(DATE_COLS)
	forbidden.update(col for col in df.columns if str(col).startswith(OUTCOME_PREFIX))
	return sorted(col for col in feature_columns() if col in forbidden)


def assert_feature_list_is_clean(df: pd.DataFrame) -> None:
	"""Fail if a model input is missing or is a leakage column."""
	leaks = leakage_columns(df)
	if leaks:
		raise ValueError(f"Feature list contains leakage columns: {leaks}")
	missing = [col for col in feature_columns() if col not in df.columns]
	if missing:
		raise ValueError(f"Feature list columns missing from frame: {missing}")


def _add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
	"""Flag unknown ratings, NPS, and e-mail rates. Leave the original NaN."""
	flags = {f"{col}_missing": df[col].isna().astype(float) for col in MISSING_FLAGS}
	return df.assign(**flags)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
	"""Raw campaign rows -> one feature row per host, in the original row order."""
	assert_feature_list_is_clean(raw)
	keep = [
		*[col for col in KEYS if col in raw.columns],
		*[col for col in DATE_COLS if col in raw.columns],
		TREATMENT_COL,
		PROPENSITY_COL,
		*feature_columns(),
		*[col for col in raw.columns if str(col).startswith(OUTCOME_PREFIX)],
	]
	# Keep only columns that exist so inference rows without outcomes still work.
	present = [col for col in dict.fromkeys(keep) if col in raw.columns]
	return raw[present].pipe(_add_missing_flags)
