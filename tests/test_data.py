from pathlib import Path

import pandas as pd
import pytest

from src.data import RAW, assign_split, check_schema, load_raw_csv, modelling_splits
from src.features import leakage_columns

pytestmark = pytest.mark.skipif(not RAW.exists(), reason="raw CSV missing")


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
	return load_raw_csv()


def test_raw_shape_and_arms(raw: pd.DataFrame):
	summary = check_schema(raw)
	assert summary["ok_rows"]
	assert summary["ok_columns"]
	assert set(raw["offer_arm"].unique()) == {
		"no_offer",
		"reminder_only",
		"discount_20",
		"discount_40",
		"free_bucket",
		"bundle_3",
	}


def test_no_feature_leakage(raw: pd.DataFrame):
	assert leakage_columns(raw) == []


def test_splits_are_disjoint_and_cover_every_row(raw: pd.DataFrame):
	splits = modelling_splits(raw)
	ids = [set(frame["host_id"]) for frame in splits.values()]
	assert ids[0].isdisjoint(ids[1])
	assert ids[0].isdisjoint(ids[2])
	assert ids[1].isdisjoint(ids[2])
	assert set.union(*ids) == set(raw["host_id"])
	assert (
		splits["train"]["campaign_month"].max() < splits["val"]["campaign_month"].min()
	)
	assert (
		splits["val"]["campaign_month"].max()
		< splits["holdout"]["campaign_month"].min()
	)


def test_outcome_prefix_convention(raw: pd.DataFrame):
	outcomes = [c for c in raw.columns if c.startswith("outcome_")]
	assert "outcome_returned_30d" in outcomes
	assert "outcome_revenue_90d_eur" in outcomes
	assert Path("data/raw").exists()


def test_split_months_match_original_assignment():
	assert assign_split(pd.DataFrame({"campaign_month": [5, 6, 8]})).tolist() == [
		"train",
		"val",
		"holdout",
	]
