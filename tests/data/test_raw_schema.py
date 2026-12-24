from pathlib import Path

import pytest

from uplift.config import load_config, project_path
from uplift.data import check_schema, leakage_check, load_raw_csv, randomisation_smd
from uplift.features import feature_columns


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def df(cfg):
    path = project_path(cfg.data.raw_csv)
    if not path.exists():
        pytest.skip(f"raw CSV missing at {path}")
    return load_raw_csv(cfg=cfg)


def test_raw_shape_and_arms(df, cfg):
    summary = check_schema(df, cfg)
    assert summary["ok_rows"]
    assert summary["ok_columns"]
    arms = set(df[cfg.data.treatment_col].unique())
    expected = set(cfg.data.treatment_arms) | {cfg.data.control_arm}
    assert arms == expected


def test_no_feature_leakage(df, cfg):
    assert leakage_check(df, cfg) == []


def test_randomisation_smd_is_small_for_age(df, cfg):
    smd = randomisation_smd(
        df,
        treatment_col=cfg.data.treatment_col,
        feature_cols=["age"],
        control_arm=cfg.data.control_arm,
        treatment_arms=list(cfg.data.treatment_arms),
    )
    assert set(smd["arm"]) == set(cfg.data.treatment_arms)
    assert smd["smd"].abs().max() < 0.1
    assert "age" in feature_columns(cfg)


def test_outcome_prefix_convention(df):
    outcomes = [c for c in df.columns if c.startswith("outcome_")]
    assert "outcome_returned_30d" in outcomes
    assert "outcome_revenue_90d_eur" in outcomes
    assert Path("data/raw").exists()
