import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uplift.ate import run_ate
from uplift.config import load_config, project_path
from uplift.refute import (
    difference_in_means_binary,
    refute_bootstrap,
    refute_contrast,
    refute_data_subset,
    refute_placebo_treatment,
    refute_random_common_cause,
    refute_requested,
    refute_unobserved_confounder,
    robustness_value,
    run_refutation,
    two_arm_frame,
)


def _load_generator():
    path = Path("scripts/generate_pareanight_host_data.py")
    spec = importlib.util.spec_from_file_location("pareanight_gen", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.generate


def _rct_frame(n: int = 2000, ate: float = 0.25, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    treat = rng.integers(0, 2, size=n)
    x = rng.normal(size=n)
    y = 0.1 + ate * treat + 0.3 * x + rng.normal(scale=0.5, size=n)
    return pd.DataFrame(
        {
            "offer_arm": np.where(treat == 1, "discount_20", "no_offer"),
            "outcome_returned_30d": y,
            "age": 20 + 10 * x,
            "days_since_lapse": rng.integers(10, 80, size=n),
        }
    )


def _confounded_frame(n: int = 2000, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    treat = (u + rng.normal(scale=0.3, size=n) > 0).astype(int)
    y = 1.5 * u + 0.05 * treat + rng.normal(scale=0.3, size=n)
    return pd.DataFrame(
        {
            "offer_arm": np.where(treat == 1, "discount_20", "no_offer"),
            "outcome_returned_30d": y,
            "age": 30 + u,
            "days_since_lapse": 40 + 5 * u,
        }
    )


@pytest.fixture(scope="module")
def generated():
    generate = _load_generator()
    return generate(n=2500, seed=7)


def test_two_arm_frame_marks_binary_treatment():
    df = _rct_frame()
    frame = two_arm_frame(df, "offer_arm", "discount_20", "no_offer")
    assert set(frame["_treat"].unique()) <= {0, 1}
    assert set(frame["offer_arm"].unique()) == {"discount_20", "no_offer"}


def test_placebo_collapses_rct_effect():
    df = _rct_frame(ate=0.4)
    frame = two_arm_frame(df, "offer_arm", "discount_20", "no_offer")
    result = refute_placebo_treatment(
        frame, "outcome_returned_30d", "discount_20", num_simulations=40, seed=0
    )
    assert abs(result["estimated_effect"]) > 0.2
    assert abs(result["new_effect"]) < 0.08
    assert result["passed"]


def test_random_common_cause_leaves_ols_stable():
    df = _rct_frame()
    frame = two_arm_frame(df, "offer_arm", "discount_20", "no_offer")
    result = refute_random_common_cause(
        frame,
        "outcome_returned_30d",
        "discount_20",
        ["age", "days_since_lapse"],
        num_simulations=30,
        seed=1,
    )
    assert abs(result["new_effect"] - result["estimated_effect"]) < 0.05
    assert result["passed"]


def test_subset_and_bootstrap_are_stable_on_rct():
    df = _rct_frame()
    frame = two_arm_frame(df, "offer_arm", "discount_20", "no_offer")
    subset = refute_data_subset(
        frame, "outcome_returned_30d", "discount_20", num_simulations=30, seed=2
    )
    boot = refute_bootstrap(
        frame, "outcome_returned_30d", "discount_20", num_simulations=30, seed=3
    )
    assert abs(subset["new_effect"] - subset["estimated_effect"]) < 0.08
    assert abs(boot["new_effect"] - boot["estimated_effect"]) < 0.08
    assert subset["passed"]
    assert boot["passed"]


def test_rct_is_more_robust_than_confounded_assignment():
    rct = two_arm_frame(_rct_frame(n=3000, ate=0.3), "offer_arm", "discount_20", "no_offer")
    conf = two_arm_frame(_confounded_frame(n=3000), "offer_arm", "discount_20", "no_offer")
    rct_sens = refute_unobserved_confounder(
        rct, "outcome_returned_30d", "discount_20", ["age", "days_since_lapse"], seed=4
    )
    conf_sens = refute_unobserved_confounder(
        conf, "outcome_returned_30d", "discount_20", ["days_since_lapse"], seed=4
    )
    assert rct_sens["robustness_value"] > conf_sens["robustness_value"]
    dim = difference_in_means_binary(
        conf["outcome_returned_30d"].to_numpy(), conf["_treat"].to_numpy()
    )
    # Confounded DIM is far from the planted 0.05 effect.
    assert abs(dim - 0.05) > 0.4


def test_robustness_value_increases_with_t_stat():
    weak = robustness_value(t_stat=1.0, dof=100)
    strong = robustness_value(t_stat=8.0, dof=100)
    assert 0 < weak < strong < 1


def test_generated_sample_refuters_run(generated):
    cfg = load_config()
    rows = refute_contrast(
        generated,
        outcome=cfg.data.outcomes.ranking,
        treatment_col=cfg.data.treatment_col,
        arm="discount_40",
        control=cfg.data.control_arm,
        covariates=list(cfg.features.numeric),
        num_simulations=20,
        seed=11,
    )
    names = {row["refuter"] for row in rows}
    assert names == {
        "placebo_treatment",
        "random_common_cause",
        "data_subset",
        "bootstrap",
        "unobserved_confounder",
    }
    placebo = next(row for row in rows if row["refuter"] == "placebo_treatment")
    assert abs(placebo["new_effect"]) < abs(placebo["estimated_effect"])
    assert all(np.isfinite(row["estimated_effect"]) for row in rows)


def test_default_ate_does_not_run_refuters(tmp_path, monkeypatch):
    cfg = load_config()
    csv_path = project_path(cfg.data.raw_csv)
    if not csv_path.exists():
        pytest.skip(f"raw CSV missing at {csv_path}")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    monkeypatch.setattr("uplift.ate.project_path", lambda *parts: tmp_path.joinpath(*parts))
    tables = run_ate(cfg)
    assert "refutation" not in tables
    assert not (artifacts / "ate_refutation.csv").exists()
    assert not refute_requested(cfg)


def test_run_refutation_writes_table(generated, tmp_path, monkeypatch):
    cfg = load_config()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    monkeypatch.setattr("uplift.refute.project_path", lambda *parts: tmp_path.joinpath(*parts))
    tables = run_refutation(
        cfg,
        df=generated,
        num_simulations=12,
        seed=5,
        arms=["reminder_only"],
        outcomes=[cfg.data.outcomes.ranking],
    )
    assert (artifacts / "ate_refutation.csv").exists()
    assert len(tables["refutation"]) == 5
    assert set(tables["refutation"]["refuter"]) == {
        "placebo_treatment",
        "random_common_cause",
        "data_subset",
        "bootstrap",
        "unobserved_confounder",
    }
