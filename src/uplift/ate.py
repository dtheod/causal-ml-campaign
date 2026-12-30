"""Average treatment effects with confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from uplift.config import load_config, project_path
from uplift.data import load_raw_csv


def difference_in_means(
    df: pd.DataFrame,
    outcome: str,
    treatment_col: str,
    arm: str,
    control: str,
    alpha: float = 0.05,
) -> dict[str, float]:
    treated = df.loc[df[treatment_col] == arm, outcome].astype(float)
    ctrl = df.loc[df[treatment_col] == control, outcome].astype(float)
    ate = float(treated.mean() - ctrl.mean())
    se = float(np.sqrt(treated.var(ddof=1) / len(treated) + ctrl.var(ddof=1) / len(ctrl)))
    z = 1.959963984540054  # approx 97.5% normal quantile
    _ = alpha
    return {
        "arm": arm,
        "outcome": outcome,
        "ate": ate,
        "se": se,
        "ci_low": ate - z * se,
        "ci_high": ate + z * se,
        "n_treat": float(len(treated)),
        "n_control": float(len(ctrl)),
    }


def _outcome_names(cfg: DictConfig) -> list[str]:
    return [
        cfg.data.outcomes.ranking,
        cfg.data.outcomes.decision,
        cfg.data.outcomes.retention,
    ]


def compute_ate_table(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    rows = []
    for arm in cfg.data.treatment_arms:
        for outcome in _outcome_names(cfg):
            rows.append(
                difference_in_means(
                    df,
                    outcome=outcome,
                    treatment_col=cfg.data.treatment_col,
                    arm=arm,
                    control=cfg.data.control_arm,
                )
            )
    return pd.DataFrame(rows)


def compute_segment_ate_table(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    rows = []
    for segment_col in cfg.data.segment_cols:
        for segment_value, segment_df in df.groupby(segment_col, dropna=False):
            for arm in cfg.data.treatment_arms:
                for outcome in _outcome_names(cfg):
                    row = difference_in_means(
                        segment_df,
                        outcome=outcome,
                        treatment_col=cfg.data.treatment_col,
                        arm=arm,
                        control=cfg.data.control_arm,
                    )
                    row["segment_col"] = segment_col
                    row["segment_value"] = str(segment_value)
                    rows.append(row)
    return pd.DataFrame(rows)


def planted_segment_recovery(segment_ate: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Compare observed reminder and discount lift in the planted segments."""
    decision = cfg.data.outcomes.decision
    ranking = cfg.data.outcomes.ranking
    rows = []
    checks = [
        ("lapse_reason", "payment_failed", ranking, "reminder_only"),
        ("lapse_reason", "payment_failed", decision, "bundle_3"),
        ("lapse_reason", "too_expensive", ranking, "free_bucket"),
        ("lapse_reason", "too_expensive", decision, "discount_40"),
        ("lapse_reason", "not_enough_packs", decision, "bundle_3"),
        ("lapse_type", "involuntary", ranking, "reminder_only"),
    ]
    for segment_col, segment_value, outcome, expected_arm in checks:
        subset = segment_ate.loc[
            (segment_ate["segment_col"] == segment_col)
            & (segment_ate["segment_value"] == segment_value)
            & (segment_ate["outcome"] == outcome)
        ]
        if subset.empty:
            continue
        best = subset.sort_values("ate", ascending=False).iloc[0]
        rows.append(
            {
                "segment_col": segment_col,
                "segment_value": segment_value,
                "outcome": outcome,
                "expected_best_arm": expected_arm,
                "observed_best_arm": best["arm"],
                "observed_best_ate": float(best["ate"]),
                "matches_planted_story": bool(best["arm"] == expected_arm),
            }
        )
    return pd.DataFrame(rows)


def run_ate(cfg: DictConfig | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_config()
    df = load_raw_csv(cfg=cfg)
    ate = compute_ate_table(df, cfg)
    segment_ate = compute_segment_ate_table(df, cfg)
    recovery = planted_segment_recovery(segment_ate, cfg)
    artifacts_dir = project_path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ate.to_csv(artifacts_dir / "ate.csv", index=False)
    segment_ate.to_csv(artifacts_dir / "ate_by_segment.csv", index=False)
    recovery.to_csv(artifacts_dir / "segment_recovery.csv", index=False)
    tables = {"ate": ate, "segment_ate": segment_ate, "recovery": recovery}
    from uplift.refute import refute_requested, run_refutation

    if refute_requested(cfg):
        tables["refutation"] = run_refutation(cfg=cfg, df=df)["refutation"]
    return tables


def main(overrides: list[str] | None = None) -> None:
    from uplift.log import setup_logging

    setup_logging()
    tables = run_ate(load_config(overrides))
    print(tables["ate"].round(4).to_string(index=False))
    print(tables["recovery"].to_string(index=False))
    if "refutation" in tables:
        from uplift.refute import format_refutation_report

        print(format_refutation_report(tables["ate"], tables["refutation"]))


if __name__ == "__main__":
    main()
