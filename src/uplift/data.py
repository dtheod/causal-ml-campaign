"""Read the synthetic CSV, run checks, and persist balance tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from uplift.config import load_config, project_path
from uplift.features import assert_feature_list_is_clean, feature_columns, leakage_columns

OUTCOME_PREFIX = "outcome_"


def load_raw_csv(path: str | Path | None = None, cfg: DictConfig | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    csv_path = Path(path) if path else project_path(cfg.data.raw_csv)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run scripts/generate_pareanight_host_data.py (seed 42) first."
        )
    return pd.read_csv(csv_path)


def expected_null_columns(df: pd.DataFrame) -> list[str]:
    """Columns allowed to contain nulls (ratings, NPS, e-mail open rate, etc.)."""
    candidates = [
        "avg_game_rating",
        "last_game_rating",
        "days_since_last_game",
        "last_nps_score",
        "email_open_rate_90d",
        "outcome_days_to_return",
        "outcome_bucket_purchased",
        "outcome_list_price_eur",
        "outcome_first_payment_eur",
        "outcome_discount_cost_eur",
    ]
    return [c for c in candidates if c in df.columns]


def check_schema(df: pd.DataFrame, cfg: DictConfig) -> dict[str, object]:
    n_rows, n_cols = df.shape
    arm_shares = (df[cfg.data.treatment_col].value_counts(normalize=True).sort_index()).to_dict()
    post_campaign = [c for c in df.columns if c.startswith(OUTCOME_PREFIX)]
    return {
        "n_rows": n_rows,
        "n_columns": n_cols,
        "arm_shares": arm_shares,
        "n_outcome_cols": len(post_campaign),
        "ok_rows": n_rows == int(cfg.data.n_rows),
        "ok_columns": n_cols == int(cfg.data.n_columns),
    }


def leakage_check(df: pd.DataFrame, cfg: DictConfig | None = None) -> list[str]:
    """Return configured feature columns that leak treatment, IDs, or outcomes."""
    cfg = cfg or load_config()
    return leakage_columns(df, cfg)


def _smd(treated: pd.Series, control: pd.Series) -> float:
    treated = treated.astype(float)
    control = control.astype(float)
    var_t = float(treated.var(ddof=1)) if len(treated) > 1 else 0.0
    var_c = float(control.var(ddof=1)) if len(control) > 1 else 0.0
    pooled = np.sqrt((var_t + var_c) / 2.0)
    if pooled == 0.0 or np.isnan(pooled):
        return 0.0
    return float((treated.mean() - control.mean()) / pooled)


def randomisation_smd(
    df: pd.DataFrame,
    treatment_col: str,
    feature_cols: list[str],
    control_arm: str,
    treatment_arms: list[str],
) -> pd.DataFrame:
    """Standardised mean differences of features for each arm versus control."""
    rows: list[dict[str, object]] = []
    control = df.loc[df[treatment_col] == control_arm]
    for arm in treatment_arms:
        treated = df.loc[df[treatment_col] == arm]
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                treated_col = treated[col].fillna(treated[col].median())
                control_col = control[col].fillna(control[col].median())
                smd = _smd(treated_col, control_col)
                rows.append({"feature": col, "arm": arm, "control": control_arm, "smd": smd})
                continue
            levels = sorted(df[col].astype("string").fillna("missing").unique().tolist())
            for level in levels:
                smd = _smd(
                    (treated[col].astype("string").fillna("missing") == level).astype(float),
                    (control[col].astype("string").fillna("missing") == level).astype(float),
                )
                rows.append(
                    {
                        "feature": f"{col}={level}",
                        "arm": arm,
                        "control": control_arm,
                        "smd": smd,
                    }
                )
    return pd.DataFrame(rows)


def run_data_checks(cfg: DictConfig | None = None) -> dict[str, object]:
    """Load the CSV, fail on schema or leakage problems, and write balance artefacts."""
    cfg = cfg or load_config()
    df = load_raw_csv(cfg=cfg)
    summary = check_schema(df, cfg)
    if not summary["ok_rows"] or not summary["ok_columns"]:
        raise ValueError("Data shape does not match the plan expectations.")
    assert_feature_list_is_clean(df, cfg)
    leaks = leakage_check(df, cfg)
    if leaks:
        raise ValueError(f"Leakage check failed: {leaks}")

    smd = randomisation_smd(
        df,
        treatment_col=cfg.data.treatment_col,
        feature_cols=feature_columns(cfg),
        control_arm=cfg.data.control_arm,
        treatment_arms=list(cfg.data.treatment_arms),
    )
    artifacts_dir = project_path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    smd.to_csv(artifacts_dir / "balance_smd.csv", index=False)
    payload = {
        **summary,
        "max_abs_smd": float(smd["smd"].abs().max()) if len(smd) else 0.0,
        "n_smd_over_0_1": int((smd["smd"].abs() > 0.1).sum()) if len(smd) else 0,
        "leakage_columns": leaks,
    }
    (artifacts_dir / "data_checks.json").write_text(json.dumps(payload, indent=2, default=str))
    return payload


def upload_raw_to_gcp(cfg: DictConfig) -> None:
    """Upload CSV to GCS and load BigQuery raw.pareanight_lapsed_host_winback (day 1)."""
    raise NotImplementedError("GCP upload lands with infra/gcp_setup.sh wiring.")


def main(overrides: list[str] | None = None) -> None:
    from uplift.log import setup_logging

    setup_logging()
    summary = run_data_checks(load_config(overrides))
    print(summary)


if __name__ == "__main__":
    main()
