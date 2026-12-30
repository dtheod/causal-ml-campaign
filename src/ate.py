"""Average treatment effects with confidence intervals.

Usage: python -m src.ate
Reads:  data/raw/pareanight_lapsed_host_winback.csv
Writes: outputs/ate/{ate,ate_by_segment,segment_recovery}.parquet
"""

import numpy as np
import pandas as pd

from src.data import (
	CONTROL_ARM,
	DECISION_OUTCOME,
	OUTPUTS,
	RANKING_OUTCOME,
	RETENTION_OUTCOME,
	SEGMENT_COLS,
	TREATMENT_ARMS,
	TREATMENT_COL,
	load_raw_csv,
)

ATE_DIR = OUTPUTS / "ate"
OUTCOMES = [RANKING_OUTCOME, DECISION_OUTCOME, RETENTION_OUTCOME]
Z_975 = 1.959963984540054  # approx 97.5% normal quantile


def difference_in_means(
	df: pd.DataFrame,
	outcome: str,
	arm: str,
	control: str = CONTROL_ARM,
) -> dict[str, float | str]:
	"""Difference in mean outcome between one arm and control, with a normal CI."""
	treated = df.loc[df[TREATMENT_COL] == arm, outcome].astype(float)
	ctrl = df.loc[df[TREATMENT_COL] == control, outcome].astype(float)
	ate = float(treated.mean() - ctrl.mean())
	se = float(
		np.sqrt(treated.var(ddof=1) / len(treated) + ctrl.var(ddof=1) / len(ctrl))
	)
	return {
		"arm": arm,
		"outcome": outcome,
		"ate": ate,
		"se": se,
		"ci_low": ate - Z_975 * se,
		"ci_high": ate + Z_975 * se,
		"n_treat": float(len(treated)),
		"n_control": float(len(ctrl)),
	}


def compute_ate_table(df: pd.DataFrame) -> pd.DataFrame:
	"""ATE of each treatment arm against control, for each reported outcome."""
	rows = [
		difference_in_means(df, outcome=outcome, arm=arm)
		for arm in TREATMENT_ARMS
		for outcome in OUTCOMES
	]
	return pd.DataFrame(rows)


def compute_segment_ate_table(df: pd.DataFrame) -> pd.DataFrame:
	"""ATE inside each lapse reason and lapse type."""
	rows: list[dict[str, float | str]] = []
	for segment_col in SEGMENT_COLS:
		for segment_value, segment_df in df.groupby(segment_col, dropna=False):
			for arm in TREATMENT_ARMS:
				for outcome in OUTCOMES:
					row = difference_in_means(segment_df, outcome=outcome, arm=arm)
					row["segment_col"] = segment_col
					row["segment_value"] = str(segment_value)
					rows.append(row)
	return pd.DataFrame(rows)


def planted_segment_recovery(segment_ate: pd.DataFrame) -> pd.DataFrame:
	"""Compare observed lift with the planted best offer in each segment."""
	rows = []
	checks = [
		("lapse_reason", "payment_failed", RANKING_OUTCOME, "reminder_only"),
		("lapse_reason", "payment_failed", DECISION_OUTCOME, "reminder_only"),
		("lapse_reason", "too_expensive", RANKING_OUTCOME, "free_bucket"),
		("lapse_reason", "too_expensive", DECISION_OUTCOME, "discount_40"),
		("lapse_reason", "not_enough_packs", DECISION_OUTCOME, "bundle_3"),
		("lapse_reason", "friends_lost_interest", DECISION_OUTCOME, "free_bucket"),
		("lapse_type", "involuntary", RANKING_OUTCOME, "reminder_only"),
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


def run_ate(df: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
	"""Compute ATE tables and write them under outputs/ate/."""
	df = load_raw_csv() if df is None else df
	ate = compute_ate_table(df)
	segment_ate = compute_segment_ate_table(df)
	recovery = planted_segment_recovery(segment_ate)
	ATE_DIR.mkdir(parents=True, exist_ok=True)
	ate.to_parquet(ATE_DIR / "ate.parquet", index=False)
	segment_ate.to_parquet(ATE_DIR / "ate_by_segment.parquet", index=False)
	recovery.to_parquet(ATE_DIR / "segment_recovery.parquet", index=False)
	return {"ate": ate, "segment_ate": segment_ate, "recovery": recovery}


if __name__ == "__main__":
	tables = run_ate()
	print(tables["ate"].round(4).to_string(index=False))
	print(tables["recovery"].to_string(index=False))
