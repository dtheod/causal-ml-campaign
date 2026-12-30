"""Load the synthetic campaign CSV, check it, and write split feature files.

Campaign-month splits:
- train:   months 1-5
- val:     months 6-7   (used to compare models and choose the champion)
- holdout: months 8-9   (checked only at the end)

Val and holdout feature files keep treatment and propensity, because scoring
needs them, and drop outcome columns. Labels for those splits are written
separately and loaded only by the scorer.

Usage: python -m src.data
Reads:  data/raw/pareanight_lapsed_host_winback.csv
Writes: outputs/features/{train,val,holdout}.parquet
        outputs/labels/{val,holdout}.parquet
        outputs/checks/{balance_smd.parquet,data_checks.json}
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import (
	KEYS,
	OUTCOME_PREFIX,
	PROPENSITY_COL,
	TREATMENT_COL,
	assert_feature_list_is_clean,
	build_features,
	feature_columns,
	leakage_columns,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "pareanight_lapsed_host_winback.csv"
OUTPUTS = ROOT / "outputs"
FEATURES_DIR = OUTPUTS / "features"
LABELS_DIR = OUTPUTS / "labels"
CHECKS_DIR = OUTPUTS / "checks"

N_ROWS = 60_000
N_COLUMNS = 54
CONTROL_ARM = "no_offer"
TREATMENT_ARMS = [
	"reminder_only",
	"discount_20",
	"discount_40",
	"free_bucket",
	"bundle_3",
]
EXPECTED_ARM_SHARES = {
	"no_offer": 0.25,
	"reminder_only": 0.15,
	"discount_20": 0.15,
	"discount_40": 0.15,
	"free_bucket": 0.15,
	"bundle_3": 0.15,
}
RANKING_OUTCOME = "outcome_returned_30d"
DECISION_OUTCOME = "outcome_revenue_90d_eur"
RETENTION_OUTCOME = "outcome_active_day_90"
SEGMENT_COLS = ["lapse_reason", "lapse_type"]
GENERATOR_SEED = 42

# Same month assignment as the original valid/test split.
SPLITS: dict[str, list[int]] = {
	"train": [1, 2, 3, 4, 5],
	"val": [6, 7],
	"holdout": [8, 9],
}

LABEL_COLS = [
	TREATMENT_COL,
	PROPENSITY_COL,
	RANKING_OUTCOME,
	DECISION_OUTCOME,
	RETENTION_OUTCOME,
	"outcome_discount_cost_eur",
	*SEGMENT_COLS,
]


def load_raw_csv(path: Path | None = None) -> pd.DataFrame:
	"""Read the raw campaign table."""
	csv_path = path or RAW
	if not csv_path.exists():
		raise FileNotFoundError(
			f"Missing {csv_path}. Run scripts/generate_pareanight_host_data.py "
			f"(seed {GENERATOR_SEED}) first."
		)
	return pd.read_csv(csv_path)


def check_schema(df: pd.DataFrame) -> dict[str, object]:
	"""Row count, column count, and arm shares of the raw table."""
	n_rows, n_cols = df.shape
	arm_shares = df[TREATMENT_COL].value_counts(normalize=True).sort_index().to_dict()
	post_campaign = [c for c in df.columns if c.startswith(OUTCOME_PREFIX)]
	return {
		"n_rows": n_rows,
		"n_columns": n_cols,
		"arm_shares": arm_shares,
		"n_outcome_cols": len(post_campaign),
		"ok_rows": n_rows == N_ROWS,
		"ok_columns": n_cols == N_COLUMNS,
	}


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
	feature_cols: list[str] | None = None,
) -> pd.DataFrame:
	"""Standardised mean differences of features for each arm versus control."""
	feature_cols = feature_cols or feature_columns()
	rows: list[dict[str, object]] = []
	control = df.loc[df[TREATMENT_COL] == CONTROL_ARM]
	for arm in TREATMENT_ARMS:
		treated = df.loc[df[TREATMENT_COL] == arm]
		for col in feature_cols:
			if pd.api.types.is_numeric_dtype(df[col]):
				# Balance uses the arm median only for this diagnostic, not for modelling.
				treated_col = treated[col].fillna(treated[col].median())
				control_col = control[col].fillna(control[col].median())
				rows.append(
					{
						"feature": col,
						"arm": arm,
						"control": CONTROL_ARM,
						"smd": _smd(treated_col, control_col),
					}
				)
				continue
			levels = sorted(
				df[col].astype("string").fillna("missing").unique().tolist()
			)
			for level in levels:
				smd = _smd(
					(treated[col].astype("string").fillna("missing") == level).astype(
						float
					),
					(control[col].astype("string").fillna("missing") == level).astype(
						float
					),
				)
				rows.append(
					{
						"feature": f"{col}={level}",
						"arm": arm,
						"control": CONTROL_ARM,
						"smd": smd,
					}
				)
	return pd.DataFrame(rows)


def assign_split(df: pd.DataFrame) -> pd.Series:
	"""Split name for each row, from campaign_month."""
	month = df["campaign_month"].astype(int)
	split = pd.Series(index=df.index, dtype="object")
	for name, months in SPLITS.items():
		split = split.mask(month.isin(months), name)
	if split.isna().any():
		missing = sorted(month[split.isna()].unique().tolist())
		raise ValueError(f"campaign_month values not covered by SPLITS: {missing}")
	return split


def keep_configured_arms(df: pd.DataFrame) -> pd.DataFrame:
	"""Keep rows of the configured arms and rescale propensity if an arm is left out.

	Arms were assigned at random with fixed shares, so the remaining rows are still
	a randomised experiment.
	"""
	arms = [CONTROL_ARM, *TREATMENT_ARMS]
	out = df.loc[df[TREATMENT_COL].isin(arms)].copy()
	if len(out) < len(df):
		kept_share = float(sum(EXPECTED_ARM_SHARES[arm] for arm in arms))
		out[PROPENSITY_COL] = out[PROPENSITY_COL].astype(float) / kept_share
	return out


def prepare_model_frame(df: pd.DataFrame) -> pd.DataFrame:
	"""Attach the campaign-month split and keep the rows of the configured arms."""
	assert_feature_list_is_clean(df)
	return keep_configured_arms(df).assign(split=lambda d: assign_split(d))


def modelling_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
	"""Train, val, and holdout frames from the raw campaign table."""
	framed = prepare_model_frame(df)
	return {name: framed.loc[framed["split"] == name].copy() for name in SPLITS}


def run_data_checks(df: pd.DataFrame | None = None) -> dict[str, object]:
	"""Fail on schema or leakage problems and write the balance tables."""
	df = load_raw_csv() if df is None else df
	summary = check_schema(df)
	if not summary["ok_rows"] or not summary["ok_columns"]:
		raise ValueError("Data shape does not match the plan expectations.")
	assert_feature_list_is_clean(df)
	leaks = leakage_columns(df)
	if leaks:
		raise ValueError(f"Leakage check failed: {leaks}")

	smd = randomisation_smd(df)
	CHECKS_DIR.mkdir(parents=True, exist_ok=True)
	smd.to_parquet(CHECKS_DIR / "balance_smd.parquet", index=False)
	payload = {
		**summary,
		"max_abs_smd": float(smd["smd"].abs().max()) if len(smd) else 0.0,
		"n_smd_over_0_1": int((smd["smd"].abs() > 0.1).sum()) if len(smd) else 0,
		"leakage_columns": leaks,
	}
	(CHECKS_DIR / "data_checks.json").write_text(
		json.dumps(payload, indent=2, default=str)
	)
	return payload


def _outcome_columns(df: pd.DataFrame) -> list[str]:
	return [col for col in df.columns if str(col).startswith(OUTCOME_PREFIX)]


def write_split_files(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
	"""Build features and write one feature file per split."""
	FEATURES_DIR.mkdir(parents=True, exist_ok=True)
	LABELS_DIR.mkdir(parents=True, exist_ok=True)
	frames = modelling_splits(df)
	written = {}
	for name, frame in frames.items():
		features = build_features(frame)
		if name == "train":
			# Training needs the training labels. Later splits hide them.
			saved = features
		else:
			saved = features.drop(columns=_outcome_columns(features))
			labels = frame[[KEYS[0], *[c for c in LABEL_COLS if c in frame.columns]]]
			labels.to_parquet(LABELS_DIR / f"{name}.parquet", index=False)
		saved.to_parquet(FEATURES_DIR / f"{name}.parquet", index=False)
		written[name] = saved
		print(f"{name}: {saved[KEYS[0]].nunique():,} hosts, {len(saved):,} rows")
	return written


def read_features() -> dict[str, pd.DataFrame]:
	"""The saved feature frames for each split."""
	return {name: pd.read_parquet(FEATURES_DIR / f"{name}.parquet") for name in SPLITS}


def load_labels(name: str) -> pd.DataFrame:
	"""Outcomes and assignment columns for one scored split."""
	if name == "train":
		raise ValueError("train labels stay on the training feature file")
	return pd.read_parquet(LABELS_DIR / f"{name}.parquet")


def scored_frame(name: str) -> pd.DataFrame:
	"""Feature rows joined to the labels the scorer is allowed to read."""
	features = read_features()[name]
	if name == "train":
		return features
	labels = load_labels(name)
	# Treatment is already on the feature file; labels add the outcomes.
	outcome_cols = [c for c in labels.columns if c not in features.columns]
	return features.merge(labels[[KEYS[0], *outcome_cols]], on=KEYS[0], how="left")


if __name__ == "__main__":
	raw = load_raw_csv()
	summary = run_data_checks(raw)
	print(
		f"rows {summary['n_rows']:,}, max |SMD| {summary['max_abs_smd']:.4f}, "
		f"SMD > 0.1: {summary['n_smd_over_0_1']}"
	)
	write_split_files(raw)
