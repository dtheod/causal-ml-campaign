"""Train CausalML uplift models and write validation and holdout predictions.

Ranking models predict 30-day return. Decision models predict 90-day revenue.
The uplift random forest is classification-only in this CausalML build, so it
is trained only on return.

Encoding is fit on the training split only: training medians fill numeric
missing values, and categories are one-hot encoded from the training levels.
The original pipeline used this encoding, so it is kept to preserve results.

Usage: python -m src.train_model   (after python -m src.data)
Reads:  outputs/features/{train,val,holdout}.parquet
Writes: outputs/models/*.joblib
        outputs/predictions/{val,holdout}/<family>_<model>.parquet
"""

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from src.data import (
	CONTROL_ARM,
	DECISION_OUTCOME,
	KEYS,
	OUTPUTS,
	RANKING_OUTCOME,
	TREATMENT_ARMS,
	TREATMENT_COL,
	read_features,
)
from src.features import CATEGORICAL, MISSING_FLAGS, NUMERIC

TaskName = Literal["classification", "regression"]

MODELS_DIR = OUTPUTS / "models"
PREDICTIONS_DIR = OUTPUTS / "predictions"
RANKING_LEARNERS = [
	"s_learner",
	"t_learner",
	"x_learner",
	"r_learner",
	"uplift_random_forest_KL",
	"uplift_random_forest_Chi",
]
DECISION_LEARNERS = [
	"s_learner",
	"t_learner",
	"x_learner",
	"r_learner",
]
PARAMS: dict[str, Any] = {
	"n_estimators": 200,
	"learning_rate": 0.05,
	"num_leaves": 31,
	"min_child_samples": 50,
	"subsample": 0.8,
	"colsample_bytree": 0.8,
	"random_state": 42,
}
UPLIFT_RF_PARAMS = {
	"n_estimators": 40,
	"max_depth": 5,
	"min_samples_leaf": 100,
	"random_state": 42,
	"n_jobs": 1,
}
R_LEARNER_FOLDS = 3
SELECTION_BOOTSTRAP = 200


def list_ranking_learners() -> list[str]:
	"""Ranking model names, including both uplift-forest criteria."""
	return list(RANKING_LEARNERS)


def list_decision_learners() -> list[str]:
	"""Revenue model names. The uplift forest is not used for revenue."""
	return list(DECISION_LEARNERS)


def fit_encoding(train: pd.DataFrame) -> dict[str, object]:
	"""Learn numeric medians and dummy columns from the training split."""
	medians = {
		col: float(train[col].median()) if train[col].notna().any() else 0.0
		for col in NUMERIC
	}
	encoded = encode_features(train, {"medians": medians, "dummy_columns": None})
	dummy_columns = [
		col
		for col in encoded.columns
		if col not in NUMERIC and not col.endswith("_missing")
	]
	feature_names = list(encoded.columns)
	leaked = [
		name
		for name in feature_names
		if name.startswith("outcome_")
		or name in {"offer_arm", "discount_pct", "delivery_channel"}
	]
	if leaked:
		raise ValueError(f"Encoded matrix contains leakage columns: {leaked}")
	return {
		"medians": medians,
		"dummy_columns": dummy_columns,
		"feature_names": feature_names,
	}


def encode_features(frame: pd.DataFrame, encoding: dict[str, object]) -> pd.DataFrame:
	"""Apply training medians, missing flags, and one-hot columns."""
	medians = encoding["medians"]
	assert isinstance(medians, dict)
	numeric = frame[NUMERIC].copy()
	for col in MISSING_FLAGS:
		flag = f"{col}_missing"
		# Prefer the flag written by build_features; recompute it if a caller
		# passed a raw frame.
		numeric[flag] = (
			frame[flag] if flag in frame.columns else frame[col].isna().astype(float)
		)
	for col, median in medians.items():
		numeric[col] = numeric[col].fillna(median)

	categoricals = frame[CATEGORICAL].astype("string").fillna("missing")
	dummies = pd.get_dummies(categoricals, prefix=CATEGORICAL, dtype=float)
	dummy_columns = encoding.get("dummy_columns")
	if dummy_columns is not None:
		dummies = dummies.reindex(columns=dummy_columns, fill_value=0.0)
	encoded = pd.concat([numeric, dummies], axis=1)
	feature_names = encoding.get("feature_names")
	if feature_names is not None:
		encoded = encoded.reindex(columns=feature_names, fill_value=0.0)
	return encoded


def _lgbm_classifier() -> LGBMClassifier:
	return LGBMClassifier(verbosity=-1, **PARAMS)


def _lgbm_regressor() -> LGBMRegressor:
	return LGBMRegressor(verbosity=-1, **PARAMS)


def _classification_learner(name: str) -> Any:
	"""Unfitted ranking learner for 30-day return."""
	from causalml.inference.meta import (
		BaseRClassifier,
		BaseSClassifier,
		BaseTClassifier,
		BaseXClassifier,
	)
	from causalml.inference.tree import UpliftRandomForestClassifier

	classifier = _lgbm_classifier()
	regressor = _lgbm_regressor()
	seed = int(PARAMS["random_state"])
	if name == "s_learner":
		return BaseSClassifier(learner=classifier, control_name=CONTROL_ARM)
	if name == "t_learner":
		return BaseTClassifier(learner=classifier, control_name=CONTROL_ARM)
	if name == "x_learner":
		return BaseXClassifier(
			outcome_learner=classifier,
			effect_learner=regressor,
			control_name=CONTROL_ARM,
		)
	if name == "r_learner":
		return BaseRClassifier(
			outcome_learner=classifier,
			effect_learner=regressor,
			control_name=CONTROL_ARM,
			n_fold=R_LEARNER_FOLDS,
			random_state=seed,
		)
	if name.startswith("uplift_random_forest_"):
		criterion = name.removeprefix("uplift_random_forest_")
		return UpliftRandomForestClassifier(
			control_name=CONTROL_ARM,
			evaluationFunction=criterion,
			**UPLIFT_RF_PARAMS,
		)
	raise ValueError(f"Unknown learner {name} for task classification")


def _regression_learner(name: str) -> Any:
	"""Unfitted decision learner for 90-day revenue."""
	from causalml.inference.meta import (
		BaseRRegressor,
		BaseSRegressor,
		BaseTRegressor,
		BaseXRegressor,
	)

	regressor = _lgbm_regressor()
	seed = int(PARAMS["random_state"])
	if name == "s_learner":
		return BaseSRegressor(learner=regressor, control_name=CONTROL_ARM)
	if name == "t_learner":
		return BaseTRegressor(learner=regressor, control_name=CONTROL_ARM)
	if name == "x_learner":
		return BaseXRegressor(learner=regressor, control_name=CONTROL_ARM)
	if name == "r_learner":
		return BaseRRegressor(
			outcome_learner=regressor,
			effect_learner=regressor,
			control_name=CONTROL_ARM,
			n_fold=R_LEARNER_FOLDS,
			random_state=seed,
		)
	raise ValueError(f"Unknown learner {name} for task regression")


def build_learner(name: str, task: TaskName = "classification") -> Any:
	"""Unfitted CausalML learner for one name and task."""
	if task == "classification":
		return _classification_learner(name)
	if task == "regression":
		return _regression_learner(name)
	raise ValueError(f"Unknown learner {name} for task {task}")


def treatment_groups(model: Any) -> list[str]:
	"""Treatment arm names exposed by a fitted CausalML model."""
	if hasattr(model, "t_groups") and model.t_groups is not None:
		return [str(group) for group in model.t_groups]
	if hasattr(model, "classes_"):
		return [str(group) for group in model.classes_ if str(group) != CONTROL_ARM]
	raise AttributeError("Fitted model does not expose treatment group names.")


def predict_uplift(model: Any, features: pd.DataFrame) -> pd.DataFrame:
	"""Predicted uplift of each treatment arm against control."""
	matrix = (
		features.to_numpy()
		if model.__class__.__name__ == "UpliftRandomForestClassifier"
		else features
	)
	raw = np.asarray(model.predict(matrix))
	groups = treatment_groups(model)
	uplift = pd.DataFrame(raw, columns=groups, index=features.index)
	missing = [arm for arm in TREATMENT_ARMS if arm not in uplift.columns]
	if missing:
		raise ValueError(f"Model predictions missing arms: {missing}")
	return uplift[TREATMENT_ARMS]


def fit_learner(
	name: str,
	features: pd.DataFrame,
	treatment: pd.Series,
	outcome: pd.Series,
	task: TaskName = "classification",
) -> Any:
	"""Fit one CausalML learner on the training matrix."""
	model = build_learner(name, task=task)
	# Meta-learners accept a frame; the uplift forest expects arrays, but still
	# calls Series-style helpers on y and treatment in this CausalML build.
	matrix = (
		features.to_numpy() if name.startswith("uplift_random_forest_") else features
	)
	model.fit(matrix, y=outcome, treatment=treatment)
	return model


def _fit_family(
	names: list[str],
	features: pd.DataFrame,
	treatment: pd.Series,
	outcome: pd.Series,
	task: TaskName,
) -> dict[str, Any]:
	models: dict[str, Any] = {}
	for name in names:
		print(f"fitting {name} ({task})")
		models[name] = fit_learner(name, features, treatment, outcome, task=task)
	return models


def prediction_path(split: str, family: str, name: str) -> Path:
	return PREDICTIONS_DIR / split / f"{family}_{name}.parquet"


def write_predictions(
	split: str,
	family: str,
	name: str,
	host_ids: pd.Series,
	uplift: pd.DataFrame,
) -> None:
	"""Save one model's uplift predictions, tied to host_id."""
	path = prediction_path(split, family, name)
	path.parent.mkdir(parents=True, exist_ok=True)
	(
		pd.DataFrame({KEYS[0]: host_ids.to_numpy()})
		.assign(**{arm: uplift[arm].to_numpy() for arm in TREATMENT_ARMS})
		.to_parquet(path, index=False)
	)


def load_candidates() -> dict[str, Any]:
	"""Saved encoding, ranking models, and decision models."""
	path = MODELS_DIR / "candidates.joblib"
	if not path.exists():
		raise FileNotFoundError(f"Missing {path}. Run make train first.")
	return joblib.load(path)


def main() -> None:
	frames = read_features()
	train = frames["train"]
	encoding = fit_encoding(train)
	x_train = encode_features(train, encoding)
	treatment = train[TREATMENT_COL].astype(str)
	ranking_y = train[RANKING_OUTCOME].astype(int)
	decision_y = train[DECISION_OUTCOME].astype(float)

	ranking_models = _fit_family(
		list_ranking_learners(), x_train, treatment, ranking_y, "classification"
	)
	decision_models = _fit_family(
		list_decision_learners(), x_train, treatment, decision_y, "regression"
	)

	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	for stale in MODELS_DIR.glob("*.joblib"):
		stale.unlink()
	artifact = {
		"encoding": encoding,
		"ranking_models": ranking_models,
		"decision_models": decision_models,
		"arms": list(TREATMENT_ARMS),
		"control_arm": CONTROL_ARM,
		"ranking_outcome": RANKING_OUTCOME,
		"decision_outcome": DECISION_OUTCOME,
		"feature_names": encoding["feature_names"],
		"champion": None,
	}
	joblib.dump(artifact, MODELS_DIR / "candidates.joblib")
	joblib.dump(encoding, MODELS_DIR / "encoding.joblib")

	for split in ("val", "holdout"):
		frame = frames[split]
		encoded = encode_features(frame, encoding)
		for name, model in ranking_models.items():
			write_predictions(
				split, "ranking", name, frame[KEYS[0]], predict_uplift(model, encoded)
			)
		for name, model in decision_models.items():
			write_predictions(
				split, "decision", name, frame[KEYS[0]], predict_uplift(model, encoded)
			)
	print(
		f"trained {len(ranking_models)} ranking and {len(decision_models)} "
		f"decision models on {len(train):,} rows"
	)


if __name__ == "__main__":
	main()
