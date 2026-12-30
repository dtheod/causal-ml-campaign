"""Log saved models, feature names, and validation metrics to MLflow.

Usage: python -m src.track
Reads:  outputs/models/, outputs/scores/val/, outputs/features/
Writes: mlflow.db, mlruns/, outputs/mlflow_run_id.txt
"""

import hashlib
import json
from pathlib import Path

import mlflow
import pandas as pd

from src.data import OUTPUTS, ROOT
from src.train_model import MODELS_DIR, load_candidates

TRACKING_DB = ROOT / "mlflow.db"
RUN_ID_PATH = OUTPUTS / "mlflow_run_id.txt"
EXPERIMENT = "pareanight-uplift"


def short_hash(data: bytes) -> str:
	"""First 12 hex characters of a SHA-256 digest."""
	return hashlib.sha256(data).hexdigest()[:12]


def _file_hash(path: Path) -> str:
	return short_hash(path.read_bytes())


def log_run() -> str:
	"""Log the current validation run and return the MLflow run id."""
	artifact = load_candidates()
	features = list(artifact["feature_names"])
	metrics = pd.read_parquet(OUTPUTS / "scores" / "val" / "metrics.parquet")
	policy = pd.read_parquet(OUTPUTS / "scores" / "val" / "policy_value.parquet")
	gate = json.loads(
		(OUTPUTS / "scores" / "val" / "champion_selection.json").read_text()
	)

	mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB}")
	mlflow.set_experiment(EXPERIMENT)
	with mlflow.start_run() as run:
		mlflow.set_tags(
			{
				"source": "manual",
				"train_code": _file_hash(ROOT / "src" / "train_model.py"),
				"feature_code": _file_hash(ROOT / "src" / "features.py"),
			}
		)
		mlflow.log_params(
			{
				"n_features": len(features),
				"feature_set": short_hash(",".join(sorted(features)).encode()),
				"ranking_learners": ",".join(artifact["ranking_models"]),
				"decision_learners": ",".join(artifact["decision_models"]),
			}
		)
		for row in metrics.itertuples(index=False):
			mlflow.log_metric(
				f"val_{row.family}_{row.model}_{row.arm}_auuc", float(row.auuc)
			)
			mlflow.log_metric(
				f"val_{row.family}_{row.model}_{row.arm}_qini", float(row.qini)
			)
		best = policy.sort_values("revenue_90d_per_customer", ascending=False).iloc[0]
		mlflow.log_metric("val_policy_value", float(best["revenue_90d_per_customer"]))
		mlflow.log_metric("val_gain_over_blanket", float(gate["gain"]))
		mlflow.log_text("\n".join(features), "feature_names.txt")
		mlflow.log_artifact(str(MODELS_DIR / "candidates.joblib"))
		mlflow.log_artifact(str(MODELS_DIR / "encoding.joblib"))
		mlflow.log_artifact(str(MODELS_DIR / "champion.joblib"))
		run_id = run.info.run_id
	RUN_ID_PATH.parent.mkdir(parents=True, exist_ok=True)
	RUN_ID_PATH.write_text(run_id)
	print(f"logged mlflow run {run_id}")
	return run_id


if __name__ == "__main__":
	log_run()
