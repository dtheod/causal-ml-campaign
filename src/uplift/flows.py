"""Prefect wrappers around the library pipeline."""

from __future__ import annotations

import argparse
import os

from uplift.config import project_path

os.environ.setdefault("PREFECT_HOME", str(project_path(".prefect")))
os.environ.setdefault("PREFECT_SERVER_ALLOW_EPHEMERAL_MODE", "true")

from prefect import flow  # noqa: E402

from uplift.ate import run_ate  # noqa: E402
from uplift.config import load_config  # noqa: E402
from uplift.data import load_raw_csv, run_data_checks  # noqa: E402
from uplift.evaluate import evaluate_candidates  # noqa: E402
from uplift.features import FeaturePipeline  # noqa: E402
from uplift.log import setup_logging  # noqa: E402
from uplift.policy import run_policy  # noqa: E402
from uplift.register import write_model_card  # noqa: E402
from uplift.train import modelling_splits, train_candidates  # noqa: E402


@flow(name="data", log_prints=True)
def data_flow() -> dict[str, object]:
    setup_logging()
    return run_data_checks()


@flow(name="features", log_prints=True)
def features_flow() -> dict[str, object]:
    setup_logging()
    cfg = load_config()
    splits = modelling_splits(load_raw_csv(cfg=cfg), cfg)
    pipeline = FeaturePipeline.from_config(cfg).fit(splits["train"])
    return {
        "n_features": len(pipeline.feature_names_),
        "split_counts": {name: len(frame) for name, frame in splits.items()},
    }


@flow(name="ate", log_prints=True)
def ate_flow() -> list[dict[str, object]]:
    setup_logging()
    return run_ate()["ate"].to_dict(orient="records")


@flow(name="train", log_prints=True)
def train_flow() -> dict[str, object]:
    setup_logging()
    result = train_candidates()
    return {
        "ranking_models": list(result["ranking_models"]),
        "decision_models": list(result["decision_models"]),
        "artifact_path": str(result["artifact_path"]),
    }


@flow(name="evaluate", log_prints=True)
def evaluate_flow() -> dict[str, object]:
    setup_logging()
    result = evaluate_candidates()
    return {
        "champion": result["champion"],
        "champion_kind": result["champion_kind"],
        "champion_policy": result["champion_policy"],
        "ranking_champion": result["ranking_champion"],
        "policy_summary": result["policy_summary"].to_dict(orient="records"),
        "test_policy": result["test_policy"].to_dict(orient="records"),
    }


@flow(name="policy", log_prints=True)
def policy_flow() -> list[dict[str, object]]:
    setup_logging()
    return run_policy().to_dict(orient="records")


@flow(name="register", log_prints=True)
def register_flow() -> dict[str, str]:
    setup_logging()
    cfg = load_config()
    return {"model_card": str(write_model_card(cfg))}


@flow(name="monitor", log_prints=True)
def monitor_flow() -> dict[str, object]:
    setup_logging()
    cfg = load_config()
    return {"cron": str(cfg.gcp.scheduler.cron), "status": "placeholder"}


@flow(name="uplift-pipeline", log_prints=True)
def pipeline_flow() -> dict[str, object]:
    setup_logging()
    data_flow()
    features_flow()
    ate_flow()
    trained = train_flow()
    evaluated = evaluate_flow()
    policy = policy_flow()
    return {"train": trained, "evaluate": evaluated, "policy": policy}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a tracked Prefect flow.")
    parser.add_argument(
        "flow",
        choices=[
            "data",
            "features",
            "ate",
            "train",
            "evaluate",
            "policy",
            "register",
            "monitor",
            "all",
        ],
    )
    args = parser.parse_args()
    flows = {
        "data": data_flow,
        "features": features_flow,
        "ate": ate_flow,
        "train": train_flow,
        "evaluate": evaluate_flow,
        "policy": policy_flow,
        "register": register_flow,
        "monitor": monitor_flow,
        "all": pipeline_flow,
    }
    flows[args.flow]()


if __name__ == "__main__":
    main()
