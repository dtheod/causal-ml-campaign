"""CausalML learners and MLflow tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from loguru import logger
from omegaconf import DictConfig

from uplift.config import load_config, project_path
from uplift.data import load_raw_csv
from uplift.features import FeaturePipeline, prepare_model_frame
from uplift.log import setup_logging

TaskName = Literal["classification", "regression"]


def _expand_learners(learners: list[str], cfg: DictConfig) -> list[str]:
    if "uplift_random_forest" in learners:
        criteria = list(cfg.models.uplift_rf_criteria)
        learners = [name for name in learners if name != "uplift_random_forest"]
        learners.extend([f"uplift_random_forest_{criterion}" for criterion in criteria])
    return learners


def list_ranking_learners(cfg: DictConfig) -> list[str]:
    return _expand_learners(list(cfg.models.ranking_learners), cfg)


def list_decision_learners(cfg: DictConfig) -> list[str]:
    learners = list(cfg.models.decision_learners)
    if "uplift_random_forest" in learners:
        raise ValueError(
            "Uplift random forest in this CausalML build is classification-only. "
            "Keep it on ranking_learners and use S/T/X/R regressors for revenue."
        )
    return learners


def list_candidate_learners(cfg: DictConfig) -> list[str]:
    """Backward-compatible alias for ranking learners."""
    return list_ranking_learners(cfg)


def _lgbm_classifier(cfg: DictConfig) -> LGBMClassifier:
    params = dict(cfg.models.lightgbm)
    return LGBMClassifier(verbosity=-1, **params)


def _lgbm_regressor(cfg: DictConfig) -> LGBMRegressor:
    params = dict(cfg.models.lightgbm)
    return LGBMRegressor(verbosity=-1, **params)


def build_learner(name: str, cfg: DictConfig, task: TaskName = "classification") -> Any:
    from causalml.inference.meta import (
        BaseRClassifier,
        BaseRRegressor,
        BaseSClassifier,
        BaseSRegressor,
        BaseTClassifier,
        BaseTRegressor,
        BaseXClassifier,
        BaseXRegressor,
    )
    from causalml.inference.tree import UpliftRandomForestClassifier

    control = cfg.data.control_arm
    classifier = _lgbm_classifier(cfg)
    regressor = _lgbm_regressor(cfg)
    seed = int(cfg.models.lightgbm.random_state)

    if task == "classification":
        if name == "s_learner":
            return BaseSClassifier(learner=classifier, control_name=control)
        if name == "t_learner":
            return BaseTClassifier(learner=classifier, control_name=control)
        if name == "x_learner":
            return BaseXClassifier(
                outcome_learner=classifier,
                effect_learner=regressor,
                control_name=control,
            )
        if name == "r_learner":
            return BaseRClassifier(
                outcome_learner=classifier,
                effect_learner=regressor,
                control_name=control,
                n_fold=3,
                random_state=seed,
            )
        if name.startswith("uplift_random_forest_"):
            criterion = name.removeprefix("uplift_random_forest_")
            return UpliftRandomForestClassifier(
                control_name=control,
                n_estimators=40,
                max_depth=5,
                min_samples_leaf=100,
                evaluationFunction=criterion,
                random_state=seed,
                n_jobs=1,
            )
    if task == "regression":
        if name == "s_learner":
            return BaseSRegressor(learner=regressor, control_name=control)
        if name == "t_learner":
            return BaseTRegressor(learner=regressor, control_name=control)
        if name == "x_learner":
            return BaseXRegressor(learner=regressor, control_name=control)
        if name == "r_learner":
            return BaseRRegressor(
                outcome_learner=regressor,
                effect_learner=regressor,
                control_name=control,
                n_fold=3,
                random_state=seed,
            )
    raise ValueError(f"Unknown learner {name} for task {task}")


def treatment_groups(model: Any, control_arm: str) -> list[str]:
    if hasattr(model, "t_groups") and model.t_groups is not None:
        return [str(group) for group in model.t_groups]
    if hasattr(model, "classes_"):
        return [str(group) for group in model.classes_ if str(group) != control_arm]
    raise AttributeError("Fitted model does not expose treatment group names.")


def predict_uplift(
    model: Any,
    X: pd.DataFrame,
    arms: list[str],
    control_arm: str,
) -> pd.DataFrame:
    features = X.to_numpy() if model.__class__.__name__ == "UpliftRandomForestClassifier" else X
    raw = np.asarray(model.predict(features))
    groups = treatment_groups(model, control_arm)
    uplift = pd.DataFrame(raw, columns=groups, index=X.index)
    missing = [arm for arm in arms if arm not in uplift.columns]
    if missing:
        raise ValueError(f"Model predictions missing arms: {missing}")
    return uplift[arms]


def fit_learner(
    name: str,
    X: pd.DataFrame,
    treatment: pd.Series,
    y: pd.Series,
    cfg: DictConfig,
    task: TaskName = "classification",
) -> Any:
    model = build_learner(name, cfg, task=task)
    # Meta-learners accept a frame; the uplift forest expects arrays, but still
    # calls Series-style helpers on y and treatment in this CausalML build.
    features = X.to_numpy() if name.startswith("uplift_random_forest_") else X
    model.fit(features, y=y, treatment=treatment)
    return model


def modelling_splits(
    df: pd.DataFrame,
    cfg: DictConfig,
) -> dict[str, pd.DataFrame]:
    framed = prepare_model_frame(df, cfg)
    return {
        "train": framed.loc[framed["split"] == "train"].copy(),
        "valid": framed.loc[framed["split"] == "valid"].copy(),
        "test": framed.loc[framed["split"] == "test"].copy(),
    }


def _fit_family(
    names: list[str],
    X_train: pd.DataFrame,
    treatment: pd.Series,
    y_train: pd.Series,
    cfg: DictConfig,
    task: TaskName,
) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for name in names:
        logger.info("fitting {} ({})", name, task)
        models[name] = fit_learner(name, X_train, treatment, y_train, cfg, task=task)
    return models


def train_candidates(cfg: DictConfig | None = None) -> dict[str, Any]:
    """Fit ranking models on 30-day return and decision models on revenue."""
    cfg = cfg or load_config()
    df = load_raw_csv(cfg=cfg)
    splits = modelling_splits(df, cfg)
    pipeline = FeaturePipeline.from_config(cfg).fit(splits["train"])

    X_train = pipeline.transform(splits["train"])
    treatment = splits["train"][cfg.data.treatment_col].astype(str)
    ranking_y = splits["train"][cfg.models.ranking_outcome].astype(int)
    decision_y = splits["train"][cfg.models.decision_outcome].astype(float)
    arms = list(cfg.data.treatment_arms)

    ranking_models = _fit_family(
        list_ranking_learners(cfg),
        X_train,
        treatment,
        ranking_y,
        cfg,
        "classification",
    )
    decision_models = _fit_family(
        list_decision_learners(cfg),
        X_train,
        treatment,
        decision_y,
        cfg,
        "regression",
    )

    artifact = {
        "pipeline": pipeline,
        "ranking_models": ranking_models,
        "decision_models": decision_models,
        "models": ranking_models,
        "arms": arms,
        "control_arm": cfg.data.control_arm,
        "ranking_outcome": cfg.models.ranking_outcome,
        "decision_outcome": cfg.models.decision_outcome,
        "outcome": cfg.models.decision_outcome,
        "feature_names": pipeline.feature_names_,
        "champion": None,
    }
    models_dir = project_path(cfg.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / "candidates.joblib"
    joblib.dump(artifact, artifact_path)
    logger.info("wrote {}", artifact_path)

    _log_mlflow(cfg, artifact_path, list(ranking_models), list(decision_models))
    return {
        "artifact_path": artifact_path,
        "splits": splits,
        "pipeline": pipeline,
        "ranking_models": ranking_models,
        "decision_models": decision_models,
        "models": ranking_models,
        "arms": arms,
    }


def load_candidates(cfg: DictConfig | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    path = project_path(cfg.models_dir) / "candidates.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run make train first.")
    artifact = joblib.load(path)
    if "decision_models" not in artifact and "models" in artifact:
        artifact["ranking_models"] = artifact["models"]
        artifact["decision_models"] = {}
    return artifact


def _log_mlflow(
    cfg: DictConfig,
    artifact_path: Path,
    ranking_names: list[str],
    decision_names: list[str],
) -> None:
    try:
        import mlflow
    except ImportError:
        logger.info("mlflow not installed; skipping tracking")
        return
    tracking_dir = project_path(cfg.mlflow_tracking_uri)
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_dir / 'mlflow.db'}")
    mlflow.set_experiment(cfg.project_name)
    with mlflow.start_run(run_name="train_candidates"):
        mlflow.log_param("ranking_learners", ",".join(ranking_names))
        mlflow.log_param("decision_learners", ",".join(decision_names))
        mlflow.log_param("ranking_outcome", cfg.models.ranking_outcome)
        mlflow.log_param("decision_outcome", cfg.models.decision_outcome)
        mlflow.log_artifact(str(artifact_path))


def main(overrides: list[str] | None = None) -> None:
    setup_logging()
    result = train_candidates(load_config(overrides))
    print(
        {
            "ranking_models": list(result["ranking_models"]),
            "decision_models": list(result["decision_models"]),
            "artifact_path": str(result["artifact_path"]),
        }
    )


if __name__ == "__main__":
    main()
