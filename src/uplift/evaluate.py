"""Qini, AUUC, gain curves, and policy-value champion selection."""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd
from causalml.metrics import auuc_score, get_cumgain, qini_score
from loguru import logger
from omegaconf import DictConfig

from uplift.config import load_config, project_path
from uplift.data import load_raw_csv
from uplift.policy import score_policies
from uplift.train import load_candidates, modelling_splits, predict_uplift


def arm_vs_control_frame(
    frame: pd.DataFrame,
    uplift: pd.DataFrame,
    arm: str,
    cfg: DictConfig,
    outcome_col: str | None = None,
) -> pd.DataFrame:
    """Binary evaluation frame for one treatment arm against control."""
    treatment_col = cfg.data.treatment_col
    outcome_col = outcome_col or cfg.models.ranking_outcome
    control = cfg.data.control_arm
    mask = frame[treatment_col].isin([control, arm])
    subset = frame.loc[mask, [treatment_col, outcome_col]].copy()
    subset["y"] = subset[outcome_col].astype(float)
    subset["w"] = (subset[treatment_col] == arm).astype(int)
    # CausalML treats `tau` as the true effect column. The model score must use
    # another name, otherwise AUUC finds no prediction column to rank.
    subset["model"] = uplift.loc[mask, arm].astype(float)
    return subset[["y", "w", "model"]]


def score_arm(
    frame: pd.DataFrame,
    uplift: pd.DataFrame,
    arm: str,
    cfg: DictConfig,
    outcome_col: str | None = None,
) -> dict[str, float]:
    eval_df = arm_vs_control_frame(frame, uplift, arm, cfg, outcome_col=outcome_col)
    auuc = float(
        auuc_score(
            eval_df,
            outcome_col="y",
            treatment_col="w",
            normalize=True,
        ).iloc[0]
    )
    qini = float(
        qini_score(
            eval_df,
            outcome_col="y",
            treatment_col="w",
            normalize=True,
        ).iloc[0]
    )
    return {"arm": arm, "auuc": auuc, "qini": qini, "n": float(len(eval_df))}


def score_model(
    name: str,
    frame: pd.DataFrame,
    uplift: pd.DataFrame,
    cfg: DictConfig,
    outcome_col: str | None = None,
    family: str = "ranking",
) -> pd.DataFrame:
    rows = [
        score_arm(frame, uplift, arm, cfg, outcome_col=outcome_col)
        for arm in cfg.data.treatment_arms
    ]
    scored = pd.DataFrame(rows)
    scored.insert(0, "model", name)
    scored.insert(1, "family", family)
    return scored


def gain_curve(
    frame: pd.DataFrame,
    uplift: pd.DataFrame,
    arm: str,
    model_name: str,
    cfg: DictConfig,
    outcome_col: str | None = None,
    family: str = "ranking",
) -> pd.DataFrame:
    eval_df = arm_vs_control_frame(frame, uplift, arm, cfg, outcome_col=outcome_col)
    curve = get_cumgain(
        eval_df,
        outcome_col="y",
        treatment_col="w",
        normalize=True,
    ).reset_index(names="population_share")
    value_col = "model" if "model" in curve.columns else curve.columns[-1]
    return curve.rename(columns={value_col: "gain"}).assign(
        model=model_name, arm=arm, family=family
    )[["model", "family", "arm", "population_share", "gain"]]


def _score_family(
    models: dict[str, Any],
    frame: pd.DataFrame,
    pipeline: Any,
    arms: list[str],
    control: str,
    cfg: DictConfig,
    outcome_col: str,
    family: str,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame], dict[str, pd.DataFrame]]:
    metric_tables = []
    curve_tables = []
    uplift_by_model: dict[str, pd.DataFrame] = {}
    features = pipeline.transform(frame)
    for name, model in models.items():
        uplift = predict_uplift(model, features, arms, control)
        uplift_by_model[name] = uplift
        metric_tables.append(
            score_model(name, frame, uplift, cfg, outcome_col=outcome_col, family=family)
        )
        for arm in arms:
            curve_tables.append(
                gain_curve(
                    frame,
                    uplift,
                    arm,
                    name,
                    cfg,
                    outcome_col=outcome_col,
                    family=family,
                )
            )
    return metric_tables, curve_tables, uplift_by_model


def _summarise_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(["family", "model"], as_index=False)
        .agg(mean_auuc=("auuc", "mean"), mean_qini=("qini", "mean"))
        .sort_values(["family", "mean_auuc"], ascending=[True, False])
    )


def evaluate_candidates(cfg: DictConfig | None = None) -> dict[str, Any]:
    """Score candidates on validation, pick a champion by policy value, then test once."""
    cfg = cfg or load_config()
    artifact = load_candidates(cfg)
    if not artifact.get("decision_models"):
        raise ValueError("Candidate artefact has no revenue decision models. Run make train.")
    splits = modelling_splits(load_raw_csv(cfg=cfg), cfg)
    pipeline = artifact["pipeline"]
    arms = list(artifact["arms"])
    control = artifact["control_arm"]
    valid = splits["valid"]

    ranking_metrics, ranking_curves, _ = _score_family(
        artifact["ranking_models"],
        valid,
        pipeline,
        arms,
        control,
        cfg,
        cfg.models.ranking_outcome,
        "ranking",
    )
    decision_metrics, decision_curves, decision_uplift = _score_family(
        artifact["decision_models"],
        valid,
        pipeline,
        arms,
        control,
        cfg,
        cfg.models.decision_outcome,
        "decision",
    )

    metrics = pd.concat(ranking_metrics + decision_metrics, ignore_index=True)
    summary = _summarise_metrics(metrics)

    policy_rows = []
    for name, uplift in decision_uplift.items():
        table = score_policies(
            valid,
            cfg,
            uplift_revenue=uplift,
            policies=["model"],
            n_bootstrap=int(cfg.models.n_bootstrap),
        )
        row = table.iloc[0].to_dict()
        row["model"] = name
        policy_rows.append(row)
    policy_summary = pd.DataFrame(policy_rows).sort_values(
        "revenue_90d_per_customer", ascending=False
    )
    champion_name = str(policy_summary.iloc[0]["model"])
    champion = artifact["decision_models"][champion_name]

    test = splits["test"]
    test_features = pipeline.transform(test)
    test_uplift = predict_uplift(champion, test_features, arms, control)
    test_metrics = score_model(
        champion_name,
        test,
        test_uplift,
        cfg,
        outcome_col=cfg.models.decision_outcome,
        family="decision",
    )
    ranking_summary = summary.loc[summary["family"] == "ranking"].sort_values(
        "mean_auuc", ascending=False
    )
    ranking_champion = str(ranking_summary.iloc[0]["model"])
    ranking_test_uplift = predict_uplift(
        artifact["ranking_models"][ranking_champion],
        test_features,
        arms,
        control,
    )
    ranking_test_metrics = score_model(
        ranking_champion,
        test,
        ranking_test_uplift,
        cfg,
        outcome_col=cfg.models.ranking_outcome,
        family="ranking",
    )
    test_policy = score_policies(test, cfg, uplift_revenue=test_uplift)

    artifacts_dir = project_path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(artifacts_dir / "validation_metrics.csv", index=False)
    summary.to_csv(artifacts_dir / "validation_summary.csv", index=False)
    policy_summary.to_csv(artifacts_dir / "validation_policy_value.csv", index=False)
    pd.concat(ranking_metrics, ignore_index=True).to_csv(
        artifacts_dir / "validation_ranking_metrics.csv", index=False
    )
    test_metrics.to_csv(artifacts_dir / "test_metrics.csv", index=False)
    ranking_test_metrics.to_csv(artifacts_dir / "test_ranking_metrics.csv", index=False)
    test_policy.to_csv(artifacts_dir / "policy_test.csv", index=False)
    pd.concat(ranking_curves + decision_curves, ignore_index=True).to_csv(
        artifacts_dir / "validation_gain_curves.csv", index=False
    )

    champion_path = project_path(cfg.models_dir) / "champion.joblib"
    joblib.dump(
        {
            "name": champion_name,
            "model": champion,
            "pipeline": pipeline,
            "arms": arms,
            "control_arm": control,
            "outcome": cfg.models.decision_outcome,
            "ranking_model": ranking_champion,
            "feature_names": artifact["feature_names"],
            "selection_metric": cfg.models.selection_metric,
        },
        champion_path,
    )
    artifact["champion"] = champion_name
    joblib.dump(artifact, project_path(cfg.models_dir) / "candidates.joblib")
    logger.info("champion={} path={}", champion_name, champion_path)
    return {
        "metrics": metrics,
        "summary": summary,
        "policy_summary": policy_summary,
        "champion": champion_name,
        "ranking_champion": ranking_champion,
        "test_metrics": test_metrics,
        "test_policy": test_policy,
        "curves": pd.concat(ranking_curves + decision_curves, ignore_index=True),
        "champion_path": champion_path,
    }


def main(overrides: list[str] | None = None) -> None:
    from uplift.log import setup_logging

    setup_logging()
    result = evaluate_candidates(load_config(overrides))
    print(result["policy_summary"].round(4).to_string(index=False))
    print("champion", result["champion"])
    print(result["test_policy"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
