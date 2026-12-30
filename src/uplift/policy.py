"""Margin decision rule and IPW policy value."""

from __future__ import annotations

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from uplift.config import load_config, project_path
from uplift.data import load_raw_csv
from uplift.train import load_candidates, modelling_splits, predict_uplift


def choose_arm(
    uplift_revenue: dict[str, float],
    sending_cost_eur: float,
    revenue_floor_eur: float = 0.0,
    control_arm: str = "no_offer",
) -> str:
    """Pick the arm with the best incremental revenue net of sending cost."""
    best_arm = control_arm
    best_value = revenue_floor_eur
    for arm, value in uplift_revenue.items():
        net = value - sending_cost_eur
        if net > best_value:
            best_arm = arm
            best_value = net
    return best_arm


def recommend_arms(
    uplift_revenue: pd.DataFrame,
    sending_cost_eur: float,
    revenue_floor_eur: float = 0.0,
    control_arm: str = "no_offer",
) -> pd.Series:
    chosen = [
        choose_arm(
            record,
            sending_cost_eur=sending_cost_eur,
            revenue_floor_eur=revenue_floor_eur,
            control_arm=control_arm,
        )
        for record in uplift_revenue.to_dict(orient="records")
    ]
    return pd.Series(chosen, index=uplift_revenue.index, name="recommended_arm")


def ipw_policy_value(
    rewards: np.ndarray,
    assigned: np.ndarray,
    propensity: np.ndarray,
    recommended: np.ndarray,
) -> float:
    """Hajek inverse-propensity estimate of policy value."""
    mask = assigned == recommended
    if not np.any(mask):
        return 0.0
    weights = 1.0 / propensity[mask]
    return float(np.sum(rewards[mask] * weights) / np.sum(weights))


def _policy_recommendations(
    frame: pd.DataFrame,
    uplift_revenue: pd.DataFrame | None,
    policy_name: str,
    cfg: DictConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(frame)
    control = cfg.data.control_arm
    arms = [control, *list(cfg.data.treatment_arms)]
    if policy_name == "no_offer":
        return np.repeat(control, n)
    if policy_name in set(cfg.data.treatment_arms):
        return np.repeat(policy_name, n)
    if policy_name == "random":
        return rng.choice(np.array(arms, dtype=object), size=n)
    if policy_name == "model":
        if uplift_revenue is None:
            raise ValueError("Model policy needs revenue uplift predictions.")
        return recommend_arms(
            uplift_revenue,
            sending_cost_eur=float(cfg.policy.sending_cost_eur),
            revenue_floor_eur=float(cfg.policy.revenue_floor_eur),
            control_arm=control,
        ).to_numpy()
    raise ValueError(f"Unknown policy: {policy_name}")


def score_policies(
    frame: pd.DataFrame,
    cfg: DictConfig,
    uplift_revenue: pd.DataFrame | None = None,
    policies: list[str] | None = None,
    n_bootstrap: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """IPW value of baseline and model policies, with bootstrap intervals."""
    if policies is None:
        # Baselines name every arm; skip arms left out of `data.treatment_arms`.
        known = {cfg.data.control_arm, *cfg.data.treatment_arms, "random", "model"}
        policies = [name for name in cfg.policy.baselines if name in known]
    n_bootstrap = int(cfg.policy.bootstrap_samples if n_bootstrap is None else n_bootstrap)
    seed = int(cfg.policy.bootstrap_seed if seed is None else seed)
    rng = np.random.default_rng(seed)
    report_n = float(cfg.policy.report_per_n)
    assigned = frame[cfg.data.treatment_col].astype(str).to_numpy()
    propensity = frame[cfg.data.propensity_col].astype(float).to_numpy()
    revenue = frame[cfg.policy.decision_outcome].astype(float).to_numpy()
    reactivation = frame[cfg.data.outcomes.ranking].astype(float).to_numpy()
    discount_spend = (
        frame["outcome_discount_cost_eur"].astype(float).to_numpy()
        if "outcome_discount_cost_eur" in frame.columns
        else np.zeros(len(frame))
    )

    needed = list(dict.fromkeys(["no_offer", *policies]))
    recs = {name: _policy_recommendations(frame, uplift_revenue, name, cfg, rng) for name in needed}
    rows = []
    no_offer_value = ipw_policy_value(revenue, assigned, propensity, recs["no_offer"])
    no_offer_react = ipw_policy_value(reactivation, assigned, propensity, recs["no_offer"])
    for name in policies:
        recommended = recs[name]
        value = ipw_policy_value(revenue, assigned, propensity, recommended)
        react = ipw_policy_value(reactivation, assigned, propensity, recommended)
        spend = ipw_policy_value(discount_spend, assigned, propensity, recommended)
        boot = []
        if n_bootstrap > 0:
            for _ in range(n_bootstrap):
                idx = rng.integers(0, len(frame), len(frame))
                boot.append(
                    ipw_policy_value(
                        revenue[idx],
                        assigned[idx],
                        propensity[idx],
                        recommended[idx],
                    )
                )
        rows.append(
            {
                "policy": name,
                "revenue_90d_per_customer": value,
                "incremental_revenue_vs_no_offer": value - no_offer_value,
                "revenue_90d_per_1k": value * report_n,
                "incremental_returns_per_1k": (react - no_offer_react) * report_n,
                "discount_spend_per_1k": spend * report_n,
                "revenue_ci_low": float(np.quantile(boot, 0.025)) if boot else np.nan,
                "revenue_ci_high": float(np.quantile(boot, 0.975)) if boot else np.nan,
                "offer_share_no_offer": float(np.mean(recommended == cfg.data.control_arm)),
            }
        )
    return pd.DataFrame(rows)


def run_policy(cfg: DictConfig | None = None) -> pd.DataFrame:
    """Score the saved champion policy on the held-out test months."""
    cfg = cfg or load_config()
    artifact = load_candidates(cfg)
    if "decision_models" not in artifact:
        raise FileNotFoundError("Candidate artefact is missing decision models. Run make train.")
    champion_name = artifact.get("champion")
    champion_path = project_path(cfg.models_dir) / "champion.joblib"
    if champion_path.exists():
        import joblib

        champion_bundle = joblib.load(champion_path)
        champion_name = champion_bundle["name"]
        champion_policy = champion_bundle.get("policy", "model")
        model = champion_bundle["model"]
        pipeline = champion_bundle["pipeline"]
    else:
        if champion_name is None:
            raise FileNotFoundError("No champion found. Run make evaluate first.")
        model = artifact["decision_models"][champion_name]
        pipeline = artifact["pipeline"]
        champion_policy = "model"

    splits = modelling_splits(load_raw_csv(cfg=cfg), cfg)
    test = splits["test"]
    uplift = predict_uplift(
        model,
        pipeline.transform(test),
        list(artifact["arms"]),
        artifact["control_arm"],
    )
    table = score_policies(test, cfg, uplift_revenue=uplift)
    table["champion"] = table["policy"] == champion_policy
    artifacts_dir = project_path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(artifacts_dir / "policy_test.csv", index=False)
    return table


def main(overrides: list[str] | None = None) -> None:
    from uplift.log import setup_logging

    setup_logging()
    table = run_policy(load_config(overrides))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
