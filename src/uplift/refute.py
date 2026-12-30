"""DoWhy-style refutation checks for the project's difference-in-means ATE.

The campaign estimator in ``uplift.ate`` reports arm-versus-control average
effects and Wald intervals. Those numbers are not falsified. This module adds
optional placebo, random-common-cause, subset/bootstrap, and unobserved-
confounder checks inspired by DoWhy's refuters:

https://www.pywhy.org/dowhy/main/user_guide/effect_inference/refute.html

DoWhy is not a project dependency. The lockfile already pins CausalML,
scikit-learn, SciPy, and statsmodels; adding DoWhy would enlarge that graph
without changing the estimator under test. The checks below re-estimate the
same two-arm contrasts with NumPy.

Default pipeline targets (``make ate``, ``make evaluate``) do not call this
module. Run ``make refute`` or ``python -m uplift.refute``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.stats import norm

from uplift.ate import difference_in_means
from uplift.config import load_config, project_path
from uplift.data import load_raw_csv
from uplift.features import feature_columns

DEFAULT_NUM_SIMULATIONS = 100
DEFAULT_SUBSET_FRACTION = 0.8
DEFAULT_SEED = 42
SIGNIFICANCE_LEVEL = 0.05
PLACEBO_ABS_TOL = 0.25  # |placebo ATE| must be < 25% of |original ATE|
STABILITY_REL_TOL = 0.25  # |new - original| / |original| for RCC / subset
SENSITIVITY_R2 = 0.05  # partial R^2 of a hypothetical unobserved confounder
ROBUSTNESS_VALUE_MIN = 0.05


def _as_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(DEFAULT_SEED if seed is None else seed)


def two_arm_frame(
    df: pd.DataFrame,
    treatment_col: str,
    arm: str,
    control: str,
) -> pd.DataFrame:
    """Rows assigned to ``arm`` or ``control``, with a binary treatment flag."""
    mask = df[treatment_col].isin([arm, control])
    subset = df.loc[mask].copy()
    subset["_treat"] = (subset[treatment_col] == arm).astype(int)
    return subset.reset_index(drop=True)


def difference_in_means_binary(outcome: np.ndarray, treat: np.ndarray) -> float:
    """ATE as mean(Y | T=1) - mean(Y | T=0)."""
    treated = outcome[treat == 1]
    control = outcome[treat == 0]
    if len(treated) == 0 or len(control) == 0:
        return float("nan")
    return float(treated.mean() - control.mean())


def _numeric_matrix(frame: pd.DataFrame, covariates: list[str]) -> np.ndarray:
    cols = []
    for name in covariates:
        if name not in frame.columns:
            continue
        series = pd.to_numeric(frame[name], errors="coerce")
        median = float(series.median()) if series.notna().any() else 0.0
        cols.append(series.fillna(median).to_numpy(dtype=float))
    if not cols:
        return np.zeros((len(frame), 0), dtype=float)
    return np.column_stack(cols)


def ols_ate(
    outcome: np.ndarray,
    treat: np.ndarray,
    covariates: np.ndarray | None = None,
) -> float:
    """Coefficient on treatment in Y ~ 1 + T + X."""
    n = len(outcome)
    pieces = [np.ones(n, dtype=float), treat.astype(float)]
    if covariates is not None and covariates.size:
        pieces.append(np.asarray(covariates, dtype=float))
    design = np.column_stack(pieces)
    beta, *_ = np.linalg.lstsq(design, outcome.astype(float), rcond=None)
    return float(beta[1])


def _ols_treatment_fit(
    outcome: np.ndarray,
    treat: np.ndarray,
    covariates: np.ndarray | None = None,
) -> dict[str, float]:
    """OLS treatment coefficient, standard error, t-stat, and residual df."""
    n = len(outcome)
    pieces = [np.ones(n, dtype=float), treat.astype(float)]
    if covariates is not None and covariates.size:
        pieces.append(np.asarray(covariates, dtype=float))
    design = np.column_stack(pieces)
    y = outcome.astype(float)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    dof = max(n - design.shape[1], 1)
    sigma2 = float(np.dot(resid, resid) / dof)
    try:
        xtx_inv = np.linalg.inv(design.T @ design)
        se = float(np.sqrt(max(sigma2 * xtx_inv[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        se = float("nan")
    coef = float(beta[1])
    t_stat = coef / se if se and np.isfinite(se) and se > 0 else float("nan")
    return {"ate": coef, "se": se, "t_stat": t_stat, "dof": float(dof)}


def _partial_r2(t_stat: float, dof: float) -> float:
    if not np.isfinite(t_stat) or dof <= 0:
        return float("nan")
    return float(t_stat**2 / (t_stat**2 + dof))


def robustness_value(t_stat: float, dof: float, q: float = 1.0) -> float:
    """Cinelli-Hazlett robustness value that would reduce the effect by fraction q.

    Assumes an unobserved confounder equally associated with treatment and
    outcome. ``q=1`` is the strength needed to bring the point estimate to 0.
    """
    if not np.isfinite(t_stat) or dof <= 0:
        return float("nan")
    f_q = abs(q * t_stat) / np.sqrt(dof)
    return float(0.5 * (np.sqrt(f_q**4 + 4.0 * f_q**2) - f_q**2))


def bias_bound(se: float, dof: float, r2_treatment: float, r2_outcome: float) -> float:
    """Omitted-variable bias bound given partial R^2 values (Cinelli-Hazlett)."""
    if not np.isfinite(se) or dof <= 0:
        return float("nan")
    r2_t = min(max(r2_treatment, 0.0), 0.999999)
    r2_y = min(max(r2_outcome, 0.0), 0.999999)
    return float(abs(se) * np.sqrt(dof) * np.sqrt(r2_t * r2_y / (1.0 - r2_t)))


def bootstrap_p_value(null_value: float, simulations: np.ndarray) -> float:
    """Two-sided percentile p-value used by DoWhy when n_simulations >= 100."""
    sims = np.asarray(simulations, dtype=float)
    sims = sims[np.isfinite(sims)]
    if len(sims) == 0:
        return float("nan")
    half = float(np.mean((sims > null_value) + 0.5 * (sims == null_value)))
    return float(2.0 * min(half, 1.0 - half))


def normal_p_value(null_value: float, simulations: np.ndarray) -> float:
    """One-sided normal p-value used by DoWhy when n_simulations < 100."""
    sims = np.asarray(simulations, dtype=float)
    sims = sims[np.isfinite(sims)]
    if len(sims) == 0:
        return float("nan")
    std = float(np.std(sims))
    if std == 0.0:
        return 1.0
    z_score = (null_value - float(np.mean(sims))) / std
    if z_score > 0:
        return float(1.0 - norm.cdf(z_score))
    return float(norm.cdf(z_score))


def significance_p_value(null_value: float, simulations: np.ndarray) -> float:
    """Match DoWhy's auto test: bootstrap at >= 100 draws, otherwise normal."""
    sims = np.asarray(simulations, dtype=float)
    if len(sims) >= 100:
        return bootstrap_p_value(null_value, sims)
    return normal_p_value(null_value, sims)


def _result(
    *,
    arm: str,
    outcome: str,
    refuter: str,
    estimator: str,
    estimated_effect: float,
    new_effect: float,
    p_value: float,
    passed: bool,
    n_simulations: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "arm": arm,
        "outcome": outcome,
        "refuter": refuter,
        "estimator": estimator,
        "estimated_effect": estimated_effect,
        "new_effect": new_effect,
        "p_value": p_value,
        "passed": bool(passed),
        "n_simulations": int(n_simulations),
        "robustness_value": np.nan,
        "bias_bound": np.nan,
    }
    if extra:
        row.update(extra)
    return row


def refute_placebo_treatment(
    frame: pd.DataFrame,
    outcome: str,
    arm: str,
    *,
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> dict[str, Any]:
    """Permute treatment. A valid ATE should collapse toward zero."""
    rng = _as_rng(seed)
    y = frame[outcome].astype(float).to_numpy()
    treat = frame["_treat"].to_numpy(dtype=int)
    estimated = difference_in_means_binary(y, treat)
    sims = np.empty(num_simulations, dtype=float)
    for i in range(num_simulations):
        placebo = rng.permutation(treat)
        sims[i] = difference_in_means_binary(y, placebo)
    new_effect = float(np.mean(sims))
    # DoWhy tests whether 0 is consistent with the placebo distribution.
    p_value = significance_p_value(0.0, sims)
    scale = max(abs(estimated), 1e-12)
    passed = (p_value > significance_level) and (abs(new_effect) < PLACEBO_ABS_TOL * scale)
    return _result(
        arm=arm,
        outcome=outcome,
        refuter="placebo_treatment",
        estimator="difference_in_means",
        estimated_effect=estimated,
        new_effect=new_effect,
        p_value=p_value,
        passed=passed,
        n_simulations=num_simulations,
    )


def refute_random_common_cause(
    frame: pd.DataFrame,
    outcome: str,
    arm: str,
    covariates: list[str],
    *,
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> dict[str, Any]:
    """Add an independent covariate. An adjusted estimate should stay stable.

    Difference-in-means ignores covariates, so this check re-estimates with OLS
    adjustment. That is the DoWhy random-common-cause design: the new variable
    enters the adjustment set and must not move the effect.
    """
    rng = _as_rng(seed)
    y = frame[outcome].astype(float).to_numpy()
    treat = frame["_treat"].to_numpy(dtype=int)
    x = _numeric_matrix(frame, covariates)
    estimated = ols_ate(y, treat, x)
    sims = np.empty(num_simulations, dtype=float)
    for i in range(num_simulations):
        w_random = rng.normal(size=len(frame)).reshape(-1, 1)
        x_new = np.hstack([x, w_random]) if x.size else w_random
        sims[i] = ols_ate(y, treat, x_new)
    new_effect = float(np.mean(sims))
    p_value = significance_p_value(estimated, sims)
    scale = max(abs(estimated), 1e-12)
    passed = (p_value > significance_level) or (
        abs(new_effect - estimated) <= STABILITY_REL_TOL * scale
    )
    # Prefer the DoWhy rule (high p-value) but do not fail a numerically tiny
    # shift that a large sample makes "significant".
    if abs(new_effect - estimated) <= 1e-6 * scale:
        passed = True
    return _result(
        arm=arm,
        outcome=outcome,
        refuter="random_common_cause",
        estimator="ols_adjustment",
        estimated_effect=estimated,
        new_effect=new_effect,
        p_value=p_value,
        passed=passed,
        n_simulations=num_simulations,
    )


def _subset_or_bootstrap(
    frame: pd.DataFrame,
    outcome: str,
    arm: str,
    *,
    refuter: str,
    bootstrap: bool,
    subset_fraction: float,
    num_simulations: int,
    seed: int | np.random.Generator | None,
    significance_level: float,
) -> dict[str, Any]:
    rng = _as_rng(seed)
    y = frame[outcome].astype(float).to_numpy()
    treat = frame["_treat"].to_numpy(dtype=int)
    estimated = difference_in_means_binary(y, treat)
    n = len(frame)
    sims = np.empty(num_simulations, dtype=float)
    for i in range(num_simulations):
        if bootstrap:
            idx = rng.integers(0, n, size=n)
        else:
            size = max(int(round(subset_fraction * n)), 2)
            idx = rng.choice(n, size=size, replace=False)
        sims[i] = difference_in_means_binary(y[idx], treat[idx])
    new_effect = float(np.nanmean(sims))
    p_value = significance_p_value(estimated, sims)
    scale = max(abs(estimated), 1e-12)
    passed = (p_value > significance_level) or (
        abs(new_effect - estimated) <= STABILITY_REL_TOL * scale
    )
    return _result(
        arm=arm,
        outcome=outcome,
        refuter=refuter,
        estimator="difference_in_means",
        estimated_effect=estimated,
        new_effect=new_effect,
        p_value=p_value,
        passed=passed,
        n_simulations=num_simulations,
    )


def refute_data_subset(
    frame: pd.DataFrame,
    outcome: str,
    arm: str,
    *,
    subset_fraction: float = DEFAULT_SUBSET_FRACTION,
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> dict[str, Any]:
    """Re-estimate on random subsets. The ATE should stay stable."""
    return _subset_or_bootstrap(
        frame,
        outcome,
        arm,
        refuter="data_subset",
        bootstrap=False,
        subset_fraction=subset_fraction,
        num_simulations=num_simulations,
        seed=seed,
        significance_level=significance_level,
    )


def refute_bootstrap(
    frame: pd.DataFrame,
    outcome: str,
    arm: str,
    *,
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
    significance_level: float = SIGNIFICANCE_LEVEL,
) -> dict[str, Any]:
    """Re-estimate on bootstrap samples. The ATE should stay stable."""
    return _subset_or_bootstrap(
        frame,
        outcome,
        arm,
        refuter="bootstrap",
        bootstrap=True,
        subset_fraction=1.0,
        num_simulations=num_simulations,
        seed=seed,
        significance_level=significance_level,
    )


def refute_unobserved_confounder(
    frame: pd.DataFrame,
    outcome: str,
    arm: str,
    covariates: list[str],
    *,
    sensitivity_r2: float = SENSITIVITY_R2,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
    n_simulations: int = 1,
) -> dict[str, Any]:
    """Cinelli-Hazlett robustness value and bias-adjusted ATE.

    ``new_effect`` is the original difference-in-means ATE after subtracting
    the omitted-variable bias bound for a confounder with partial R^2
    ``sensitivity_r2`` on both treatment and outcome. The check passes when
    the robustness value is at least ``ROBUSTNESS_VALUE_MIN`` and the
    bias-adjusted effect keeps the original sign.
    """
    _ = (seed, n_simulations)
    y = frame[outcome].astype(float).to_numpy()
    treat = frame["_treat"].to_numpy(dtype=float)
    x = _numeric_matrix(frame, covariates)
    dim = difference_in_means_binary(y, treat.astype(int))
    fit = _ols_treatment_fit(y, treat, x)
    rv = robustness_value(fit["t_stat"], fit["dof"], q=1.0)
    bound = bias_bound(fit["se"], fit["dof"], sensitivity_r2, sensitivity_r2)
    direction = 1.0 if dim >= 0 else -1.0
    new_effect = float(dim - direction * bound) if np.isfinite(bound) else float("nan")
    same_sign = np.sign(new_effect) == np.sign(dim) or abs(dim) < 1e-12
    passed = bool(np.isfinite(rv) and rv >= ROBUSTNESS_VALUE_MIN and same_sign)
    # Sensitivity is not a sampling test. Leave p_value empty and report RV.
    p_value = float("nan")
    return _result(
        arm=arm,
        outcome=outcome,
        refuter="unobserved_confounder",
        estimator="difference_in_means",
        estimated_effect=dim,
        new_effect=new_effect,
        p_value=p_value,
        passed=passed,
        n_simulations=1,
        extra={"robustness_value": rv, "bias_bound": bound, "ols_ate": fit["ate"]},
    )


def refute_contrast(
    df: pd.DataFrame,
    *,
    outcome: str,
    treatment_col: str,
    arm: str,
    control: str,
    covariates: list[str],
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    seed: int = DEFAULT_SEED,
    subset_fraction: float = DEFAULT_SUBSET_FRACTION,
) -> list[dict[str, Any]]:
    """Run every refuter on one arm-versus-control contrast."""
    frame = two_arm_frame(df, treatment_col, arm, control)
    child_seeds = np.random.SeedSequence(seed).spawn(5)
    seeds = [int(s.generate_state(1)[0]) for s in child_seeds]
    return [
        refute_placebo_treatment(
            frame, outcome, arm, num_simulations=num_simulations, seed=seeds[0]
        ),
        refute_random_common_cause(
            frame,
            outcome,
            arm,
            covariates,
            num_simulations=num_simulations,
            seed=seeds[1],
        ),
        refute_data_subset(
            frame,
            outcome,
            arm,
            subset_fraction=subset_fraction,
            num_simulations=num_simulations,
            seed=seeds[2],
        ),
        refute_bootstrap(frame, outcome, arm, num_simulations=num_simulations, seed=seeds[3]),
        refute_unobserved_confounder(frame, outcome, arm, covariates, seed=seeds[4]),
    ]


def _outcome_names(cfg: DictConfig) -> list[str]:
    return [
        cfg.data.outcomes.ranking,
        cfg.data.outcomes.decision,
        cfg.data.outcomes.retention,
    ]


def refute_requested(cfg: DictConfig) -> bool:
    """True when a Hydra override asked ATE to also run refuters."""
    if "refute" not in cfg:
        return False
    value = cfg.get("refute")
    if isinstance(value, DictConfig):
        return bool(value.get("enabled", False))
    return bool(value)


def run_refutation(
    cfg: DictConfig | None = None,
    df: pd.DataFrame | None = None,
    *,
    num_simulations: int = DEFAULT_NUM_SIMULATIONS,
    seed: int | None = None,
    arms: list[str] | None = None,
    outcomes: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Estimate ATE, run refuters, and write artefacts. Does not train models."""
    cfg = cfg or load_config()
    df = load_raw_csv(cfg=cfg) if df is None else df
    seed = int(cfg.seed if seed is None else seed)
    arms = list(cfg.data.treatment_arms if arms is None else arms)
    outcomes = list(_outcome_names(cfg) if outcomes is None else outcomes)
    covariates = [c for c in feature_columns(cfg) if c in df.columns and c in cfg.features.numeric]

    ate_rows = []
    refute_rows: list[dict[str, Any]] = []
    for arm in arms:
        for outcome in outcomes:
            ate_rows.append(
                difference_in_means(
                    df,
                    outcome=outcome,
                    treatment_col=cfg.data.treatment_col,
                    arm=arm,
                    control=cfg.data.control_arm,
                )
            )
            refute_rows.extend(
                refute_contrast(
                    df,
                    outcome=outcome,
                    treatment_col=cfg.data.treatment_col,
                    arm=arm,
                    control=cfg.data.control_arm,
                    covariates=covariates,
                    num_simulations=num_simulations,
                    seed=seed,
                )
            )

    ate = pd.DataFrame(ate_rows)
    refutation = pd.DataFrame(refute_rows)
    artifacts_dir = project_path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ate.to_csv(artifacts_dir / "ate.csv", index=False)
    refutation.to_csv(artifacts_dir / "ate_refutation.csv", index=False)
    return {"ate": ate, "refutation": refutation}


def format_refutation_report(ate: pd.DataFrame, refutation: pd.DataFrame) -> str:
    lines = ["Original difference-in-means ATE", ate.round(4).to_string(index=False), ""]
    lines.append("Refutation checks")
    show = refutation.copy()
    for col in (
        "estimated_effect",
        "new_effect",
        "p_value",
        "robustness_value",
        "bias_bound",
    ):
        if col in show.columns:
            show[col] = show[col].astype(float).round(4)
    lines.append(show.to_string(index=False))
    n_pass = int(refutation["passed"].sum()) if len(refutation) else 0
    lines.append("")
    lines.append(f"passed {n_pass}/{len(refutation)} checks")
    return "\n".join(lines)


def main(overrides: list[str] | None = None) -> None:
    from uplift.log import setup_logging

    setup_logging()
    tables = run_refutation(load_config(overrides))
    print(format_refutation_report(tables["ate"], tables["refutation"]))


if __name__ == "__main__":
    main()
