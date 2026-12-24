"""PSI drift job over serving logs vs training features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for a single numeric feature."""
    quantiles = np.linspace(0, 1, bins + 1)
    cuts = np.unique(np.quantile(expected, quantiles))
    if len(cuts) < 2:
        return 0.0
    expected_counts = np.histogram(expected, bins=cuts)[0].astype(float)
    actual_counts = np.histogram(actual, bins=cuts)[0].astype(float)
    expected_perc = np.clip(expected_counts / expected_counts.sum(), 1e-6, None)
    actual_perc = np.clip(actual_counts / actual_counts.sum(), 1e-6, None)
    return float(np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc)))


def offer_mix(logs: pd.DataFrame, offer_col: str = "chosen_offer") -> pd.Series:
    return logs[offer_col].value_counts(normalize=True)


def main(overrides: list[str] | None = None) -> None:
    from uplift.flows import monitor_flow

    monitor_flow()


if __name__ == "__main__":
    main()
