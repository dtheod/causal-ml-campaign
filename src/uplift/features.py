"""Feature pipeline and campaign-month split."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from omegaconf import DictConfig

from uplift.config import load_config

OUTCOME_PREFIX = "outcome_"


def feature_columns(cfg: DictConfig) -> list[str]:
    return list(cfg.features.numeric) + list(cfg.features.categorical)


def leakage_columns(df: pd.DataFrame, cfg: DictConfig) -> list[str]:
    """Return model inputs that are treatments, outcomes, IDs, or dates."""
    forbidden = set(cfg.data.leakage_cols)
    forbidden.update(cfg.data.id_cols)
    forbidden.update(cfg.data.date_cols)
    forbidden.update(col for col in df.columns if str(col).startswith(OUTCOME_PREFIX))
    return sorted(col for col in feature_columns(cfg) if col in forbidden)


def assert_feature_list_is_clean(df: pd.DataFrame, cfg: DictConfig) -> None:
    leaks = leakage_columns(df, cfg)
    if leaks:
        raise ValueError(f"Feature list contains leakage columns: {leaks}")
    missing = [col for col in feature_columns(cfg) if col not in df.columns]
    if missing:
        raise ValueError(f"Feature list columns missing from frame: {missing}")


def assign_split(df: pd.DataFrame, cfg: DictConfig) -> pd.Series:
    month = df["campaign_month"].astype(int)
    split = pd.Series(index=df.index, dtype="object")
    split = split.mask(month.isin(list(cfg.data.split.train_months)), "train")
    split = split.mask(month.isin(list(cfg.data.split.valid_months)), "valid")
    split = split.mask(month.isin(list(cfg.data.split.test_months)), "test")
    if split.isna().any():
        missing = sorted(month[split.isna()].unique().tolist())
        raise ValueError(f"campaign_month values not covered by split config: {missing}")
    return split


def _default_list(group: str) -> list[str]:
    return list(getattr(load_config().features, group))


@dataclass
class FeaturePipeline:
    """Train-fitted imputation, missing flags, and one-hot encoding."""

    numeric_features: list[str] = field(default_factory=lambda: _default_list("numeric"))
    categorical_features: list[str] = field(default_factory=lambda: _default_list("categorical"))
    missing_flag_features: list[str] = field(default_factory=lambda: _default_list("missing_flags"))
    medians_: dict[str, float] = field(default_factory=dict)
    dummy_columns_: list[str] = field(default_factory=list)
    feature_names_: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: DictConfig) -> FeaturePipeline:
        return cls(
            numeric_features=list(cfg.features.numeric),
            categorical_features=list(cfg.features.categorical),
            missing_flag_features=list(cfg.features.missing_flags),
        )

    def fit(self, df: pd.DataFrame) -> FeaturePipeline:
        self.medians_ = {
            col: float(df[col].median()) if df[col].notna().any() else 0.0
            for col in self.numeric_features
        }
        encoded = self._encode(df, fit=True)
        self.feature_names_ = list(encoded.columns)
        leaked = [
            name
            for name in self.feature_names_
            if name.startswith(OUTCOME_PREFIX)
            or name in {"offer_arm", "discount_pct", "delivery_channel"}
        ]
        if leaked:
            raise ValueError(f"Encoded matrix contains leakage columns: {leaked}")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_names_:
            raise RuntimeError("FeaturePipeline must be fit before transform.")
        encoded = self._encode(df, fit=False)
        return encoded.reindex(columns=self.feature_names_, fill_value=0.0)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def _encode(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        numeric = df[self.numeric_features].copy()
        for col in self.missing_flag_features:
            numeric[f"{col}_missing"] = df[col].isna().astype(float)
        for col, median in self.medians_.items():
            numeric[col] = numeric[col].fillna(median)

        categoricals = df[self.categorical_features].astype("string").fillna("missing")
        dummies = pd.get_dummies(categoricals, prefix=self.categorical_features, dtype=float)
        if fit:
            self.dummy_columns_ = list(dummies.columns)
        else:
            dummies = dummies.reindex(columns=self.dummy_columns_, fill_value=0.0)

        return pd.concat([numeric, dummies], axis=1)


def build_feature_matrix(df: pd.DataFrame, cfg: DictConfig | None = None) -> pd.DataFrame:
    """Fit a pipeline on the provided frame and return the encoded matrix."""
    cfg = cfg or load_config()
    assert_feature_list_is_clean(df, cfg)
    return FeaturePipeline.from_config(cfg).fit_transform(df)


def prepare_model_frame(df: pd.DataFrame, cfg: DictConfig) -> pd.DataFrame:
    """Attach the campaign-month split and keep the rows of the configured arms.

    Leaving an arm out of `data.treatment_arms` drops its rows. Arms were assigned at
    random with fixed shares, so the remaining rows are still a randomised experiment;
    their propensities are rescaled to sum to one over the arms that remain.
    """
    assert_feature_list_is_clean(df, cfg)
    arms = [cfg.data.control_arm, *list(cfg.data.treatment_arms)]
    out = df.loc[df[cfg.data.treatment_col].isin(arms)].copy()
    if len(out) < len(df):
        shares = cfg.data.expected_arm_shares
        kept_share = float(sum(shares[arm] for arm in arms))
        out[cfg.data.propensity_col] = out[cfg.data.propensity_col].astype(float) / kept_share
    out["split"] = assign_split(out, cfg)
    return out


def main(overrides: list[str] | None = None) -> None:
    from uplift.data import load_raw_csv
    from uplift.log import setup_logging
    from uplift.train import modelling_splits

    setup_logging()
    cfg = load_config(overrides)
    splits = modelling_splits(load_raw_csv(cfg=cfg), cfg)
    pipeline = FeaturePipeline.from_config(cfg).fit(splits["train"])
    print(
        {
            "n_features": len(pipeline.feature_names_),
            "split_counts": {name: len(frame) for name, frame in splits.items()},
        }
    )


if __name__ == "__main__":
    main()
