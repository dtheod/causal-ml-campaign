import pandas as pd

from uplift.config import load_config
from uplift.features import assign_split, leakage_columns


def test_assign_split_by_campaign_month():
    cfg = load_config()
    df = pd.DataFrame({"campaign_month": [1, 7, 8, 9, 6]})
    split = assign_split(df, cfg)
    assert split.tolist() == ["train", "valid", "test", "test", "valid"]


def test_leakage_columns_flags_discount_pct():
    cfg = load_config()
    cfg.features.numeric = list(cfg.features.numeric) + ["discount_pct"]
    cols = list(cfg.features.numeric) + list(cfg.features.categorical)
    df = pd.DataFrame({col: [0] for col in cols})
    df["discount_pct"] = 20
    assert "discount_pct" in leakage_columns(df, cfg)


def test_clean_feature_list_has_no_leakage():
    cfg = load_config()
    cols = list(cfg.features.numeric) + list(cfg.features.categorical) + list(cfg.data.leakage_cols)
    df = pd.DataFrame({col: [1] for col in cols})
    assert leakage_columns(df, cfg) == []
