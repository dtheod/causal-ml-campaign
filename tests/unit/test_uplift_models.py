import numpy as np
import pandas as pd

from uplift.config import load_config
from uplift.evaluate import arm_vs_control_frame, score_arm
from uplift.features import FeaturePipeline
from uplift.train import fit_learner, predict_uplift


def _toy_frame(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    arms = rng.choice(
        ["no_offer", "reminder_only", "discount_20", "discount_40", "free_bucket", "bundle_3"],
        size=n,
    )
    return pd.DataFrame(
        {
            "country": rng.choice(["GR", "GB"], size=n),
            "app_language": rng.choice(["el", "en"], size=n),
            "platform": rng.choice(["ios", "android"], size=n),
            "gender": rng.choice(["female", "male"], size=n),
            "acquisition_channel": rng.choice(["tiktok", "friend_invite"], size=n),
            "last_bucket": rng.choice(["icebreaker", "trivia"], size=n),
            "lapse_type": rng.choice(["voluntary", "involuntary"], size=n),
            "lapse_reason": rng.choice(["too_expensive", "payment_failed"], size=n),
            "campaign_month": rng.integers(1, 7, size=n),
            "is_holiday_period": 0,
            "local_price_index": 1.0,
            "age": rng.integers(18, 40, size=n),
            "typical_group_size": rng.integers(3, 10, size=n),
            "budget_preference": rng.integers(1, 4, size=n),
            "n_past_purchases": 2,
            "ever_used_discount": 0,
            "last_discount_pct": 0,
            "last_price_paid_eur": 4.99,
            "lifetime_revenue_eur": 9.98,
            "days_since_lapse": rng.integers(10, 120, size=n),
            "tenure_days": 80,
            "games_hosted_total": 4,
            "games_hosted_last_90d": 2,
            "avg_game_rating": 4.1,
            "last_game_rating": 4.0,
            "days_since_last_game": 40.0,
            "last_nps_score": 7.0,
            "app_opens_30d": rng.integers(0, 6, size=n),
            "packs_browsed_30d": 1,
            "paywall_views_30d": 0,
            "push_opt_in": 1,
            "email_opt_in": 1,
            "email_open_rate_90d": 0.3,
            "offer_arm": arms,
            "outcome_returned_30d": (rng.random(n) < 0.15).astype(int),
        }
    )


def test_feature_pipeline_is_numeric_and_aligned():
    df = _toy_frame()
    pipeline = FeaturePipeline().fit(df.iloc[:300])
    transformed = pipeline.transform(df.iloc[300:])
    assert transformed.shape[0] == 100
    assert list(transformed.columns) == pipeline.feature_names_
    assert transformed.isna().sum().sum() == 0
    assert "offer_arm" not in transformed.columns
    assert "outcome_returned_30d" not in transformed.columns


def test_t_learner_predicts_one_column_per_arm():
    cfg = load_config()
    cfg.models.lightgbm.n_estimators = 10
    df = _toy_frame()
    pipeline = FeaturePipeline().fit(df)
    X = pipeline.transform(df)
    model = fit_learner(
        "t_learner",
        X,
        df["offer_arm"],
        df["outcome_returned_30d"],
        cfg,
    )
    uplift = predict_uplift(model, X, list(cfg.data.treatment_arms), cfg.data.control_arm)
    assert list(uplift.columns) == list(cfg.data.treatment_arms)
    assert uplift.shape == (len(df), 5)

    eval_df = arm_vs_control_frame(
        df.assign(uplift_discount_20=uplift["discount_20"]),
        uplift,
        "discount_20",
        cfg,
    )
    assert set(eval_df["w"].unique()) <= {0, 1}
    scored = score_arm(df, uplift, "discount_20", cfg)
    assert np.isfinite(scored["auuc"])


def test_revenue_t_learner_predicts_one_column_per_arm():
    cfg = load_config()
    cfg.models.lightgbm.n_estimators = 10
    df = _toy_frame()
    df["outcome_revenue_90d_eur"] = df["outcome_returned_30d"] * 4.99
    pipeline = FeaturePipeline().fit(df)
    X = pipeline.transform(df)
    model = fit_learner(
        "t_learner",
        X,
        df["offer_arm"],
        df["outcome_revenue_90d_eur"],
        cfg,
        task="regression",
    )
    uplift = predict_uplift(model, X, list(cfg.data.treatment_arms), cfg.data.control_arm)
    assert list(uplift.columns) == list(cfg.data.treatment_arms)
    assert uplift.shape == (len(df), 5)
