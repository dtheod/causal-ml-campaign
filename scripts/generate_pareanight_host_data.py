"""Synthetic lapsed-host winback data for Pareanight.

One row = one host who stopped buying or hosting, then entered a weekly
winback campaign. Offers are randomly assigned, so the data supports uplift
modelling. Every feature is known on the campaign date. Every column that
starts with `outcome_` happens after it.

Assumptions (not live Pareanight facts):
- A bucket is a purchasable game or question pack. The assumed pack price is 4.99 EUR.
- A 3-pack bundle costs 11.99 EUR.
- Arms: no_offer, reminder_only, discount_20, discount_40, free_bucket, bundle_3.
- Treatment effects are heterogeneous by design. Each lapse reason has its own best
  offer on 90-day revenue: payment_failed -> reminder_only, too_expensive ->
  discount_40, not_enough_packs -> bundle_3, friends_lost_interest -> free_bucket.
- A host who returns under the bundle offer buys the bundle only if they want more
  packs; otherwise they buy one pack at full price.

Usage: python generate_pareanight_host_data.py [--n 60000] [--seed 42] [--out file.csv]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

PACK_PRICE = 4.99
BUNDLE_PRICE = 11.99
PACKS = ["icebreaker", "trivia", "impostor", "spicy_night"]
ARMS = [
    "no_offer",
    "reminder_only",
    "discount_20",
    "discount_40",
    "free_bucket",
    "bundle_3",
]
ARM_PROBS = np.array([0.25, 0.15, 0.15, 0.15, 0.15, 0.15])
ARM_DISCOUNT = {
    "no_offer": 0.0,
    "reminder_only": 0.0,
    "discount_20": 0.2,
    "discount_40": 0.4,
    "free_bucket": 1.0,
    "bundle_3": 1.0 - (BUNDLE_PRICE / (3 * PACK_PRICE)),
}

COUNTRIES = {
    "GR": ("el", 1.00, 0.42),
    "GB": ("en", 1.08, 0.62),
    "DE": ("de", 1.00, 0.45),
    "FR": ("fr", 1.00, 0.55),
    "US": ("en", 1.18, 0.70),
    "NL": ("en", 1.05, 0.55),
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def pick(rng, options, probs, n):
    return rng.choice(np.array(options, dtype=object), size=n, p=np.asarray(probs) / np.sum(probs))


def generate(n: int = 60_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"host_id": [f"H{100000 + i}" for i in range(n)]})

    mondays = pd.date_range("2026-01-05", "2026-09-28", freq="W-MON")
    df["campaign_date"] = rng.choice(mondays, size=n)
    iso = df["campaign_date"].dt.isocalendar()
    df["campaign_id"] = "PN-2026-W" + iso["week"].astype(str).str.zfill(2)
    df["campaign_month"] = df["campaign_date"].dt.month
    df["is_holiday_period"] = df["campaign_month"].isin([7, 8]).astype(int)

    countries = list(COUNTRIES)
    df["country"] = pick(rng, countries, [0.34, 0.16, 0.14, 0.12, 0.14, 0.10], n)
    df["app_language"] = df["country"].map(lambda c: COUNTRIES[c][0])
    df["local_price_index"] = df["country"].map(lambda c: COUNTRIES[c][1])
    ios_share = df["country"].map(lambda c: COUNTRIES[c][2]).to_numpy()
    df["platform"] = np.where(rng.random(n) < ios_share, "ios", "android")

    df["age"] = np.clip(rng.normal(27, 6, n), 18, 55).round().astype(int)
    df["gender"] = pick(rng, ["female", "male", "non_binary"], [0.48, 0.48, 0.04], n)
    df["acquisition_channel"] = pick(
        rng,
        ["tiktok", "instagram", "friend_invite", "app_store", "campus"],
        [0.28, 0.24, 0.26, 0.12, 0.10],
        n,
    )
    df["typical_group_size"] = np.clip(rng.normal(6.2, 1.8, n), 3, 14).round().astype(int)
    df["budget_preference"] = pick(rng, [1, 2, 3], [0.38, 0.44, 0.18], n).astype(int)

    z = rng.normal(0, 1, n) + 0.30 * (df["acquisition_channel"] == "friend_invite").to_numpy()

    df["n_past_purchases"] = pick(rng, [1, 2, 3, 4, 5], [0.46, 0.27, 0.15, 0.08, 0.04], n).astype(
        int
    )
    df["last_bucket"] = pick(rng, PACKS, [0.30, 0.28, 0.24, 0.18], n)
    df["ever_used_discount"] = (
        rng.random(n) < sigmoid(-0.8 + 0.35 * (df["n_past_purchases"] - 1))
    ).astype(int)
    last_disc = np.where(
        (df["ever_used_discount"] == 1) & (rng.random(n) < 0.55),
        rng.choice([0.2, 0.4], size=n),
        0.0,
    )
    df["last_discount_pct"] = (last_disc * 100).astype(int)
    df["last_price_paid_eur"] = (PACK_PRICE * (1 - last_disc)).round(2)
    df["lifetime_revenue_eur"] = (
        df["last_price_paid_eur"] + (df["n_past_purchases"] - 1) * rng.uniform(3.5, PACK_PRICE, n)
    ).round(2)

    df["lapse_type"] = np.where(rng.random(n) < 0.11, "involuntary", "voluntary")
    reasons = pick(
        rng,
        [
            "too_expensive",
            "friends_lost_interest",
            "not_enough_packs",
            "busy_schedule",
            "switched_game",
            "other",
        ],
        [0.27, 0.22, 0.16, 0.18, 0.09, 0.08],
        n,
    )
    df["lapse_reason"] = np.where(df["lapse_type"] == "involuntary", "payment_failed", reasons)
    days_since_lapse = np.clip(rng.lognormal(np.log(55), 0.7, n), 7, 300).round().astype(int)
    df["days_since_lapse"] = days_since_lapse
    lapse_date = df["campaign_date"] - pd.to_timedelta(days_since_lapse, unit="D")
    df["lapse_date"] = lapse_date
    df["signup_date"] = lapse_date - pd.to_timedelta(
        20 * df["n_past_purchases"] + rng.integers(5, 40, n), unit="D"
    )
    df["tenure_days"] = (df["campaign_date"] - df["signup_date"]).dt.days

    lost_interest = (df["lapse_reason"] == "friends_lost_interest").to_numpy()
    host_rate = np.exp(0.55 + 0.30 * z) * np.where(lost_interest, 0.6, 1.0)
    df["games_hosted_total"] = rng.poisson(host_rate * df["n_past_purchases"] * 1.8)
    df["games_hosted_last_90d"] = np.minimum(
        df["games_hosted_total"],
        rng.poisson(host_rate * 1.4),
    )
    has_games = df["games_hosted_total"].to_numpy() > 0
    rating = np.clip(4.05 + 0.30 * z - 0.55 * lost_interest + rng.normal(0, 0.3, n), 1, 5).round(2)
    df["avg_game_rating"] = np.where(has_games, rating, np.nan)
    df["last_game_rating"] = np.where(
        has_games, np.clip(np.round(rating + rng.normal(0, 0.6, n)), 1, 5), np.nan
    )
    df["days_since_last_game"] = np.where(
        has_games, days_since_lapse + rng.integers(0, 21, n), np.nan
    )
    nps = np.clip(np.round(7.4 + 1.2 * z - 1.6 * lost_interest + rng.normal(0, 1.4, n)), 0, 10)
    df["last_nps_score"] = np.where(rng.random(n) < 0.5, nps, np.nan)

    decay = np.exp(-days_since_lapse / 90)
    df["app_opens_30d"] = rng.poisson(np.exp(0.5 + 0.5 * z) * (0.35 + 1.4 * decay))
    df["packs_browsed_30d"] = rng.binomial(np.maximum(df["app_opens_30d"], 0), 0.5)
    df["paywall_views_30d"] = rng.binomial(df["packs_browsed_30d"], 0.4)
    df["push_opt_in"] = (rng.random(n) < sigmoid(0.15 + 0.35 * z)).astype(int)
    df["email_opt_in"] = (rng.random(n) < 0.78).astype(int)
    df["email_open_rate_90d"] = np.where(
        df["email_opt_in"] == 1,
        np.clip(rng.beta(2, 5, n) + 0.05 * z, 0, 1).round(3),
        np.nan,
    )

    df["offer_arm"] = rng.choice(ARMS, size=n, p=ARM_PROBS)
    df["assignment_propensity"] = df["offer_arm"].map(dict(zip(ARMS, ARM_PROBS, strict=True)))
    df["discount_pct"] = (df["offer_arm"].map(ARM_DISCOUNT) * 100).round().astype(int)
    channel = np.where(
        df["push_opt_in"] == 1, "push", np.where(df["email_opt_in"] == 1, "email", "in_app")
    )
    df["delivery_channel"] = np.where(df["offer_arm"] == "no_offer", "none", channel)

    involuntary = (df["lapse_type"] == "involuntary").to_numpy()
    reason = df["lapse_reason"].to_numpy()
    rating_c = np.nan_to_num(df["avg_game_rating"].to_numpy() - 4.05)
    group = df["typical_group_size"].to_numpy()
    base = (
        -2.7
        + 1.15 * involuntary
        - 0.70 * np.log(days_since_lapse / 30)
        + 0.32 * z
        + 0.18 * (df["n_past_purchases"].to_numpy() - 1)
        + 0.22 * rating_c
        + 0.08 * (group - 6)
        + 0.20 * np.log1p(df["app_opens_30d"].to_numpy())
        + 0.16 * np.log1p(df["paywall_views_30d"].to_numpy())
        + 0.18 * df["is_holiday_period"].to_numpy()
        - 0.35 * lost_interest
        - 0.22 * (reason == "busy_schedule")
        - 0.28 * (reason == "switched_game")
    )

    reach = np.where(channel == "in_app", np.clip(df["app_opens_30d"].to_numpy() / 3, 0, 1), 1.0)
    open_rate = np.nan_to_num(df["email_open_rate_90d"].to_numpy(), nan=0.3)
    annoyed = (channel == "email") & (open_rate < 0.10)
    tau_reminder = reach * (
        0.10
        + 0.85 * involuntary
        + 0.22 * (days_since_lapse < 40)
        + 0.08 * np.clip(z, 0, None)
        - 0.40 * annoyed
    )
    price_sens = np.clip(
        0.95 * (reason == "too_expensive")
        + 0.45 * (df["budget_preference"].to_numpy() == 1)
        + 0.25 * (df["platform"].to_numpy() == "android")
        + 1.3 * (1 - df["local_price_index"].to_numpy())
        + 0.25 * df["ever_used_discount"].to_numpy()
        - 0.15 * (df["age"].to_numpy() > 34),
        -0.2,
        None,
    )
    pack_need = 0.25 + 0.95 * (reason == "not_enough_packs") + 0.08 * (group >= 8)
    sure_thing = np.where(involuntary, 0.22, 1.0)
    tau_disc = {
        20: 0.55 * tau_reminder + reach * sure_thing * (0.12 + 0.80 * price_sens),
        40: 0.55 * tau_reminder + reach * sure_thing * (0.18 + 1.15 * price_sens),
    }
    # A free pack is new content: it brings back groups whose friends lost interest.
    tau_free = 0.35 * tau_reminder + reach * sure_thing * (
        0.35 + 1.35 * price_sens + 1.10 * lost_interest
    )
    # The bundle appeals to hosts who run out of packs, not to everyone.
    tau_bundle = 0.35 * tau_reminder + reach * sure_thing * (0.05 + 1.05 * pack_need)
    true_logit = {
        "no_offer": 0.0,
        "reminder_only": tau_reminder,
        "discount_20": tau_disc[20],
        "discount_40": tau_disc[40],
        "free_bucket": tau_free,
        "bundle_3": tau_bundle,
    }
    arm = df["offer_arm"].to_numpy()
    tau = np.select([arm == a for a in ARMS], [np.broadcast_to(true_logit[a], n) for a in ARMS])
    returned = rng.random(n) < sigmoid(base + tau)

    opened = np.where(
        channel == "push",
        rng.random(n) < 0.20 + 0.05 * np.clip(z, -2, 2),
        np.where(
            channel == "email",
            rng.random(n) < open_rate,
            rng.random(n) < np.clip(df["app_opens_30d"].to_numpy() / 4, 0, 0.9),
        ),
    )
    df["outcome_message_opened"] = np.where(
        df["offer_arm"] == "no_offer", np.nan, opened.astype(float)
    )
    df["outcome_returned_30d"] = returned.astype(int)
    df["outcome_days_to_return"] = np.where(
        returned,
        np.clip(rng.exponential(5, n).round() + (arm == "no_offer") * rng.integers(0, 7, n), 0, 30),
        np.nan,
    )

    # Under the bundle offer, a returning host buys the bundle only if they want
    # more packs; otherwise they buy one pack at full price.
    wants_bundle = rng.random(n) < sigmoid(
        -1.8 + 3.4 * (reason == "not_enough_packs") + 0.6 * (group >= 8) - 0.8 * price_sens
    )
    bought_bundle = returned & (arm == "bundle_3") & wants_bundle
    first_price = np.select(
        [
            arm == "discount_20",
            arm == "discount_40",
            arm == "free_bucket",
            bought_bundle,
        ],
        [
            round(PACK_PRICE * 0.8, 2),
            round(PACK_PRICE * 0.6, 2),
            0.0,
            BUNDLE_PRICE,
        ],
        default=PACK_PRICE,
    )
    list_price = np.where(bought_bundle, 3 * PACK_PRICE, PACK_PRICE)
    df["outcome_bucket_purchased"] = np.where(returned, df["last_bucket"], None)
    df["outcome_list_price_eur"] = np.where(returned, list_price, np.nan)
    df["outcome_first_payment_eur"] = np.where(returned, first_price, 0.0)
    df["outcome_discount_cost_eur"] = np.where(returned, np.round(list_price - first_price, 2), 0.0)

    hosted = returned & (rng.random(n) < sigmoid(1.0 + 0.45 * z - 0.35 * lost_interest))
    df["outcome_games_hosted_30d"] = np.where(
        returned, hosted + rng.poisson(0.6 + 0.3 * np.clip(z, 0, None)), 0
    )

    extra_buy_p = sigmoid(
        -0.4
        + 0.40 * z
        + 0.35 * hosted
        + 0.25 * (arm == "free_bucket")
        + 0.90 * ((arm == "free_bucket") & lost_interest)
        + 0.15 * (group >= 7)
    )
    extra_packs = returned * rng.binomial(2, np.clip(extra_buy_p, 0.05, 0.85))
    extra_packs = np.where(bought_bundle, np.maximum(extra_packs - 1, 0), extra_packs)
    df["outcome_buckets_purchased_90d"] = (
        returned.astype(int) * np.where(bought_bundle, 3, 1) + extra_packs
    )

    refunded = returned & (rng.random(n) < 0.015 + 0.02 * lost_interest)
    revenue = first_price * returned + PACK_PRICE * extra_packs
    revenue = np.where(refunded, 0.0, revenue)
    df["outcome_refunded"] = refunded.astype(int)
    df["outcome_active_day_90"] = (returned & ~refunded & (extra_packs + hosted > 0)).astype(int)
    df["outcome_revenue_90d_eur"] = np.round(revenue, 2)

    for col in ["campaign_date", "lapse_date", "signup_date"]:
        df[col] = df[col].dt.strftime("%Y-%m-%d")
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/raw/pareanight_lapsed_host_winback.csv")
    args = parser.parse_args()
    df = generate(args.n, args.seed)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df):,} rows x {df.shape[1]} columns to {args.out}")


if __name__ == "__main__":
    main()
