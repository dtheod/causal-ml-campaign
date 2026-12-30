"""Build Plotly figures for the blog from the raw CSV and saved artefacts."""

from __future__ import annotations

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from uplift.config import load_config, project_path
from uplift.data import load_raw_csv
from uplift.policy import recommend_arms
from uplift.train import modelling_splits, predict_uplift

ARM_ORDER = [
    "no_offer",
    "reminder_only",
    "discount_20",
    "discount_40",
    "free_bucket",
    "bundle_3",
]
ARM_LABELS = {
    "no_offer": "No offer",
    "reminder_only": "Reminder",
    "discount_20": "20% discount",
    "discount_40": "40% discount",
    "free_bucket": "Free bucket",
    "bundle_3": "3-pack bundle",
}
ARM_COLORS = {
    "no_offer": "#6b7280",
    "reminder_only": "#2563eb",
    "discount_20": "#059669",
    "discount_40": "#d97706",
    "free_bucket": "#7c3aed",
    "bundle_3": "#db2777",
}
MODEL_ORDER = ["s_learner", "x_learner", "t_learner", "r_learner"]
OUT_DIR = project_path("docs", "figures")
TREATMENT_ARMS = [arm for arm in ARM_ORDER if arm != "no_offer"]


def _label_arms(series: pd.Series) -> pd.Series:
    return series.map(ARM_LABELS).fillna(series)


def _save(fig: go.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.update_layout(
        template="plotly_white",
        font=dict(family="IBM Plex Sans, Segoe UI, sans-serif", size=13),
        margin=dict(l=60, r=30, t=70, b=60),
        legend_title_text="",
    )
    html_path = OUT_DIR / f"{name}.html"
    fig.write_html(html_path, include_plotlyjs=True, full_html=True)
    png_path = OUT_DIR / f"{name}.png"
    try:
        fig.write_image(png_path, scale=2, width=980, height=520)
    except Exception as exc:  # kaleido is optional
        print(f"png skipped for {name}: {exc}")
    print(f"wrote {html_path}")


def plot_arm_shares(df: pd.DataFrame, cfg) -> None:
    observed = (
        df[cfg.data.treatment_col]
        .value_counts(normalize=True)
        .reindex(ARM_ORDER)
        .rename("observed")
        .reset_index()
        .rename(columns={"index": "arm", cfg.data.treatment_col: "arm"})
    )
    if "arm" not in observed.columns:
        observed = observed.rename(columns={observed.columns[0]: "arm"})
    design = pd.Series(cfg.data.expected_arm_shares).rename("design")
    table = observed.merge(design, left_on="arm", right_index=True)
    table["arm_label"] = _label_arms(table["arm"])
    long = table.melt(
        id_vars=["arm_label"],
        value_vars=["design", "observed"],
        var_name="share_type",
        value_name="share",
    )
    fig = px.bar(
        long,
        x="arm_label",
        y="share",
        color="share_type",
        barmode="group",
        title="Design share and observed share of each arm",
        labels={"arm_label": "Arm", "share": "Share of lapsed hosts", "share_type": "Share"},
        category_orders={"arm_label": [ARM_LABELS[a] for a in ARM_ORDER]},
    )
    fig.update_yaxes(tickformat=".0%")
    _save(fig, "arm_shares")


def plot_outcomes_by_arm(df: pd.DataFrame, cfg) -> None:
    summary = (
        df.groupby(cfg.data.treatment_col, as_index=False)
        .agg(
            returned=(cfg.data.outcomes.ranking, "mean"),
            revenue=(cfg.data.outcomes.decision, "mean"),
            n=(cfg.data.treatment_col, "size"),
        )
        .assign(arm_label=lambda d: _label_arms(d[cfg.data.treatment_col]))
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("30-day return rate", "Mean 90-day revenue (EUR)"),
    )
    colors = [ARM_COLORS[a] for a in ARM_ORDER]
    ordered = summary.set_index(cfg.data.treatment_col).loc[ARM_ORDER].reset_index()
    fig.add_bar(
        x=ordered["arm_label"],
        y=ordered["returned"],
        marker_color=colors,
        showlegend=False,
        row=1,
        col=1,
    )
    fig.add_bar(
        x=ordered["arm_label"],
        y=ordered["revenue"],
        marker_color=colors,
        showlegend=False,
        row=1,
        col=2,
    )
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_layout(title="Observed outcomes by assigned arm")
    _save(fig, "outcomes_by_arm")


def plot_outcomes_by_month(df: pd.DataFrame, cfg) -> None:
    monthly = (
        df.groupby(["campaign_month", "is_holiday_period"], as_index=False)
        .agg(
            returned=(cfg.data.outcomes.ranking, "mean"),
            revenue=(cfg.data.outcomes.decision, "mean"),
        )
        .sort_values("campaign_month")
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("30-day return rate", "Mean 90-day revenue (EUR)"),
    )
    fig.add_scatter(
        x=monthly["campaign_month"],
        y=monthly["returned"],
        mode="lines+markers",
        name="Return",
        line=dict(color="#2563eb"),
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=monthly["campaign_month"],
        y=monthly["revenue"],
        mode="lines+markers",
        name="Revenue",
        line=dict(color="#059669"),
        row=1,
        col=2,
    )
    for month in monthly.loc[monthly["is_holiday_period"] == 1, "campaign_month"]:
        fig.add_vrect(
            x0=month - 0.4,
            x1=month + 0.4,
            fillcolor="#f59e0b",
            opacity=0.15,
            line_width=0,
            row=1,
            col=1,
        )
        fig.add_vrect(
            x0=month - 0.4,
            x1=month + 0.4,
            fillcolor="#f59e0b",
            opacity=0.15,
            line_width=0,
            row=1,
            col=2,
        )
    fig.update_xaxes(title_text="Campaign month", dtick=1)
    fig.update_yaxes(tickformat=".1%", row=1, col=1)
    fig.update_layout(title="Outcomes by campaign month. Shaded months are holiday months.")
    _save(fig, "outcomes_by_month")


def plot_balance_smd() -> None:
    smd = pd.read_csv(project_path("artifacts", "balance_smd.csv"))
    top = (
        smd.assign(abs_smd=lambda d: d["smd"].abs())
        .groupby("feature", as_index=False)["abs_smd"]
        .max()
        .sort_values("abs_smd", ascending=True)
        .tail(15)
    )
    fig = px.bar(
        top,
        x="abs_smd",
        y="feature",
        orientation="h",
        title="Largest absolute standardised mean difference by feature",
        labels={"abs_smd": "Maximum absolute SMD versus no offer", "feature": "Feature"},
    )
    fig.add_vline(x=0.1, line_dash="dash", line_color="#b91c1c")
    _save(fig, "balance_smd")


def plot_ate() -> None:
    ate = pd.read_csv(project_path("artifacts", "ate.csv"))
    ate = ate.loc[ate["outcome"].isin(["outcome_returned_30d", "outcome_revenue_90d_eur"])].copy()
    ate["arm_label"] = _label_arms(ate["arm"])
    ate["outcome_label"] = ate["outcome"].map(
        {
            "outcome_returned_30d": "30-day return",
            "outcome_revenue_90d_eur": "90-day revenue (EUR)",
        }
    )
    fig = px.scatter(
        ate,
        x="ate",
        y="arm_label",
        color="arm_label",
        error_x=ate["ci_high"] - ate["ate"],
        error_x_minus=ate["ate"] - ate["ci_low"],
        facet_col="outcome_label",
        title="Average treatment effect versus no offer, with 95% intervals",
        labels={"ate": "Average treatment effect", "arm_label": "Arm"},
        color_discrete_map={ARM_LABELS[a]: ARM_COLORS[a] for a in TREATMENT_ARMS},
        category_orders={"arm_label": [ARM_LABELS[a] for a in TREATMENT_ARMS]},
    )
    fig.update_xaxes(matches=None)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(showlegend=False)
    _save(fig, "ate_forest")


def plot_segment_ate() -> None:
    ate = pd.read_csv(project_path("artifacts", "ate_by_segment.csv"))
    segments = {
        "payment_failed": "Payment failed",
        "too_expensive": "Too expensive",
        "not_enough_packs": "Not enough packs",
        "friends_lost_interest": "Friends lost interest",
    }
    subset = ate.loc[
        (ate["segment_col"] == "lapse_reason")
        & (ate["segment_value"].isin(list(segments)))
        & (ate["outcome"] == "outcome_revenue_90d_eur")
    ].copy()
    subset["arm_label"] = _label_arms(subset["arm"])
    subset["segment_label"] = subset["segment_value"].map(segments)
    fig = px.bar(
        subset,
        x="arm_label",
        y="ate",
        color="arm_label",
        facet_col="segment_label",
        error_y=subset["ci_high"] - subset["ate"],
        title="Revenue lift versus no offer in the planted segments",
        labels={"arm_label": "Arm", "ate": "Average revenue lift (EUR)"},
        color_discrete_map={ARM_LABELS[a]: ARM_COLORS[a] for a in TREATMENT_ARMS},
        category_orders={
            "arm_label": [ARM_LABELS[a] for a in TREATMENT_ARMS],
            "segment_label": list(segments.values()),
        },
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    # Four panels: the legend names the arms, so the x-axis labels are dropped.
    fig.update_xaxes(showticklabels=False, title_text="")
    fig.update_layout(showlegend=True, height=520)
    _save(fig, "segment_revenue_ate")


def plot_validation_auuc() -> None:
    metrics = pd.read_csv(project_path("artifacts", "validation_metrics.csv"))
    metrics["arm_label"] = _label_arms(metrics["arm"])
    for family, title, name in (
        ("ranking", "Validation AUUC for ranking models", "validation_auuc_ranking"),
        ("decision", "Validation AUUC for decision models", "validation_auuc_decision"),
    ):
        subset = metrics.loc[metrics["family"] == family]
        fig = px.bar(
            subset,
            x="model",
            y="auuc",
            color="arm_label",
            barmode="group",
            title=title,
            labels={"model": "Model", "auuc": "AUUC", "arm_label": "Arm"},
            color_discrete_map={ARM_LABELS[a]: ARM_COLORS[a] for a in TREATMENT_ARMS},
        )
        fig.update_xaxes(tickangle=-20)
        _save(fig, name)


def plot_validation_policy() -> None:
    table = pd.read_csv(project_path("artifacts", "validation_policy_value.csv"))
    table = table.sort_values("revenue_90d_per_customer", ascending=False)
    fig = go.Figure(
        go.Bar(
            x=table["model"],
            y=table["revenue_90d_per_customer"],
            error_y=dict(
                type="data",
                symmetric=False,
                array=table["revenue_ci_high"] - table["revenue_90d_per_customer"],
                arrayminus=table["revenue_90d_per_customer"] - table["revenue_ci_low"],
            ),
            marker_color=[
                "#2563eb" if kind == "model" else "#9ca3af"
                for kind in table.get("kind", pd.Series("model", index=table.index))
            ],
        )
    )
    fig.update_layout(
        title="Validation policy value of 90-day revenue",
        xaxis_title="Model policy (blue) or blanket offer (grey)",
        yaxis_title="EUR per lapsed host",
    )
    _save(fig, "validation_policy_value")


def _champion_name() -> str:
    path = project_path("models") / "champion.joblib"
    if path.exists():
        return str(joblib.load(path)["name"])
    table = pd.read_csv(project_path("artifacts", "validation_policy_value.csv"))
    return str(table.sort_values("revenue_90d_per_customer", ascending=False).iloc[0]["model"])


def plot_gain_curves() -> None:
    curves = pd.read_csv(project_path("artifacts", "validation_gain_curves.csv"))
    champion_name = _champion_name()
    champion = curves.loc[
        (curves["family"] == "decision") & (curves["model"] == champion_name)
    ].copy()
    champion["share"] = champion.groupby("arm")["population_share"].transform(lambda s: s / s.max())
    champion = champion.loc[champion["population_share"] % 40 == 0]
    champion["arm_label"] = _label_arms(champion["arm"])
    fig = px.line(
        champion,
        x="share",
        y="gain",
        color="arm_label",
        title="Validation gain curves for the champion revenue model",
        labels={
            "share": "Share of scored lapsed hosts",
            "gain": "Normalised cumulative gain",
            "arm_label": "Arm",
        },
        color_discrete_map={ARM_LABELS[a]: ARM_COLORS[a] for a in TREATMENT_ARMS},
    )
    fig.update_xaxes(tickformat=".0%")
    _save(fig, "champion_gain_curves")


def plot_test_policy() -> None:
    table = pd.read_csv(project_path("artifacts", "policy_test.csv"))
    labels = {
        **ARM_LABELS,
        "random": "Random arm",
        "model": "Champion",
    }
    table["policy_label"] = table["policy"].map(labels)
    order = [ARM_LABELS[a] for a in ARM_ORDER] + ["Random arm", "Champion"]
    colors = [ARM_COLORS[a] for a in ARM_ORDER] + ["#0f766e", "#111827"]
    fig = go.Figure(
        go.Bar(
            x=table["policy_label"],
            y=table["revenue_90d_per_customer"],
            error_y=dict(
                type="data",
                symmetric=False,
                array=table["revenue_ci_high"] - table["revenue_90d_per_customer"],
                arrayminus=table["revenue_90d_per_customer"] - table["revenue_ci_low"],
            ),
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Held-out policy value of 90-day revenue",
        xaxis_title="Policy",
        yaxis_title="EUR per lapsed host",
        xaxis=dict(categoryorder="array", categoryarray=order),
    )
    _save(fig, "test_policy_value")


def plot_champion_policy_mix(cfg) -> None:
    bundle = joblib.load(project_path(cfg.models_dir) / "champion.joblib")
    splits = modelling_splits(load_raw_csv(cfg=cfg), cfg)
    test = splits["test"]
    uplift = predict_uplift(
        bundle["model"],
        bundle["pipeline"].transform(test),
        list(bundle["arms"]),
        bundle["control_arm"],
    )
    recommended = recommend_arms(
        uplift,
        sending_cost_eur=float(cfg.policy.sending_cost_eur),
        revenue_floor_eur=float(cfg.policy.revenue_floor_eur),
        control_arm=bundle["control_arm"],
    )
    mix = (
        recommended.value_counts(normalize=True)
        .reindex(ARM_ORDER)
        .fillna(0.0)
        .rename("share")
        .reset_index()
        .rename(columns={"index": "arm", "recommended_arm": "arm"})
    )
    if "arm" not in mix.columns:
        mix = mix.rename(columns={mix.columns[0]: "arm"})
    mix["arm_label"] = _label_arms(mix["arm"])
    fig = px.bar(
        mix,
        x="arm_label",
        y="share",
        color="arm_label",
        title="Champion offer mix on the test months",
        labels={"arm_label": "Recommended arm", "share": "Share of test lapsed hosts"},
        color_discrete_map={ARM_LABELS[a]: ARM_COLORS[a] for a in ARM_ORDER},
        category_orders={"arm_label": [ARM_LABELS[a] for a in ARM_ORDER]},
    )
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False)
    _save(fig, "champion_offer_mix")

    scored = test[["lapse_reason"]].join(uplift)
    by_reason = (
        scored.melt(id_vars="lapse_reason", var_name="arm", value_name="predicted_uplift")
        .groupby(["lapse_reason", "arm"], as_index=False)["predicted_uplift"]
        .mean()
    )
    by_reason["arm_label"] = _label_arms(by_reason["arm"])
    fig = px.bar(
        by_reason,
        x="lapse_reason",
        y="predicted_uplift",
        color="arm_label",
        barmode="group",
        title="Mean predicted revenue uplift by lapse reason on the test months",
        labels={
            "lapse_reason": "Lapse reason",
            "predicted_uplift": "Mean predicted revenue uplift (EUR)",
            "arm_label": "Arm",
        },
        color_discrete_map={ARM_LABELS[a]: ARM_COLORS[a] for a in TREATMENT_ARMS},
    )
    fig.update_xaxes(tickangle=-25)
    fig.update_layout(height=560)
    _save(fig, "predicted_uplift_by_reason")


def main() -> None:
    cfg = load_config()
    df = load_raw_csv(cfg=cfg)
    plot_arm_shares(df, cfg)
    plot_outcomes_by_arm(df, cfg)
    plot_outcomes_by_month(df, cfg)
    plot_balance_smd()
    plot_ate()
    plot_segment_ate()
    if project_path("artifacts", "validation_metrics.csv").exists():
        plot_validation_auuc()
        plot_validation_policy()
        plot_gain_curves()
    if (
        project_path("artifacts", "policy_test.csv").exists()
        and (project_path(cfg.models_dir) / "champion.joblib").exists()
    ):
        plot_test_policy()
        plot_champion_policy_mix(cfg)


if __name__ == "__main__":
    main()
