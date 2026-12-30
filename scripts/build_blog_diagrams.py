"""Build small architecture diagrams for the four meta-learners."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "figures"

INK = "#111827"
MUTED = "#4b5563"
LINE = "#9ca3af"
BLUE = "#dbeafe"
BLUE_EDGE = "#2563eb"
GREEN = "#d1fae5"
GREEN_EDGE = "#059669"
AMBER = "#fef3c7"
AMBER_EDGE = "#d97706"
PURPLE = "#ede9fe"
PURPLE_EDGE = "#7c3aed"
SLATE = "#f3f4f6"
SLATE_EDGE = "#6b7280"
PINK = "#fce7f3"
PINK_EDGE = "#db2777"


def _box(ax, x, y, w, h, text, face, edge, fontsize=10):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.4,
        facecolor=face,
        edgecolor=edge,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
        linespacing=1.25,
    )
    return (x, y, w, h)


def _arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.3,
            color=LINE,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _right(box):
    x, y, w, h = box
    return (x + w, y + h / 2)


def _left(box):
    x, y, w, h = box
    return (x, y + h / 2)


def _top(box):
    x, y, w, h = box
    return (x + w / 2, y + h)


def _bottom(box):
    x, y, w, h = box
    return (x + w / 2, y)


def _new_figure(title: str, width=11.2, height=4.6):
    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", fontsize=14, color=INK, pad=8)
    return fig, ax


def _save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    svg = OUT_DIR / f"{name}.svg"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {png}")


def plot_s_learner() -> None:
    fig, ax = _new_figure("S-learner: one model, with the arm as an input", width=12.0)
    features = _box(ax, 0.3, 2.85, 1.9, 0.8, "Features X", BLUE, BLUE_EDGE)
    arm = _box(ax, 0.3, 1.55, 1.9, 0.8, "Arm A", SLATE, SLATE_EDGE)
    _box(ax, 3.05, 2.15, 2.35, 1.0, "One model\nμ(X, A)", GREEN, GREEN_EDGE)
    offer = _box(ax, 6.2, 2.85, 2.55, 0.8, "Predict ŷ\nif offer", AMBER, AMBER_EDGE)
    control = _box(ax, 6.2, 1.55, 2.55, 0.8, "Predict ŷ\nif no offer", SLATE, SLATE_EDGE)
    _box(ax, 9.5, 2.15, 2.2, 1.0, "Uplift =\nŷ offer − ŷ no offer", PINK, PINK_EDGE)

    _arrow(ax, _right(features), (3.05, 2.85))
    _arrow(ax, _right(arm), (3.05, 2.4))
    _arrow(ax, (5.4, 2.85), _left(offer))
    _arrow(ax, (5.4, 2.4), _left(control))
    _arrow(ax, _right(offer), (9.5, 2.85))
    _arrow(ax, _right(control), (9.5, 2.4))
    ax.text(
        0.3,
        0.55,
        "The same model scores every arm. Uplift is the change in the prediction.",
        fontsize=10,
        color=MUTED,
        va="center",
    )
    _save(fig, "s_learner_architecture")


def plot_t_learner() -> None:
    fig, ax = _new_figure("T-learner: one model per arm", width=12.0)
    control_rows = _box(ax, 0.3, 2.95, 2.15, 0.85, "Rows with\nno offer", SLATE, SLATE_EDGE)
    offer_rows = _box(ax, 0.3, 1.45, 2.15, 0.85, "Rows with\noffer k", BLUE, BLUE_EDGE)
    control_model = _box(ax, 3.15, 2.95, 2.35, 0.85, "Control model\nμ0(X)", GREEN, GREEN_EDGE)
    offer_model = _box(ax, 3.15, 1.45, 2.35, 0.85, "Offer model k\nμk(X)", GREEN, GREEN_EDGE)
    pred0 = _box(ax, 6.2, 2.95, 2.15, 0.85, "Predict ŷ0", SLATE, SLATE_EDGE)
    predk = _box(ax, 6.2, 1.45, 2.15, 0.85, "Predict ŷk", AMBER, AMBER_EDGE)
    _box(ax, 9.15, 2.15, 2.55, 1.0, "Uplift for offer k\n= ŷk − ŷ0", PINK, PINK_EDGE)

    _arrow(ax, _right(control_rows), _left(control_model))
    _arrow(ax, _right(offer_rows), _left(offer_model))
    _arrow(ax, _right(control_model), _left(pred0))
    _arrow(ax, _right(offer_model), _left(predk))
    _arrow(ax, _right(pred0), (9.15, 2.85))
    _arrow(ax, _right(predk), (9.15, 2.4))
    ax.text(
        0.3,
        0.55,
        "Each offer has its own model. The control model is shared.",
        fontsize=10,
        color=MUTED,
        va="center",
    )
    _save(fig, "t_learner_architecture")


def plot_x_learner() -> None:
    fig, ax = _new_figure(
        "X-learner: T-learner first, then a model of the imputed effect",
        width=12.0,
        height=5.2,
    )
    stage1 = _box(ax, 0.3, 3.85, 3.5, 0.9, "1. Fit T-learner\nmodels μ0 and μk", GREEN, GREEN_EDGE)
    stage2 = _box(
        ax,
        4.25,
        3.85,
        3.7,
        0.9,
        "2. Impute the effect\nD = Y − ŷ0 on offer rows\nD = ŷk − Y on control rows",
        BLUE,
        BLUE_EDGE,
        fontsize=9,
    )
    stage3 = _box(
        ax, 8.4, 3.85, 3.25, 0.9, "3. Fit effect models\non the imputed D", AMBER, AMBER_EDGE
    )
    stage4 = _box(
        ax,
        2.7,
        1.9,
        6.6,
        1.0,
        "4. Combine the two effect models\nwith the propensity score g(X)",
        PURPLE,
        PURPLE_EDGE,
    )
    uplift = _box(ax, 3.7, 0.4, 4.6, 0.85, "Uplift for offer k", PINK, PINK_EDGE)

    _arrow(ax, _right(stage1), _left(stage2))
    _arrow(ax, _right(stage2), _left(stage3))
    _arrow(ax, _bottom(stage2), (6.1, 2.9))
    _arrow(ax, _bottom(stage3), (8.3, 2.9))
    _arrow(ax, _bottom(stage4), _top(uplift))
    ax.text(
        0.3,
        0.7,
        "Repeat for each offer.\nUseful when arm sizes differ.",
        fontsize=10,
        color=MUTED,
        va="center",
    )
    _save(fig, "x_learner_architecture")


def plot_r_learner() -> None:
    fig, ax = _new_figure("R-learner: remove what the features already explain", width=12.0)
    features = _box(ax, 0.3, 2.15, 1.8, 0.9, "Features X", BLUE, BLUE_EDGE)
    outcome = _box(ax, 2.8, 3.05, 2.45, 0.9, "Outcome model\nm(X)", GREEN, GREEN_EDGE)
    propensity = _box(ax, 2.8, 1.25, 2.45, 0.9, "Propensity model\ne(X)", GREEN, GREEN_EDGE)
    y_res = _box(ax, 5.95, 3.05, 2.7, 0.9, "Outcome residual\nY − m(X)", AMBER, AMBER_EDGE)
    a_res = _box(ax, 5.95, 1.25, 2.7, 0.9, "Arm residual\nA − e(X)", SLATE, SLATE_EDGE)
    _box(
        ax,
        9.35,
        2.05,
        2.35,
        1.1,
        "Effect model\non residuals\n= uplift",
        PINK,
        PINK_EDGE,
    )

    _arrow(ax, _right(features), (2.8, 3.4))
    _arrow(ax, _right(features), (2.8, 1.8))
    _arrow(ax, _right(outcome), _left(y_res))
    _arrow(ax, _right(propensity), _left(a_res))
    _arrow(ax, _right(y_res), (9.35, 2.85))
    _arrow(ax, _right(a_res), (9.35, 2.35))
    ax.text(
        0.3,
        0.55,
        "Uses 3-fold cross-fit. The effect fit sees leftover signal.",
        fontsize=10,
        color=MUTED,
        va="center",
    )
    _save(fig, "r_learner_architecture")


def main() -> None:
    plot_s_learner()
    plot_t_learner()
    plot_x_learner()
    plot_r_learner()


if __name__ == "__main__":
    main()
