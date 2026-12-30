"""Artefact packaging, model card, Vertex AI registry."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from uplift.config import project_path


def write_model_card(cfg: DictConfig, path: Path | None = None) -> Path:
    out = path or project_path("docs", "model_card.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    artifacts = project_path(cfg.artifacts_dir)
    champion = "not selected yet"
    best_model = "not selected yet"
    policy_block = "Run `make evaluate` to score policies."
    champion_path = project_path(cfg.models_dir) / "champion.joblib"
    if champion_path.exists():
        import joblib

        bundle = joblib.load(champion_path)
        best_model = str(bundle["name"])
        policy = str(bundle.get("policy", "model"))
        champion = f"model policy ({best_model})" if policy == "model" else f"blanket `{policy}`"
    gate_line = ""
    gate_path = artifacts / "champion_selection.json"
    if gate_path.exists():
        import json

        gate = json.loads(gate_path.read_text())
        gate_line = (
            f"\n- Validation gain of `{gate['best_model']}` over blanket `{gate['best_blanket']}`: "
            f"{gate['gain']:.3f} EUR per customer "
            f"(95% CI {gate['gain_ci_low']:.3f} to {gate['gain_ci_high']:.3f})"
        )
    policy_path = artifacts / "policy_test.csv"
    if policy_path.exists():
        policy_block = "```\n" + pd.read_csv(policy_path).round(4).to_string(index=False) + "\n```"
    offers = ", ".join(f"`{arm}`" for arm in [cfg.data.control_arm, *cfg.data.treatment_arms])
    body = f"""# Model card

## Decision
Choose one of {offers}
to maximise incremental `{cfg.models.decision_outcome}` after a
sending cost of {cfg.policy.sending_cost_eur} EUR. `{cfg.models.ranking_outcome}`
is a ranking diagnostic, not the selection metric.

## Champion
- Champion: {champion}
- Best decision model: `{best_model}`
- Selection metric: `{cfg.models.selection_metric}` on the validation months. Every model
  policy competes with every blanket arm, including no offer, so a model only wins if it
  beats sending one offer to everyone.{gate_line}

## Data
Synthetic Pareanight lapsed-host winback experiment (`{cfg.data.raw_csv}`),
seed {cfg.data.generator_seed}.
Effects are planted assumptions, not live Pareanight facts.

## Split
- Train months: {list(cfg.data.split.train_months)}
- Validation months: {list(cfg.data.split.valid_months)}
- Test months: {list(cfg.data.split.test_months)}

## Held-out policy value
{policy_block}

## Limits
The CSV is synthetic. Effects are planted assumptions. July and August are
holiday months, so validation uses June and July together. The uplift random
forest is trained only on 30-day return, because this CausalML build has no
revenue forest. A champion chosen on validation can still lose to another
policy on the held-out months, and the intervals can overlap.

## Config snapshot
```yaml
{OmegaConf.to_yaml(cfg)}
```
"""
    out.write_text(body)
    return out


def register_champion(cfg: DictConfig) -> None:
    raise NotImplementedError("Vertex AI registration lands with GCP wiring.")


def main(overrides: list[str] | None = None) -> None:
    from uplift.config import load_config
    from uplift.log import setup_logging

    setup_logging()
    print(write_model_card(load_config(overrides)))


if __name__ == "__main__":
    main()
