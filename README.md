# Pareanight offer uplift engine

CausalML uplift models on a **synthetic** Pareanight winback experiment (60,000 rows). The decision is which offer to send a lapsed host, including no offer, to maximise incremental 90-day revenue.

> Not production data. Pack prices and effects are planted assumptions. See `scripts/generate_pareanight_host_data.py`.

## Decision

- Ranking diagnostic: 30-day return AUUC / Qini
- Champion metric: IPW policy value of 90-day revenue on the validation months
- Test months are scored once, after the champion is frozen

## Quick start

```bash
uv sync
uv run python scripts/generate_pareanight_host_data.py
make test
make data        # schema, leakage, and balance checks
make ate         # average effects and planted-segment tables
make refute      # optional DoWhy-style ATE refutation checks
make train       # ranking models on return, decision models on revenue
make evaluate    # pick the champion by validation policy value
make policy      # held-out policy table for the champion
```

`make train` and `make evaluate` call the library modules directly. Prefect wrappers remain available as `python -m uplift.flows <step>`. `make refute` is optional and does not run as part of `make ate` or `make all`.

To run the same steps yourself, open `notebooks/03_pipeline_walkthrough.ipynb`. Leave `RETRAIN = False` to load the saved models. Set `RETRAIN = True` to fit every learner in the notebook.

## Layout

```
Makefile
pyproject.toml
config/                  # data, features, models, policy, GCP
src/uplift/              # data → features → ate → refute → train → evaluate → policy
notebooks/
docs/
tests/
data/raw/                # synthetic CSV
artifacts/               # ATE, balance, metrics, policy tables
```

## Limits

The CSV is synthetic. July and August are holiday months in the generator, so validation uses June and July together. The uplift random forest is trained only on 30-day return, because this CausalML build has no revenue forest. A pack costs 4.99 EUR in this synthetic file. That price is an assumption.
