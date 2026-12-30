# Pareanight offer uplift engine

CausalML uplift models on a **synthetic** Pareanight winback experiment (60,000 rows). The decision is which offer to send a lapsed host, including no offer, to maximise incremental 90-day revenue.

> Not production data. Pack prices and effects are planted assumptions. See `scripts/generate_pareanight_host_data.py`.

## Decision

- Ranking diagnostic: 30-day return AUUC / Qini
- Champion metric: IPW policy value of 90-day revenue on the validation months
- Every model policy competes with every blanket offer, including no offer. The best model
  is champion only if a paired bootstrap puts its gain over the best blanket offer above
  zero (`policy.require_significant_gain`); otherwise that blanket offer is champion
- Test months are scored once, after the champion is frozen

## Planted segments

The generator gives each lapse reason its own best offer on 90-day revenue:

| Lapse reason | Best offer |
| --- | --- |
| `payment_failed` | `reminder_only` |
| `too_expensive` | `discount_40` |
| `not_enough_packs` | `bundle_3` |
| `friends_lost_interest` | `free_bucket` |

`make ate` checks that the observed lift recovers each of these (`artifacts/segment_recovery.csv`).

## Result

The X-learner policy is the champion. On validation it beats the best blanket offer
(`discount_40`) by EUR 0.50 per lapsed host (95% interval 0.33 to 0.72). On the held-out
months it earns EUR 2.01 per lapsed host, against EUR 1.66 for a blanket 40% discount and
EUR 0.92 for no offer.

## Quick start

```bash
uv sync
uv run python scripts/generate_pareanight_host_data.py
make test
make data        # schema, leakage, and balance checks
make ate         # average effects and planted-segment tables
make train       # ranking models on return, decision models on revenue
make evaluate    # pick the champion by validation policy value
make policy      # held-out policy table for the champion
```

`make train` and `make evaluate` call the library modules directly. Prefect wrappers remain available as `python -m uplift.flows <step>`.

To run the same steps yourself, open `notebooks/03_pipeline_walkthrough.ipynb`. Leave `RETRAIN = False` to load the saved models. Set `RETRAIN = True` to fit every learner in the notebook.

## Layout

```
Makefile
pyproject.toml
config/                  # data, features, models, policy, GCP
src/uplift/              # data → features → ate → train → evaluate → policy
notebooks/
docs/
tests/
data/raw/                # synthetic CSV
artifacts/               # ATE, balance, metrics, policy tables
```

## Limits

The CSV is synthetic, and the planted segments make the task cleaner than a live campaign. July and August are holiday months in the generator, so validation uses June and July together. The uplift random forest is trained only on 30-day return, because this CausalML build has no revenue forest. A pack costs 4.99 EUR in this synthetic file. That price is an assumption.
