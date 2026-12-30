# Pareanight offer uplift engine

CausalML uplift models on a **synthetic** Pareanight winback experiment (60,000 rows). The decision is which offer to send a lapsed host, including no offer, to maximise incremental 90-day revenue.

> Not production data. Pack prices and effects are planted assumptions. See `scripts/generate_pareanight_host_data.py`.

## Decision

- Ranking diagnostic: 30-day return AUUC / Qini
- Champion metric: IPW policy value of 90-day revenue on the validation months
- Every model policy competes with every blanket offer, including no offer. The best model is champion only if a paired bootstrap puts its gain over the best blanket offer above zero; otherwise that blanket offer is champion
- Holdout months are scored once, after the champion is frozen

## Planted segments

The generator gives each lapse reason its own best offer on 90-day revenue:

| Lapse reason | Best offer |
| --- | --- |
| `payment_failed` | `reminder_only` |
| `too_expensive` | `discount_40` |
| `not_enough_packs` | `bundle_3` |
| `friends_lost_interest` | `free_bucket` |

`make ate` checks that the observed lift recovers each of these.

## Quick start

```bash
make install
make data        # generate the synthetic CSV if needed
make all         # features -> ate -> train -> score -> holdout -> results
make test
```

## Data and splits

One row is one lapsed host in a weekly campaign. Offers are randomly assigned.

- train: months 1-5
- val: months 6-7 (June, plus July, a holiday month)
- holdout: months 8-9

## Pipeline

| Target | Reads | Writes |
| --- | --- | --- |
| `make data` | generator script | `data/raw/pareanight_lapsed_host_winback.csv` |
| `make features` | raw CSV | `outputs/features/`, `outputs/labels/`, `outputs/checks/` |
| `make ate` | raw CSV | `outputs/ate/` |
| `make train` | feature files | `outputs/models/`, `outputs/predictions/` |
| `make score` | val predictions and labels | `outputs/scores/val/`, `outputs/models/champion.joblib` |
| `make holdout` | holdout predictions and labels | `outputs/scores/holdout/` |
| `make track` | saved models and val scores | `mlflow.db`, `mlruns/` |
| `make results` | scores and tracking id | `results/` |

## Tools

uv, pandas, CausalML, LightGBM, MLflow, pytest, Ruff.

## Limits

The CSV is synthetic, and the planted segments make the task cleaner than a live campaign. July and August are holiday months in the generator, so validation uses June and July together. The uplift random forest is trained only on 30-day return, because this CausalML build has no revenue forest. A pack costs 4.99 EUR in this synthetic file. That price is an assumption.
