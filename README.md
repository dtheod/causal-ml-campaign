# Pareanight offer uplift engine

CausalML uplift models on a **synthetic** Pareanight winback experiment (60,000 rows). The question: for each lapsed host, which offer maximises incremental 90-day revenue?

Offers: `no_offer`, `reminder_only`, `discount_20`, `discount_40`, `free_bucket`, `bundle_3`.

> Not production data. Pack price 4.99 EUR and bundle price 11.99 EUR are assumptions. See `scripts/generate_pareanight_host_data.py`.

## Decision

- Rank models on 30-day return AUUC / Qini. These scores do not pick the champion.
- Pick the champion by IPW policy value of 90-day revenue on validation.
- A model wins only if a paired bootstrap puts its gain over the best blanket offer above zero.
- Score holdout once, after the champion is frozen.

Current champion: X-learner. Holdout revenue: 2.011 EUR per lapsed host, against 1.662 EUR for a blanket 40% discount. Details: `results/` and `RESULTS.md`.

## Tree

```text
causal-ml-campaign/
├── Makefile
├── pyproject.toml
├── README.md
├── RESULTS.md
├── src/                 # pipeline modules
│   ├── data.py
│   ├── features.py
│   ├── ate.py
│   ├── train_model.py
│   ├── score.py
│   ├── policy.py
│   ├── ope.py
│   ├── track.py
│   ├── results.py
│   └── monitor.py
├── scripts/             # data generator and blog charts
├── experiments/         # pipeline walkthrough notebook
├── tests/
├── api/                 # FastAPI stub
├── dashboard/           # Streamlit shell
├── data/raw/            # generated CSV
├── outputs/             # pipeline artefacts
├── results/             # committed champion summary
└── docs/                # blog draft and figures
```

## Run

```bash
make install
make data
make all
make test
```

`make help` lists every target. Steps in order:

| Step | Command | Writes |
| --- | --- | --- |
| Data | `make data` | `data/raw/pareanight_lapsed_host_winback.csv` |
| Features and checks | `make features` | `outputs/features/`, `outputs/labels/`, `outputs/checks/` |
| Average effects | `make ate` | `outputs/ate/` |
| Train | `make train` | `outputs/models/`, `outputs/predictions/` |
| Validation score | `make score` | `outputs/scores/val/`, `outputs/models/champion.joblib` |
| Holdout score | `make holdout` | `outputs/scores/holdout/` |
| Track | `make track` | `mlflow.db`, `mlruns/` |
| Results | `make results` | `results/` |

Same steps in Python: `python -m src.data`, `src.ate`, `src.train_model`, `src.score val`, `src.score holdout`, `src.track`, `src.results`.

Splits: train months 1-5, validation 6-7, holdout 8-9.

## Also

```bash
make mlflow          # UI at http://127.0.0.1:5000
make ope             # optional SNIPW / DM / DR policy values
make lint
make clean           # delete outputs/
uv run jupyter notebook experiments/03_pipeline_walkthrough.ipynb
uv run uvicorn api.main:app --port 8080
uv run streamlit run dashboard/app.py
```

The notebook walks through the same pipeline. The API and dashboard are scaffolds. Blog charts: `scripts/build_blog_figures.py` and `scripts/build_blog_diagrams.py`.

## Limits

The CSV is synthetic. Planted lapse-reason effects make the task cleaner than a live campaign. The uplift random forest is trained only on 30-day return. The champion is an offline result. Champion selection still uses the Hajek IPW estimator. `make ope` reports SNIPW, DM, DR, and Switch-DR values without changing that rule.
