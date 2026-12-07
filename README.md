# SentinX: Supply-Chain Disruption Early Warning

CPSC 491 capstone (CSUF). Estimates each country's risk of an economic disruption one year ahead, for **168 countries**,
from public economic, governance, debt, food and civil-unrest data. Outputs a **fragility score (0-100)**, a
**disruption alert** and **SHAP drivers**, served by FastAPI and shown on a dashboard.

**How the numbers are calculated, results and limitations: [docs/METHODS.md](docs/METHODS.md)**

## Run (from the repo root)

```bash
pip install -r requirements.txt
```

The processed data and trained model are in the repo, so you can skip straight to step 4.

| Step | Command | Output |
|---|---|---|
| 1. Download ACLED (once, ~370 MB, no login) | `python pipeline/download_acled_hdx.py` | `data/raw/acled_hdx/` |
| 2. Data pipeline | `python pipeline/run_pipeline.py` | `data/processed/*_country_year.csv`, `model_table.csv` |
| 3. Train, evaluate, explain | `python model/train.py` | `model/artifacts/`, `data/processed/predictions.csv` |
| 4. API + dashboard | `uvicorn api.main:app --reload` | http://localhost:8000/dashboard/ and http://localhost:8000/docs |
| 5. Tests | `pytest` | |

Debt data and IMF gap-fills come from the MetricsHour download (`data/raw/metricshour/`, not in git). Without it, the
pipeline keeps the committed `extra_country_year.csv`.

`pipeline/acled_country_year.py` is the original Asia-Pacific step. The main pipeline no longer runs it; its output is kept
as a cross-check.

## API

`GET /health`, `/countries`, `/heatmap`, `/countries/{iso3}/history`, `/countries/{iso3}/forecast`,
`/countries/{iso3}/attribution`, `/metrics`, and `POST /simulate`

## Next steps

Two-year forecast, uncertainty range around each score, full Next.js dashboard.
