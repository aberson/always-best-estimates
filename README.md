# always-best-estimates

A local portfolio research and scenario engine: follow how daily market data becomes a forecast,
how that forecast changes an allocation, and what happens when you change the assumptions.
The universe is deliberately small — **SPY, ACWI, and AGG** — with a **21-trading-day forecast
horizon** and an always-on central portfolio.

- **Inspect the estimate.** Trace prices → features → forecasts → Black-Litterman returns →
  target weights, with formulas, worked examples, and data provenance in the dashboard.
- **Compare recipes.** Save alternate feature, model, view-source, and optimizer choices;
  run them on demand and compare their allocations beside the central portfolio.
- **Explore what-ifs.** Supply your own return assumptions and confidence levels, reuse a
  historical window, or start with the built-in scenario library.

![Dashboard showing cached price history, features, 21-day EWMA forecasts, Black-Litterman returns, and target weights for SPY, ACWI, and AGG.](docs/screenshots/dashboard.png)

*Actual app, captured September 8, 2026, using a separate database with cached prices through
August 28, 2026. FRED is disabled for this capture; the dashboard makes that state explicit.
All screenshots below use the same cache. Scenario assumptions are illustrative.*

Single-user, advisory display only. Runs on `127.0.0.1`, stores data in SQLite, and has no
broker connection, order execution, or authentication.

[Workflows](#workflows) · [How it works](#how-it-works) · [Run locally](#run-locally) ·
[Models and evaluation](#models-and-evaluation) · [Development](#development)

## Workflows

### Follow an allocation back to its inputs

The **Dashboard** shows the latest successful central run. Its five cards cover ingest,
features, forecast, blend, and optimization; data freshness appears in the run header.
Expand **“how is this computed?”** to see the formulas and worked examples behind the numbers.
The blend card puts the benchmark prior, selected views, posterior returns, and confidence
side by side. The optimizer card shows the resulting weights and the SPY/ACWI overlap caveat.

**Refresh** forces a new calculation from the cache. The scheduler checks roughly every five
minutes while the server is running and skips unchanged data. A separate daily job updates
the market-data cache after 22:00 UTC.

### Change a recipe and compare the result

A **config** is a named pipeline recipe. On **Config**, choose stage implementations, adjust
their parameters, rename the recipe, and use **Save as new config**. On **Compare**, click
**Run / refresh** for each alternative to see its weights, objective, and run timestamp.
The central config remains on the background loop.

![Comparison of four computed allocations: central EWMA, a 10% per-asset floor, minimum variance, and the built-in risk-off scenario.](docs/screenshots/compare.png)

*The same cached prices produce different allocations when the constraints, optimizer, or
views change. Here, the default gives AGG 0%; the floor variant assigns it 10%, and the
minimum-variance and risk-off variants reach the 60% per-asset cap.*

<details>
<summary>See the config editor and reproduce the 10% floor comparison</summary>

1. Open **Config** and select the central recipe.
2. Change **config name** to `10% floor`.
3. Under **Optimize**, leave `mvu` selected and set `min_weight` to `0.1`.
4. Click **Save as new config**, then open **Compare** and run the new recipe.

![Config editor showing basic features, EWMA forecasting, forecast-derived views, and an MVU optimizer with min_weight set to 0.1.](docs/screenshots/config.png)

**Save changes** edits the selected config, including the central one. Comparisons show each
config's latest successful run, so re-run an alternative after editing it.
Switching which config is central is currently an API action:
`POST /api/configs/{config_id}/central`. The central forecaster has a separate startup override;
see [Models and evaluation](#models-and-evaluation).

</details>

### Author a what-if scenario

A **scenario** is a saved set of Black-Litterman views — the return assumptions used in the
blend. On **Scenarios**, choose from bullish equity, bond rally, risk-off, and full-history
examples, or create your own:

| View source | What you supply |
|---|---|
| Forecast | Use the selected forecaster's estimates. |
| Counterfactual | Annual return assumptions and confidence levels for any subset of the three assets. |
| Historical | A past date window from which to derive views using realized returns. |

Attach the scenario to an alternate config, then run that config on **Compare**.

![Scenario library with forecast, bullish equity, bond rally, risk-off, and historical views; forms for authoring scenarios and attaching one to a config.](docs/screenshots/scenarios.png)

*The authoring forms contain unsaved examples: a 5% annual AGG return view and a 2020
historical window. Historical scenarios feed past returns into today's allocation calculation;
they do not simulate portfolio performance over that period.*

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/portfolio-pipeline-dark.svg">
  <img alt="Portfolio pipeline: daily prices and optional FRED data enter the SQLite cache, then features feed a 21-day forecast, the Black-Litterman blend combines the benchmark prior with forecast or historical/custom views, and a constrained optimizer produces target weights for the dashboard and comparison. The central config runs roughly every five minutes; alternatives run on demand." src="docs/diagrams/portfolio-pipeline-light.svg">
</picture>

Each config selects from four registries:

| Stage | Available implementations |
|---|---|
| Features | `basic`: log returns and realized volatility. `fracdiff_macro`: adds available FRED macro columns using release-lag-aware joins. |
| Forecaster | `ewma`: exponentially weighted returns baseline. `jepa`: a trained neural forecaster loaded from a checkpoint. |
| View source | `forecast`, `historical`, or `counterfactual`, selected by the attached scenario. |
| Optimizer | `mvu`: mean-variance utility with a turnover penalty. `min_variance`: minimizes portfolio variance. Both support a per-asset `min_weight` floor. |

The Black-Litterman prior uses a fixed **30% SPY / 30% ACWI / 40% AGG** benchmark.
Ledoit-Wolf covariance estimation handles the strong overlap between SPY and ACWI.
Allocations sum to 100%, are long-only, and cap each asset at **60%**. The default weight floor
is zero, so an asset can receive no allocation.

<details>
<summary>Calculation and runtime details</summary>

- **Consistent units.** Forecast mean and predictive standard deviation use the 21-day
  horizon. Confidence is calculated on that scale; the blend uses annualized excess returns
  with an explicit zero risk-free-rate convention.
- **Local recomputation.** Price and macro ingestion are separate from the five-minute
  calculation loop. Cached history remains available without fetching new prices.
- **Serialized writes.** Scheduled runs, on-demand runs, and config/scenario edits share one
  worker and one SQLite writer. Run records and stage details are persisted.
- **Feature scope.** Despite its name, the live `fracdiff_macro` builder does not add
  fractional-difference columns. Those require frozen training-fold parameters; the
  fractional-differencing and purged-validation utilities live in `backend/abe/afml/`.

Implementation: [registries](backend/abe/registry.py), [pipeline](backend/abe/pipeline.py),
[calculation explanations](backend/abe/calc.py), [scheduler](backend/abe/scheduler.py).

</details>

## Run locally

Use **uv**, **Python 3.12** (managed by uv), and **Node.js with npm**. The commands below are
for PowerShell, the project's development environment. No Docker or GPU is required.

```powershell
git clone https://github.com/aberson/always-best-estimates.git
cd always-best-estimates
uv sync --frozen
npm ci --prefix frontend

# Populate the local price cache (network required).
uv run python -m abe.ingest.prices --backfill

# Build first, then serve the UI and API together.
npm run build --prefix frontend
uv run uvicorn abe.api:app --host 127.0.0.1 --port 8140
```

Open **[http://127.0.0.1:8140](http://127.0.0.1:8140)**. The scheduler starts with the server
and triggers an initial run. Keep **one backend process**, with one worker and no `--reload`;
the scheduler owns the database writer. Local data lives in gitignored `data/abe.db`.

<details>
<summary>Enable optional FRED macro data</summary>

Create `.env` from the committed example if you do not already have one, then set
`FRED_API_KEY` to your key:

```powershell
Copy-Item .env.example .env
# Edit .env: FRED_API_KEY=<your-key>
uv run python -m abe.ingest.macro --backfill
```

Run the backfill with the backend stopped, then start it again. Without a key, the app runs
in an explicit macro-disabled mode. The `basic` feature set uses prices only; choose
`fracdiff_macro` in an alternate config to include available macro columns. The shipped
EWMA and default JEPA models consume log returns, so adding macro columns alone does not
make their forecasts macro-driven.

</details>

<details>
<summary>Frontend development and the Windows launcher</summary>

Run these in separate PowerShell terminals from the repository root:

```powershell
# Terminal 1: API + scheduler
uv run uvicorn abe.api:app --host 127.0.0.1 --port 8140
```

```powershell
# Terminal 2: Vite, with API requests proxied to port 8140
npm run dev --prefix frontend
```

Open **[http://127.0.0.1:5174](http://127.0.0.1:5174)**. After setup,
`.\scripts\launch-abe.ps1` can also start the backend and Vite and open the app in Chrome
(or the default browser).

</details>

## Models and evaluation

**EWMA is the default.** A small, CPU-trainable JEPA (Joint-Embedding Predictive Architecture)
ensemble is implemented, with offline training and a purged walk-forward evaluation against
the same forecasting interface.

The [committed July 8 evaluation](docs/eval/jepa-vs-ewma-2026-07-08.md) met its mechanical
promotion rule: pooled forecast MSE was about 2.8% lower, and 90% interval coverage was closer
to its target. Per-asset rank correlations were near zero for JEPA. This is a small measured
forecasting difference, with no demonstrated investment-performance advantage in that report.
The evaluation does not change the running app's model automatically.

<details>
<summary>Train, compare, and select JEPA</summary>

```powershell
uv run python -m abe.model.train --db data/abe.db --out data/jepa.pt
uv run python -m abe.eval.walk_forward --db data/abe.db --out docs/eval/jepa-vs-ewma-local.md
```

For an **on-demand config**, choose `jepa` under **Forecast**, set `checkpoint_path` to
`data/jepa.pt`, save as a new config, and run it on **Compare**.

The **central loop** currently uses the startup `ABE_MODEL` setting, which overrides the
config editor's forecaster choice and parameters. To use JEPA centrally, stop the backend
and start it from a PowerShell session with:

```powershell
$env:ABE_MODEL = "jepa"
$env:ABE_JEPA_CHECKPOINT = "data/jepa.pt"
uv run uvicorn abe.api:app --host 127.0.0.1 --port 8140
```

Set `$env:ABE_MODEL = "ewma"` and restart to return to the baseline. An absent or invalid
JEPA checkpoint fails at startup rather than silently changing the model.

</details>

## Development

| Layer | Stack |
|---|---|
| Backend | Python 3.12, FastAPI, uvicorn, asyncio scheduler |
| Data | yfinance, fredapi, SQLite with WAL |
| Portfolio math | PyPortfolioOpt 1.6.0, cvxpy with CLARABEL, NumPy, pandas, SciPy |
| Model and features | PyTorch, scikit-learn, statsmodels |
| Frontend | React, TypeScript, Vite, React Router |
| Checks | pytest, Ruff, strict mypy, TypeScript build |

```powershell
uv run pytest                    # default offline suite; smoke/network/realdb excluded
uv run ruff check .
uv run mypy backend
npm run build --prefix frontend

# Stop the backend first; requires a populated data/abe.db.
uv run pytest -m smoke           # real pipeline smoke; missing data is a failure
```

The pipeline, explanations, and scenario/compare engine are implemented. The
[four-hour scenario-engine soak](docs/soak/track2-soak-2026-07-11.md) passed on July 11, 2026.
Remaining acceptance work is tracked in the [scenario walkthrough](https://github.com/aberson/always-best-estimates/issues/36),
[V1 soak](https://github.com/aberson/always-best-estimates/issues/16), and
[degraded-mode check](https://github.com/aberson/always-best-estimates/issues/18).

| Where to look | Contents |
|---|---|
| [`backend/abe/`](backend/abe/) | Ingestion, features, models, blend, optimizers, storage, scheduler, and API. |
| [`frontend/src/`](frontend/src/) | Dashboard, config editor, comparison, and scenario authoring. |
| [`tests/`](tests/) | Calculation contracts, pipeline/API integration, model evaluation, and smoke checks. |
| [`scripts/`](scripts/) | Windows launcher, real pipeline smoke, and automated soak harness. |
| [`docs/`](docs/) | Research, evaluation reports, soak evidence, and screenshots. |
| [`plan.md`](plan.md) · [scenario-engine plan](docs/track2-scenario-engine-plan.md) | Design decisions and build history. |

Licensed under [MIT](LICENSE).
