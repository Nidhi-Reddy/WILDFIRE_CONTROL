# Fireline — Autonomous Wildfire Simulation & Containment Intelligence

OOTY HACKS 2026 · Mission 01. A working, offline wildfire decision-support platform on a **64 × 64 grid of
100 m cells advancing in 10-minute steps**, over a configurable area (default: Parsons Valley – Wenlock Downs,
Nilgiris, real Copernicus DEM + ESA WorldCover). It integrates:

- **Data pipeline**: `DatasetAdapter` (inspect → validate → quality → map → reproject/clip/resample → provenance).
- **Predictive AI**: next-day spread model (LightGBM, trained and tested on the real NDWS dataset);
  fire-activity (ignition proxy) model from FIRMS (script ready); simulated burn-probability risk and vulnerability.
- **Physics-based simulation**: Rothermel-structured cellular automaton (terrain, slope, fuel, moisture, wind, weather).
- **Multi-agent coordination**: crews, engines, helicopter with movement, capacity and cooldown constraints.
- **Resource optimisation**: L1 baseline, L2 risk-aware Hungarian assignment, L3 dynamic replanning.
- **Interactive dashboard**: Streamlit + Plotly, driven by the actual simulation runs.
- **Evaluation**: 30 paired scenarios, identical initial conditions, Wilcoxon tests.

Results with every number taken from saved outputs: [docs/RESULTS.md](docs/RESULTS.md).
How to evaluate in 5 minutes: [docs/EVALUATOR_GUIDE.md](docs/EVALUATOR_GUIDE.md).

## Quick start (offline, ~2 minutes)

```bash
# Python 3.11-3.13
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py                        # opens http://localhost:8501
```

The repository already contains the processed grid (`data/processed/`), trained models (`models/`), reports and
experiment results, so the dashboard and tests run **without internet**.

## Reproduce everything from raw data

```bash
pytest -q                                                 # 11 tests: grid, physics properties, agents, containment, app
python scripts/build_grid.py                              # raw DEM + WorldCover -> data/processed/grid.npz (+ provenance, quality report)
python scripts/build_grid.py --lon 76.70 --lat 11.45      # any other AOI (needs DEM/WorldCover tiles covering it)
python scripts/run_experiments.py                         # tuning seeds, then 30 paired evaluation scenarios -> results/
python scripts/train_spread_model.py --ndws <folder>      # NDWS train/eval/test .zarr folders -> models/, reports/
python scripts/make_report.py                             # regenerates docs/RESULTS.md from saved outputs
```

Raw data sources (download once, then everything is offline):

| Data | Get it | Put it in |
|---|---|---|
| Copernicus DEM GLO-30 tile | `https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N11_00_E076_00_DEM/Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif` | `data/raw/dem/` |
| ESA WorldCover 2021 v200 tile | `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N09E075_Map.tif` (a clip is bundled) | `data/raw/worldcover/` |
| NDWS (spread training) | Kaggle `fantineh/next-day-wildfire-spread` or Hugging Face `TheRootOf3/next-day-wildfire-spread` | any folder, unzip to `train.zarr`, `eval.zarr`, `test.zarr` |
| FIRMS VIIRS (optional) | free MAP_KEY, then `python scripts/fetch_firms.py --key KEY` | `data/raw/firms/` |

## Organiser data and the Hour-12 dataset

```bash
python scripts/hour12_inspect.py <file-or-folder>        # never changes anything; prints a decision checklist
python scripts/hour12_integrate.py <raster> --layer <name> [--replace elevation|landcover]   # Workflow A: integrate
python scripts/hour12_validate.py <data.zarr> [--map '{"theirs":"ours"}']                   # Workflow B: frozen-model validation
```
Core organiser rasters: put them in `data/raw/organiser/dem/` and `data/raw/organiser/landcover/`, set
`sources.core_source: organiser` in `config/default.yaml`, and rerun `build_grid.py`. See [docs/HOUR12.md](docs/HOUR12.md).

## Repository layout

```
config/default.yaml        every parameter (ESTIMATED values carry ranges)
fireline/grid.py           GridSpec: 64x64, 100 m, auto UTM CRS, row 0 = north
fireline/data/             adapters.py (DatasetAdapter), build.py (grid + provenance + quality)
fireline/features.py       slope/aspect (Horn), fuels from land cover, Simard EMC, Rothermel moisture damping
fireline/sim/engine.py     Simulator + SimState (single source of truth for the fire)
fireline/agents.py         Agent, TravelModel (Dijkstra/Tobler), AgentManager (validation + execution)
fireline/optimiser.py      L1 baseline, L2 risk-aware, L3 dynamic
fireline/scenario.py       Scenario (everything shared by paired runs)
fireline/runner.py         run_scenario() -> RunResult (the one results format), containment definitions
fireline/vulnerability.py  Monte Carlo burn probability and vulnerability
fireline/models/           spread_ml.py (features + metrics for the NDWS model)
app/streamlit_app.py       dashboard (display only)
scripts/                   build, train, experiments, hour-12, report
docs/                      METHODS, RESULTS, EVALUATOR_GUIDE, DATASETS, LIMITATIONS, HOUR12, TRACEABILITY
```

## Licences and credits
Copernicus DEM: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. ESA WorldCover 2021 v200
(Zanaga et al. 2022, CC BY 4.0). Next Day Wildfire Spread (Huot et al. 2022, CC BY 4.0). Full register:
[docs/DATASETS.md](docs/DATASETS.md).
