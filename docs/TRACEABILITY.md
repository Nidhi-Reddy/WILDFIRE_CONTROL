# Requirement traceability (official PDF, 2 pages)

| PDF item | Page | Where it is implemented | Evidence |
|---|---|---|---|
| Platform modelling, predicting, visualising spread over complex terrain | 1 | whole repo; real Nilgiris terrain (2006–2423 m) | dashboard, RESULTS.md |
| Integrate physics simulation, predictive AI, multi-agent coordination, resource optimisation | 1 | runner.run_scenario loop | tests/test_core.py::test_agents_respect_constraints |
| Process multi-source data, address inconsistencies, reliable environment | 1 | fireline/data/adapters.py, build.py; requirements.txt; tests | reports/data_quality.json, provenance.json |
| Evaluate strategies vs baseline, measurable improvement | 1 | scripts/run_experiments.py | results/experiments_summary.json |
| Missing values, duplicates, inconsistent measurements, heterogeneous formats, feature engineering, spatio-temporal integration | 1 | RasterAdapter (_quality, fill_nearest, range checks, reprojection), PointsAdapter (column mapping, de-duplication, confidence filter), features.py | data_quality.json |
| Predictive model: ignition probabilities, propagation patterns, vulnerable regions, changing conditions | 1 | models/spread_ml.py + train_spread_model.py (propagation, real data); train_ignition_model.py (activity proxy, needs FIRMS); vulnerability.py (risk under current weather) | reports/spread_model_metrics.json |
| Physics: elevation, slope, vegetation density, moisture, wind direction, weather | 1 | sim/engine.py (slope, aspect, fuel load/R0 from land cover, Simard moisture + Rothermel damping, wind vector, T/RH) | tests: downwind, drier/windier |
| Multi-agent: movement constraints, capacity, cooldown | 1 | agents.py (TravelModel, AgentManager.feasible/assign/step, cooldowns) | test_agents_respect_constraints |
| Resource optimisation prioritising high-risk regions | 1 | optimiser.py L2/L3 | experiments |
| Visualise progression, risk zones, unit movements, containment operations | 1 | app/streamlit_app.py | tests/test_app.py |
| Compare baseline/optimised under identical initial conditions | 1 | Scenario object shared by all strategies; seeds | test_deterministic_with_same_inputs |
| 64 × 64 grid, 100 m, 10 minutes | 2 | config/default.yaml, GridSpec, Simulator.step | test_grid_spec_matches_pdf_constraints |
| Limited resources and operational constraints | 2 | config agents; AgentManager | tests |
| Mandatory core datasets / supplementary datasets | 2 | `sources.core_source: organiser` switch; DATASETS.md | HOUR12.md |
| Offline core | 2 | no network calls at runtime; bundled grid/models; Streamlit telemetry off | run with network disabled |
| Software only | 2 | — | — |
| Evaluation: data quality; model performance; simulation consistency; allocation efficiency; burned area & containment time; resources & travel; adaptability; technical understanding | 2 | data_quality.json; spread_model_metrics.json; tests; experiments (wind-shift scenarios); METHODS.md | RESULTS.md |
| Deliverables: platform; reproducible pipeline; interface; quantitative comparison; code + docs (methods, assumptions, limitations) | 2 | repo; README; METHODS; LIMITATIONS | — |
