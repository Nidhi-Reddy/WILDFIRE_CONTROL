# Fireline — Methods, assumptions and design review

This document is the corrected Phase 1 plan as built. Section 1 records what we changed after a critical review
(a teammate's review plus our own); later sections describe each component, its inputs/outputs, and what is
observed, derived, estimated, synthetic or simulated.

## 1. Critical issue register (review of the original Phase 1 plan)

| ID | Original decision | Problem | Severity | Correction (built) |
|---|---|---|---|---|
| R1 | 6+ ML families incl. three U-Nets, stacking, MLP | Not needed by the PDF; no time to train/evaluate honestly; adds no integration value | High | Two predictive models only: spread (persistence floor, logistic regression, LightGBM) and activity (LR, LightGBM, trains when FIRMS data present). No neural nets. |
| R2 | Physics-guided U-Net feeding simulator output into ML | Mixes 100 m/10-min simulation with 1 km/daily labels; indefensible scale coupling | High | Removed. Spread ML stays at its native 1 km/daily scale. |
| R3 | Architecture shown as boxes and arrows | Interfaces and the single source of truth were undefined | High | `SimState` (one object) is the only fire state; `runner.run_scenario` owns the loop; interfaces in section 3. |
| R4 | Dashboard listed as ten views | Risk of static charts unrelated to the run | High | Every chart reads `RunResult` or a saved report; the dashboard contains no science. |
| R5 | FIRMS hotspots used for labels and for "calibration IoU" | Hotspots are not perimeters or ignitions; IoU against them is invalid | High | FIRMS only labels a *fire-activity proxy*; no simulator calibration claimed; IoU used only where real masks exist (NDWS). |
| R6 | "Rothermel with Anderson fuel models" from WorldCover | WorldCover lacks fuel load, depth, SAV, moisture of extinction | High | Rothermel-*structured* semi-empirical model; every fuel number labelled ESTIMATED with a range; sensitivity tests listed. |
| R7 | "Calibrated against observed progression" | No 100 m progression data for the AOI | High | Claim removed. Simulator is verified by property tests, not calibrated. |
| R8 | Mixed resolutions (9 km, 1 km, 100 m, hourly, 10 min) | Risk of implying resampled data is high-resolution truth | Medium | Native resolution stored per layer in provenance; weather is a scenario input held constant within each hour. |
| R9 | Study area hard-wired | Organiser data may use another region | Medium | AOI is two numbers in `config/default.yaml` (or `--lon/--lat`); UTM CRS chosen automatically; overlap is validated. |
| R10 | Hungarian + MPC lookahead as the main optimiser | Too much for 24 h; objective subtracted hours from risk (unit error) | Medium | Levels L1–L3 built; L4 lookahead left as extension. Objective = ha-equivalent per hour (consistent units). |
| R11 | Containment = "no burning cell touches fuel" | Mixed containment with extinguishment | Medium | Four states defined separately (section 6). |
| R12 | Weights tuned and evaluated on the same runs | Optimistic bias | Medium | Tuning seeds 0–9, evaluation seeds 100–129, never mixed. |
| R13 | Monte Carlo burn probability with ignitions "from the ignition model" | No validated ignition model for the AOI yet | Low | Uniform ignitions by default; hook accepts model probabilities when trained. |
| R14 | Sentinel-2, MCD64A1, OSM, ERA5 all "core" | Cannot all be downloaded and processed in the time left; some hosts unreachable | Medium | Core = DEM + WorldCover (bundled) + NDWS (training). FIRMS/ERA5/OSM adapters ready, optional. |

Where we disagreed with the review: we kept the DatasetAdapter design and the Streamlit + Plotly stack unchanged,
kept Level 3 dynamic replanning (cheap and measurably useful here), and kept logistic regression *and* LightGBM for
spread because the comparison is itself evidence (persistence → LR → LightGBM).

## 2. Model reduction

| Original model | Decision | Reason | Final role |
|---|---|---|---|
| Persistence | Keep | Mandatory floor for spread | Spread baseline |
| Logistic regression | Keep | Transparent baseline | Spread + activity baseline |
| LightGBM | Keep (primary) | Strong on tabular per-pixel features, CPU-fast | Spread + activity primary |
| XGBoost | Remove | Duplicates LightGBM | — |
| Random forest | Remove | Duplicates LightGBM; published RF number kept as reference | — |
| MLP, stacking | Remove | No expected gain, extra tuning | — |
| U-Net / Attention U-Net / physics-guided U-Net | Postpone (research extension) | Training/eval cost; scale coupling problem (R2) | — |
| Vulnerability ML | Replace | Interpretable calculation is more defensible | Monte Carlo burn probability × exposure |

## 3. Architecture and interfaces

```
data/raw (read-only) --DatasetAdapter--> data/processed/grid.npz  (GridSpec + layers, all (64,64))
                                             |                      + provenance.json + reports/data_quality.json
                                             v
scenario.make_scenario(layers, cfg, seed) -> Scenario (ignitions, weather per step, fleet, duration)
                                             |
runner.run_scenario(grid, layers, cfg, scenario, strategy) -> RunResult
    loop each 10-min step:
      optimiser.plan(sim, manager, ctx)        # reads SimState, writes ONLY via manager.assign()
      manager.step(sim, 10)                    # agents move/act; effects ONLY via sim.extinguish/build_fireline/wet
      sim.step(weather_t)                      # fire spreads, SimState updated
      record frame (state, intensity, agent snapshots, decisions)
                                             |
app/streamlit_app.py  (reads RunResult + reports; no science)    scripts/run_experiments.py (paired runs -> results/)
```

Conventions: arrays are `(row, col)` with row 0 = north; cell = 100 m; time step = 600 s; directions in degrees
clockwise from north; wind direction = direction the wind comes FROM. Fire states: 0 non-burnable, 1 unburned fuel,
2 burning, 3 burned, 4 wetted (temporarily non-ignitable), 5 fireline.

Key interfaces:
- `GridSpec.from_config(cfg, lon, lat)`; `build_grid()`; `load_grid() -> (GridSpec, dict[str, ndarray(64,64)])`
- `Simulator.reset(ignitions, weather)`, `.step(weather) -> new_ignitions`, `.forecast(steps) -> arrival_min`,
  `.extinguish(r,c)`, `.build_fireline(r,c)`, `.wet(r,c,min)`, `.perimeter()`
- `AgentManager.feasible(agent, sim, r, c, action)`, `.assign(...) -> bool`, `.step(sim, minutes)`
- `Strategy.plan(sim, manager, ctx)`; strategies: `no_suppression`, `baseline` (L1), `risk_aware` (L2), `dynamic` (L3)
- `RunResult` (frames, agents, decisions, metrics) — the only results format.

## 4. Data and resolution management

| Layer | Source | Native | On grid | Type |
|---|---|---|---|---|
| Elevation | Copernicus DEM GLO-30 | 1 arc-second (~30 m) | area-average to 100 m | observed |
| Slope, aspect, hillshade | from elevation (Horn 3×3) | 100 m | — | derived |
| Land cover | ESA WorldCover 2021 v200 | 10 m | mode to 100 m | observed |
| Fuel properties (R0, load, Mx, residence, wind sensitivity) | lookup from land cover | — | 100 m | **estimated** |
| Built-up exposure | WorldCover class 50 + 1-cell buffer | 10 m → 100 m | — | derived |
| Weather (wind, T, RH) | scenario input (ERA5-Land adapter-ready) | hourly / user | constant within each hour | **synthetic** scenario |
| Dead fuel moisture | Simard (1968) EMC, 1-h time lag | — | scalar | derived |
| Fire state, intensity, arrival | simulator | 100 m, 10 min | — | **simulated** |
| Spread model training data | NDWS | 1 km, daily | kept at 1 km | observed |

Resampling never creates information: 1 km and 9 km sources are never presented as 100 m truth. Hourly weather is
held constant over its six 10-minute steps; we do not invent 10-minute variability.

## 5. Fire simulation (physics-structured, assumptions explicit)

Rate of spread per cell: `R_head = R0 · η_M(M)/η_M(M_ref) · (1 + φ_w + φ_s)` [m/min]
- `η_M` = Rothermel (1972) moisture damping polynomial with moisture of extinction `Mx` (estimated per class).
- `φ_w = c · U_mid^b · s_fuel` with `U_mid = 0.4 · U_10` (m/min). c, b and the fuel wind sensitivity are estimated
  (ranges in config); Rothermel's wind coefficient depends on fuel fineness, which WorldCover does not provide.
- `φ_s = a · tan²(slope)` (Rothermel form; `a` estimated, range 2–10).
- Wind and slope combine as vectors; the fire shape is an ellipse with the Anderson (1983) length-to-breadth ratio
  (capped at 5). The rate toward each of the 8 neighbours is the ellipse's extent in that direction (support
  function of an ellipse grown from its rear focus), which avoids the classic 8-neighbour artefact where a head fire
  stalls when the wind is between grid directions.
- Each cell keeps spreading until its flank front could cross it (`residence + cell / R_flank`, capped 6 h).
- CFL rule: internal sub-steps keep spread below 0.9 cell per sub-step; state is reported every 10 minutes.
- Fireline intensity `I = H · w · R` (Byram 1959), `H = 18 000 kJ/kg`.
- A fireline (100 m cleared cell) stops fire unless the approaching intensity exceeds 4 000 kW/m (estimated).
- Not modelled: spotting, crown fire, live fuel moisture, diurnal and terrain-induced wind changes.

Verification (tests/test_core.py): downwind spreads further than upwind; non-burnable cells never burn; drier and
windier weather burns at least as much; firelines stop low-intensity fire; results are deterministic for a seed.
There is **no calibration** against observed 100 m progression (none is available for the AOI). Sensitivity: the
estimated parameters and their ranges are in `config/default.yaml`; changing them is a one-line override.

## 6. Agents, suppression and containment

| Unit | Movement | Capability (intensity limit) | Resource | Cooldown |
|---|---|---|---|---|
| Ground crew | Dijkstra over Tobler hiking speed × 0.6 off-path; water impassable | build 1 cell of fireline per 20 min; direct attack ≤ 350 kW/m | 6 cells then rest | 30 min rest |
| Engine | 20 km/h on open (non-forest) terrain ≤ 15° slope or built-up (no road data) | wet line or attack ≤ 1 700 kW/m | 2 000 L, 500 L per cell | 30 min refill + return trip |
| Helicopter | straight line 150 km/h | 3×3 drop: extinguish ≤ 4 000 kW/m, wet the rest | 1 000 L per sortie | 20 min turnaround + return |

Intensity limits follow the common fire-suppression interpretation of fireline intensity (hand tools, engines,
aircraft); exact values are inputs, not validated effectiveness. Units are dispatched 60 min after ignition
(detection + dispatch delay, estimated). The manager refuses duplicate targets, infeasible actions, unreachable
paths and work during cooldown; burning cells are impassable for ground units.

Fire phases (separate, `runner.containment`):
1. **Active fire**: at least one burning cell.
2. **Spreading**: new cells ignited during the step.
3. **Spread contained**: from step t to the end, no new ignitions, observed for ≥ 3 steps (30 min).
   **Containment time** = end of the last step with spread.
4. **Extinguished**: no burning cells. Reported separately (extinguish time).
Runs not contained within the horizon are reported as not contained; in aggregate statistics they are censored at
the horizon and labelled as such.

## 7. Optimisation levels

| Level | Objective | Constraints | Inputs | Output | Cost |
|---|---|---|---|---|---|
| L1 baseline | minimise travel time to a burning perimeter cell (agents in ID order) | feasibility, no duplicates | perimeter, travel times | assignments | O(A · N log N) |
| L2 risk-aware | maximise Σ value/(eta + work) [ha-eq/h] via Hungarian assignment | feasibility, no duplicates, fire must not arrive before work ends (+10 min margin) | 1-h no-suppression forecast, exposure, perimeter | assignments of idle units | forecast + Dijkstra per agent + O(A·C) |
| L3 dynamic | as L2, all available units replanned every step | as L2 + hysteresis (switch only if 20% better) | as L2 each step | reassignments | as L2 per step |
| L4 lookahead | (not built) simulate candidate plans forward | — | — | — | research extension |

`value = 1 ha × (1 + w_asset × exposed cells within 300 m that the fire would reach)` for line/wet targets, and
`× number of unburned fuel neighbours` for attack targets. `w_asset` is chosen on tuning seeds only.

## 8. Evaluation protocol

- **Predictive (real data)**: NDWS official train/eval/test splits; thresholds and early stopping on eval; test scored
  once. Metrics: PR-AUC (average precision), ROC-AUC, precision, recall, F1, IoU, Dice, predicted/observed area ratio.
  FireMask = −1 (uncertain) pixels excluded.
- **Interventions (simulated)**: 30 evaluation scenarios (seeded synthetic ignitions and fire-season weather, 50%
  with a 60–135° wind shift), each run with all strategies from identical state. Metrics: burned area, containment
  and extinguish time, exposed built-up cells, water, fireline, unit active hours, travel distance, spread rate,
  computation time. Paired Wilcoxon signed-rank tests against the baseline; wins/losses/ties reported.
- Simulated outcomes measure the relative value of strategies **inside this model**; they are not real-world validated.
