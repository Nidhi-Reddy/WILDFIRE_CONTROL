# Evaluator guide (5 minutes)

**What Fireline does.** It simulates a wildfire on real terrain near Ooty (64 × 64 cells of 100 m, 10-minute steps),
predicts risk, and dispatches a limited fleet (3 crews, 2 engines, 1 helicopter by default) under movement,
capacity and cooldown constraints. It compares a nearest-unit baseline with risk-aware and dynamically replanned
strategies on the *same* incident, and reports measured results.

**Demo story (dashboard → "Incident (live)")**
1. Sidebar shows the incident: ignition cell, wind 8 m/s, 25 °C, 21 % RH, a 90° wind shift at step 15, the fleet.
2. "Risk & terrain": simulated burn probability and vulnerability for the current weather, real elevation/slope, fuel map.
3. Press ▶ Start: the fire spreads; units deploy after the 60-minute dispatch delay; solid lines are current assignments.
4. At step 15 the wind shifts; the fire turns; L3 replans every step and reassigns units (decision table, `reassigned = true`).
5. "Baseline vs optimised": same incident under all strategies side by side, metrics and fire-size curves. In the default
   incident L2 burns least and L3 burns more than the baseline: a single incident is not proof either way, which is why
   the Experiments tab exists.
6. "Experiments": 30 paired scenarios, box plots and Wilcoxon tests. "Predictive models": real NDWS test metrics.

**Where each PDF requirement lives**: [TRACEABILITY.md](TRACEABILITY.md). **How it works**: [METHODS.md](METHODS.md).
**Numbers**: [RESULTS.md](RESULTS.md). **What it cannot do**: [LIMITATIONS.md](LIMITATIONS.md).

**Honest reading of the results**
- Spread model (real data): LightGBM PR-AUC 0.249 on the NDWS test split vs persistence 0.107 and logistic regression 0.224.
  For context, the dataset paper reports 0.284 for a convolutional autoencoder and 0.225 for random forest.
- Strategies (simulated): the risk-aware strategies reduce burned area versus the baseline (mean −29 to −32 ha over 30
  scenarios, 10 wins / 5 losses / 15 ties, p ≈ 0.03–0.05) but use **more** water, fireline and travel. Most small
  fires are caught by every strategy (ties); gains appear when fires escape initial attack. Containment time does not
  differ significantly. These are outcomes inside our model, not validated real-world effectiveness.

**Data types** are labelled throughout: observed (DEM, WorldCover, NDWS), derived (slope, moisture), estimated (fuel
properties), synthetic (scenario weather and ignitions), simulated (fire, agents, risk).
