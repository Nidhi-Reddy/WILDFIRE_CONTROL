"""Paired evaluation: every strategy runs on the SAME scenarios (ignition, weather, wind shift, fleet, seed).

Step 1 (tuning): choose optimiser.asset_weight on tuning seeds only.
Step 2 (evaluation): run all strategies on separate evaluation seeds; paired Wilcoxon signed-rank tests.
python scripts/run_experiments.py [--n-eval 30]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy.stats import wilcoxon
from fireline.config import load_config, path
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.runner import run_scenario
from fireline.optimiser import STRATEGIES

ap = argparse.ArgumentParser(); ap.add_argument("--n-eval", type=int, default=0); a = ap.parse_args()
cfg = load_config(); grid, L = load_grid()
E = cfg["experiments"]
t0 = time.time()

# ---- tuning (seeds never used in evaluation) ----
tune = []
for w in [0.0, 2.0, 5.0, 15.0]:
    c2 = load_config(overrides={"optimiser": {"asset_weight": w}})
    b = [run_scenario(grid, L, c2, make_scenario(L, c2, s), "dynamic", record=False).metrics for s in range(*E["tuning_seeds"])]
    tune.append({"asset_weight": w, "mean_burned_ha": float(np.mean([m["burned_ha"] for m in b])),
                 "mean_exposed_built": float(np.mean([m["exposed_built_cells"] for m in b]))})
tdf = pd.DataFrame(tune)
best = tdf.sort_values(["mean_burned_ha", "mean_exposed_built"]).iloc[0]["asset_weight"]
cfg = load_config(overrides={"optimiser": {"asset_weight": float(best)}})
print("tuning:\n", tdf.to_string(index=False), "\nchosen asset_weight =", best, flush=True)

# ---- evaluation ----
lo, hi = E["eval_seeds"]
if a.n_eval:
    hi = lo + a.n_eval
rows = []
for s in range(lo, hi):
    sc = make_scenario(L, cfg, s)
    for st in STRATEGIES:
        m = run_scenario(grid, L, cfg, sc, st, record=False).metrics
        rows.append({"scenario": sc.id, "seed": s, "strategy": st, "notes": sc.notes, **sc.weather[0], **m})
df = pd.DataFrame(rows)
dur = cfg["scenario"]["duration_steps"] * cfg["grid"]["step_s"] / 60
df["containment_time_min_censored"] = df["containment_time_min"].fillna(dur)   # not contained -> horizon (censored)
out = path("results"); out.mkdir(exist_ok=True)
df.to_csv(out / "experiments.csv", index=False)

metrics = ["burned_ha", "containment_time_min_censored", "exposed_built_cells", "water_l", "fireline_m", "agent_active_h", "travel_km"]
summary = {"n_scenarios": int(hi - lo), "asset_weight": float(best), "tuning": tune, "strategies": {}, "paired_tests": {}}
for st in STRATEGIES:
    d = df[df.strategy == st]
    summary["strategies"][st] = {m: {"median": float(d[m].median()), "q25": float(d[m].quantile(.25)), "q75": float(d[m].quantile(.75)),
                                     "mean": float(d[m].mean())} for m in metrics}
    summary["strategies"][st]["contained_fraction"] = float(d["contained"].mean())
base = df[df.strategy == "baseline"].set_index("seed")
for st in ["risk_aware", "dynamic"]:
    d = df[df.strategy == st].set_index("seed")
    res = {}
    for m in metrics:
        diff = (d[m] - base[m]).values
        nz = diff[diff != 0]
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else float("nan")
        res[m] = {"mean_diff_vs_baseline": float(diff.mean()), "median_diff": float(np.median(diff)),
                  "wins": int((diff < 0).sum()), "losses": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                  "wilcoxon_p": p}
    summary["paired_tests"][f"{st}_vs_baseline"] = res
summary["runtime_s"] = time.time() - t0
json.dump(summary, open(out / "experiments_summary.json", "w"), indent=2)
print(df.groupby("strategy")[metrics].median().round(1).to_string())
print(json.dumps(summary["paired_tests"], indent=1))
