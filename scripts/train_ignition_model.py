"""Fire-ACTIVITY (ignition proxy) model from FIRMS VIIRS detections. Needs a FIRMS CSV in data/raw/firms/.

Label: cell-day has >= 1 nominal/high-confidence VIIRS detection AND its cell had none the previous day.
This is a proxy for new fire activity, NOT a verified ignition location (hotspots are not perimeters or
ignition points; cloud, overpass timing and small fires cause misses).
Features: static terrain/fuel per cell + day-of-year seasonality + 3-day prior activity within 1 km.
Models: logistic regression (baseline) + LightGBM (primary). Split by TIME (last year held out).
Weather features are added when ERA5-Land is available (adapter-ready, not bundled).
python scripts/train_ignition_model.py [--firms data/raw/firms]
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from fireline.config import path
from fireline.data.build import load_grid
from fireline.data.adapters import PointsAdapter, save_report
from fireline.models.spread_ml import metrics_at, best_threshold

ap = argparse.ArgumentParser(); ap.add_argument("--firms", default="data/raw/firms"); a = ap.parse_args()
files = sorted(path(a.firms).glob("*.csv"))
if not files:
    sys.exit("No FIRMS CSV found. Get a free MAP_KEY at https://firms.modaps.eosdis.nasa.gov/api/map_key/ and run "
             "python scripts/fetch_firms.py --key <MAP_KEY>")
grid, L = load_grid()
pa = PointsAdapter(files, grid); pa.inspect()
df, count, prov = pa.to_grid()
save_report(pa.report, path("reports/firms_quality.json"))
if df.empty:
    sys.exit("No detections inside the AOI. Enlarge the AOI or the date range; do not train on an empty label set.")
df["day"] = df.acq_date.dt.normalize()
days = pd.date_range(df.day.min(), df.day.max(), freq="D")
H, W = grid.shape
act = np.zeros((len(days), H, W), bool)
di = {d: i for i, d in enumerate(days)}
act[[di[d] for d in df.day], df.row.values, df.col.values] = True
from scipy import ndimage
prior = np.zeros_like(act, float)
for i in range(1, len(days)):
    prior[i] = ndimage.uniform_filter(act[max(0, i - 3):i].any(0).astype(float), 21)
new = act.copy(); new[1:] &= ~act[:-1]
static = np.stack([L[k] for k in ("elevation", "slope", "r0", "load", "exposure")], -1)
doy = np.array([d.dayofyear for d in days])
X = np.concatenate([np.broadcast_to(static, (len(days), H, W, 5)),
                    np.sin(2 * np.pi * doy / 365)[:, None, None, None] * np.ones((1, H, W, 1)),
                    np.cos(2 * np.pi * doy / 365)[:, None, None, None] * np.ones((1, H, W, 1)), prior[..., None]], -1)
y = new.astype(int)
years = np.array([d.year for d in days])
test_y = years.max()
tr, te = years < test_y, years == test_y
if y[tr].sum() < 20 or y[te].sum() < 5:
    sys.exit(f"Too few positive cell-days (train {y[tr].sum()}, test {y[te].sum()}); widen AOI/date range.")
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
Xtr, ytr = X[tr].reshape(-1, X.shape[-1]), y[tr].ravel(); Xte, yte = X[te].reshape(-1, X.shape[-1]), y[te].ravel()
res = {}
lr = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xtr, ytr)
p = lr.predict_proba(Xte)[:, 1]; res["logistic_regression"] = metrics_at(yte, p, best_threshold(ytr, lr.predict_proba(Xtr)[:, 1]))
g = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1).fit(Xtr, ytr)
p = g.predict_proba(Xte)[:, 1]; res["lightgbm"] = metrics_at(yte, p, best_threshold(ytr, g.predict_proba(Xtr)[:, 1]))
out = {"label": "new VIIRS fire activity per 100 m cell-day (ignition proxy)", "train_years": sorted(set(years[tr].tolist())),
       "test_year": int(test_y), "positives": {"train": int(ytr.sum()), "test": int(yte.sum())}, "results": res,
       "caveat": "threshold chosen on training years; hotspot-based labels; small AOI -> few positives"}
json.dump(out, open(path("reports/ignition_model_metrics.json"), "w"), indent=2)
g.booster_.save_model(str(path("models/ignition_lgbm.txt")))
print(json.dumps(out, indent=2))
