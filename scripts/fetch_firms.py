"""Download FIRMS VIIRS standard-processing detections for the AOI (needs internet + free MAP_KEY). Run ONCE, before the demo.
python scripts/fetch_firms.py --key <MAP_KEY> --start 2016-01-01 --end 2026-06-30 [--source VIIRS_SNPP_SP]
"""
import argparse, sys, time, io
from pathlib import Path
from datetime import date, timedelta
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import urllib.request
import pandas as pd
from fireline.config import path
from fireline.data.build import load_grid

ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--start", default="2016-01-01")
ap.add_argument("--end", default="2026-06-30"); ap.add_argument("--source", default="VIIRS_SNPP_SP"); ap.add_argument("--pad-deg", type=float, default=0.0)
a = ap.parse_args()
grid, _ = load_grid()
w, s, e, n = grid.bounds_lonlat()
area = f"{w - a.pad_deg:.4f},{s - a.pad_deg:.4f},{e + a.pad_deg:.4f},{n + a.pad_deg:.4f}"
d, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
frames = []
while d <= end:
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{a.key}/{a.source}/{area}/10/{d.isoformat()}"
    txt = urllib.request.urlopen(url, timeout=60).read().decode()
    if txt.strip() and not txt.lower().startswith("invalid"):
        df = pd.read_csv(io.StringIO(txt))
        if len(df):
            frames.append(df)
    d += timedelta(days=10)
    time.sleep(0.2)
out = path("data/raw/firms"); out.mkdir(parents=True, exist_ok=True)
df = pd.concat(frames) if frames else pd.DataFrame()
f = out / f"firms_{a.source}_{a.start}_{a.end}.csv"; df.to_csv(f, index=False)
print(f"saved {len(df)} detections to {f}")
