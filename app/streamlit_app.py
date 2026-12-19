"""Fireline dashboard. It only DISPLAYS outputs of fireline.runner / fireline.vulnerability / saved reports;
it never re-implements the science. Run:  streamlit run app/streamlit_app.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fireline.config import load_config, path
from fireline.data.build import load_grid
from fireline.scenario import make_scenario
from fireline.runner import run_scenario
from fireline.optimiser import STRATEGIES
from fireline.sim.engine import Weather, STATE_NAMES
from fireline.vulnerability import burn_probability

st.set_page_config(page_title="Fireline", layout="wide", page_icon=None)
LABEL = {"no_suppression": "No suppression (reference)", "baseline": "L1 Baseline (nearest feasible)",
         "risk_aware": "L2 Risk-aware assignment", "dynamic": "L3 Risk-aware + dynamic replanning"}
KIND_SYMBOL = {"crew": "circle", "engine": "square", "helicopter": "diamond"}
KIND_COLOR = {"crew": "#ffd166", "engine": "#06d6a0", "helicopter": "#ef476f"}


@st.cache_resource
def base():
    cfg = load_config()
    grid, L = load_grid()
    return cfg, grid, L


cfg, grid, L = base()
H, W = grid.shape


@st.cache_data(show_spinner="Running the same incident under all four strategies...")
def run_all(params: str):
    p = json.loads(params)
    sc = make_scenario(L, cfg, p["seed"], fleet=p["fleet"], ignition=tuple(p["ignition"]),
                       base_weather=p["weather"], wind_shift=tuple(p["shift"]) if p["shift"] else None,
                       duration=p["steps"])
    out = {}
    for s in STRATEGIES:
        r = run_scenario(grid, L, cfg, sc, s)
        out[s] = {"state": r.frames_state, "intensity": r.frames_intensity, "agents": r.agents,
                  "decisions": r.decisions, "metrics": r.metrics, "new_ign": r.new_ignitions, "weather": r.weather}
    return sc.to_dict(), out


@st.cache_data(show_spinner="Monte Carlo burn probability under the current weather...")
def risk(wind, wdir, temp, rh, n):
    return burn_probability(grid, L, cfg, Weather(wind, wdir, temp, rh), n_runs=n, steps=24, seed=7)


def rgb(state, intensity):
    hs = (L["hillshade"] * 150 + 60).astype(np.uint8)
    img = np.stack([hs, hs, hs], -1).astype(float)
    lc = np.rint(L["landcover"]).astype(int)
    tint = {10: (40, 90, 40), 30: (120, 120, 50), 40: (110, 100, 60), 20: (80, 100, 50)}
    for k, col in tint.items():
        m = lc == k
        img[m] = 0.6 * img[m] + 0.4 * np.array(col)
    img[lc == 80] = (40, 80, 160)
    img[lc == 50] = (200, 60, 200)
    b = state == 3; img[b] = (35, 30, 30)
    f = state == 5; img[f] = (0, 230, 255)
    w = state == 4; img[w] = (90, 160, 255)
    burn = state == 2
    if burn.any():
        k = np.clip(intensity[burn] / 3000.0, 0, 1)[:, None]
        img[burn] = (1 - k) * np.array([255, 200, 0]) + k * np.array([255, 30, 0])
    return img.astype(np.uint8)


def fire_map(run, t, title, show_agents=True, height=560):
    fig = go.Figure(go.Image(z=rgb(run["state"][t], run["intensity"][t]), hoverinfo="skip"))
    if show_agents and run["agents"]:
        snaps = run["agents"][t]
        for kind in ("crew", "engine", "helicopter"):
            a = [s for s in snaps if s["kind"] == kind]
            if not a:
                continue
            # tracks so far
            for s in a:
                tr = [(fr_s["c"], fr_s["r"]) for fr in run["agents"][: t + 1] for fr_s in fr if fr_s["id"] == s["id"]]
                xs, ys = zip(*tr)
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=KIND_COLOR[kind], width=1, dash="dot"),
                                         showlegend=False, hoverinfo="skip"))
                if s["target"]:
                    fig.add_trace(go.Scatter(x=[s["c"], s["target"][1]], y=[s["r"], s["target"][0]], mode="lines",
                                             line=dict(color=KIND_COLOR[kind], width=2), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[s["c"] for s in a], y=[s["r"] for s in a], mode="markers+text", name=kind,
                                     text=[s["id"] for s in a], textposition="top center", textfont=dict(size=10, color="white"),
                                     marker=dict(symbol=KIND_SYMBOL[kind], size=13, color=KIND_COLOR[kind], line=dict(color="black", width=1)),
                                     hovertext=[f"{s['id']} {s['status']} cap {s['capacity']} target {s['target']}" for s in a],
                                     hoverinfo="text"))
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h"),
                      xaxis=dict(title="column (100 m cells, east →)", showgrid=False),
                      yaxis=dict(title="row (north at top)", showgrid=False))
    return fig


def heat(a, title, cs="YlOrRd", zmin=None, zmax=None, unit=""):
    fig = px.imshow(a, color_continuous_scale=cs, zmin=zmin, zmax=zmax, origin="upper", aspect="equal")
    fig.update_layout(title=title, height=420, margin=dict(l=0, r=0, t=40, b=0), coloraxis_colorbar=dict(title=unit))
    return fig


# ---------------- sidebar: one incident, identical for all strategies ----------------
st.sidebar.title("Fireline")
st.sidebar.caption(f"{cfg['aoi']['name']} · {H}×{W} cells · {grid.cell_m:.0f} m · EPSG:{grid.epsg} · 10-min steps")
with st.sidebar.form("incident"):
    st.subheader("Incident setup")
    c1, c2 = st.columns(2)
    ig_r = c1.number_input("Ignition row", 0, H - 1, 40)
    ig_c = c2.number_input("Ignition col", 0, W - 1, 44)
    wind = st.slider("Wind speed at 10 m (m/s)", 0.0, 15.0, 8.0, 0.5)
    wdir = st.slider("Wind FROM direction (° from north)", 0, 359, 78)
    temp = st.slider("Air temperature (°C)", 10.0, 40.0, 25.0, 0.5)
    rh = st.slider("Relative humidity (%)", 5.0, 90.0, 21.0, 1.0)
    st.markdown("**Weather change during the incident**")
    shift_on = st.checkbox("Wind shift", True)
    shift_step = st.slider("Shift at step (×10 min)", 1, 47, 15)
    shift_deg = st.slider("Wind direction change (°)", -180, 180, 90)
    st.markdown("**Firefighting resources**")
    n_crew = st.slider("Ground crews", 0, 6, cfg["agents"]["crew"]["count"])
    n_eng = st.slider("Engines", 0, 4, cfg["agents"]["engine"]["count"])
    n_heli = st.slider("Helicopters", 0, 2, cfg["agents"]["helicopter"]["count"])
    steps = st.slider("Duration (steps of 10 min)", 12, 72, cfg["scenario"]["duration_steps"])
    submitted = st.form_submit_button("Run incident", type="primary")

if not L["burnable"][ig_r, ig_c]:
    st.sidebar.error("Ignition cell is not burnable (water, built-up or bare). Pick another cell.")
params = json.dumps({"seed": 1, "fleet": {"crew": n_crew, "engine": n_eng, "helicopter": n_heli}, "ignition": [int(ig_r), int(ig_c)],
                     "weather": {"wind_ms": wind, "wind_from_deg": float(wdir), "temp_c": temp, "rh_pct": rh},
                     "shift": [int(shift_step), float(shift_deg)] if shift_on else None, "steps": int(steps)}, sort_keys=True)
if "params" not in st.session_state or submitted:
    st.session_state.params = params
    st.session_state.t = 0
    st.session_state.playing = False
scen, runs = run_all(st.session_state.params)
T = len(runs["baseline"]["state"]) - 1

tabs = st.tabs(["Incident (live)", "Risk & terrain", "Baseline vs optimised", "Experiments (30 scenarios)", "Predictive models", "Data & provenance", "About"])

# ---------------- tab 1: live incident ----------------
with tabs[0]:
    strat = st.radio("Strategy shown", STRATEGIES[1:], index=2, horizontal=True, format_func=lambda s: LABEL[s])
    b1, b2, b3, b4 = st.columns([1, 1, 1, 5])
    if b1.button("▶ Start"):
        st.session_state.playing = True
    if b2.button("⏸ Pause"):
        st.session_state.playing = False
    if b3.button("⟲ Reset"):
        st.session_state.playing = False; st.session_state.t = 0

    @st.fragment(run_every=0.7 if st.session_state.get("playing") else None)
    def live():
        if st.session_state.playing:
            st.session_state.t = min(st.session_state.t + 1, T)
            if st.session_state.t >= T:
                st.session_state.playing = False
        t = st.slider("Time step", 0, T, st.session_state.t, key=f"slider_{st.session_state.t}")
        st.session_state.t = t
        run = runs[strat]
        w = run["weather"][min(t, len(run["weather"]) - 1)]
        m1, m2, m3, m4, m5 = st.columns(5)
        s = run["state"][t]
        m1.metric("Elapsed", f"{t*10//60} h {t*10%60:02d} min")
        m2.metric("Burned + burning", f"{int(((s==2)|(s==3)).sum())} ha")
        m3.metric("Burning cells", int((s == 2).sum()))
        m4.metric("Wind", f"{w['wind_ms']:.1f} m/s from {w['wind_from_deg']:.0f}°")
        m5.metric("Max intensity", f"{run['intensity'][t].max():.0f} kW/m")
        left, right = st.columns([3, 2])
        left.plotly_chart(fire_map(run, t, f"{LABEL[strat]} · step {t}"), use_container_width=True)
        with right:
            st.markdown("**Units** (from the agent manager)")
            st.dataframe(pd.DataFrame(run["agents"][t]), hide_index=True, use_container_width=True, height=250)
            st.markdown("**Optimiser decisions so far**")
            dec = [d for d in run["decisions"] if d["t_min"] <= t * 10 and "score" in d]
            st.dataframe(pd.DataFrame(dec[-12:][::-1]), hide_index=True, use_container_width=True, height=250)
        st.caption("Legend: yellow→red = burning (by intensity), dark = burned, cyan = fireline built by crews, light blue = wetted by engines/helicopter, "
                   "magenta = built-up (WorldCover), dark blue = water. Markers: ● crew, ■ engine, ◆ helicopter; solid line = current assignment, dotted = track. "
                   f"Units are dispatched after {cfg['agents']['dispatch_delay_min']} min (detection + dispatch delay).")
    live()

# ---------------- tab 2: risk and terrain ----------------
with tabs[1]:
    st.markdown("Fire risk is **simulated**: the share of Monte Carlo fires (random ignitions, current sidebar weather, no suppression, 4 h) "
                "that reach each cell. Vulnerability weights it by exposure of built-up areas. It updates whenever the weather changes.")
    n = st.select_slider("Monte Carlo fires", [30, 60, 120, 240], 60)
    bp, vul = risk(wind, float(wdir), temp, rh, n)
    c1, c2 = st.columns(2)
    c1.plotly_chart(heat(bp, "Burn probability (simulated, 4 h)", zmin=0, zmax=max(bp.max(), 1e-3)), use_container_width=True)
    c2.plotly_chart(heat(vul, "Vulnerability = burn probability × (1 + w·exposure)", "Inferno"), use_container_width=True)
    c3, c4, c5 = st.columns(3)
    c3.plotly_chart(heat(L["elevation"], "Elevation (Copernicus DEM, m)", "earth", unit="m"), use_container_width=True)
    c4.plotly_chart(heat(L["slope"], "Slope (°)", "Viridis", unit="°"), use_container_width=True)
    lcn = {int(k): v["name"] for k, v in cfg["fuels"].items()}
    c5.plotly_chart(heat(L["r0"], "Estimated no-wind spread rate R0 (m/min) from land cover", "YlGn", unit="m/min"), use_container_width=True)
    vals, cnts = np.unique(np.rint(L["landcover"]).astype(int), return_counts=True)
    st.dataframe(pd.DataFrame({"WorldCover class": [lcn.get(v, v) for v in vals], "cells (ha)": cnts}), hide_index=True)

# ---------------- tab 3: comparison on the SAME incident ----------------
with tabs[2]:
    st.markdown("All four strategies ran on **exactly the same** ignition, weather timeline, wind shift, terrain, fuel, fleet and seed.")
    tsel = st.slider("Compare at step", 0, T, T, key="cmp_t")
    cols = st.columns(4)
    for col, s in zip(cols, STRATEGIES):
        col.plotly_chart(fire_map(runs[s], tsel, LABEL[s], show_agents=s != "no_suppression", height=380), use_container_width=True)
    mt = pd.DataFrame({LABEL[s]: runs[s]["metrics"] for s in STRATEGIES}).T
    keep = ["burned_ha", "contained", "containment_time_min", "extinguished", "extinguish_time_min", "exposed_built_cells",
            "water_l", "fireline_m", "agent_active_h", "travel_km", "cells_extinguished", "reassignments", "spread_rate_ha_h", "compute_s"]
    st.dataframe(mt[keep], use_container_width=True)
    curve = pd.DataFrame({LABEL[s]: [int(((f == 2) | (f == 3)).sum()) for f in runs[s]["state"]] for s in STRATEGIES})
    curve.index = curve.index * 10
    st.plotly_chart(px.line(curve, labels={"index": "minutes since ignition", "value": "burned + burning (ha)", "variable": ""},
                            title="Fire size over time (same incident)"), use_container_width=True)
    st.caption("One incident is an illustration, not proof. See the Experiments tab for 30 paired scenarios.")

# ---------------- tab 4: experiments ----------------
with tabs[3]:
    f = path("results/experiments_summary.json")
    if not f.exists():
        st.warning("Run `python scripts/run_experiments.py` first.")
    else:
        S = json.load(open(f)); df = pd.read_csv(path("results/experiments.csv"))
        st.markdown(f"**{S['n_scenarios']} evaluation scenarios** (seeds {cfg['experiments']['eval_seeds'][0]}–{cfg['experiments']['eval_seeds'][1]-1}), "
                    f"each run under all four strategies from identical initial conditions. Optimiser weight chosen on separate tuning seeds "
                    f"(asset_weight = {S['asset_weight']}). These are **simulated outcomes**, not real-world validated results.")
        metric = st.selectbox("Metric", ["burned_ha", "containment_time_min_censored", "exposed_built_cells", "water_l", "fireline_m", "agent_active_h", "travel_km"])
        st.plotly_chart(px.box(df, x="strategy", y=metric, points="all", category_orders={"strategy": STRATEGIES}), use_container_width=True)
        rows = []
        for k, v in S["paired_tests"].items():
            for m, r in v.items():
                rows.append({"comparison": k, "metric": m, **{a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}})
        st.markdown("**Paired comparison against the baseline** (negative difference = lower than baseline; Wilcoxon signed-rank on non-tied pairs)")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("containment_time_min_censored: runs not contained within the horizon are counted at the horizon (censored).")

# ---------------- tab 5: models ----------------
with tabs[4]:
    f = path("reports/spread_model_metrics.json")
    st.markdown("**Next-day spread model** trained on the real Next Day Wildfire Spread dataset (Huot et al. 2022; 1 km, daily, USA). "
                "Thresholds and early stopping were chosen on the eval split; the test split was scored once.")
    if f.exists():
        R = json.load(open(f))
        tab = pd.DataFrame({k: v["test"] for k, v in R["results"].items()}).T
        st.dataframe(tab[["pr_auc_average_precision", "roc_auc", "precision", "recall", "f1", "iou", "predicted_to_observed_area_ratio", "threshold"]].round(3), use_container_width=True)
        st.caption(f"Published reference (test AUC-PR, Huot et al. Table II): {R['published_reference_test_auc_pr']}")
        card = json.load(open(path("models/spread_model_card.json")))
        imp = pd.Series(card["feature_importance_gain"]).sort_values()
        st.plotly_chart(px.bar(imp, orientation="h", title="LightGBM feature importance (gain)"), use_container_width=True)
        st.info(card["scale_warning"] + " It is kept separate from the 100 m simulator and is the frozen model used for independent validation (Hour 12).")
    else:
        st.warning("Run `python scripts/train_spread_model.py --ndws <folder>` to train the spread model.")
    fi = path("reports/ignition_model_metrics.json")
    st.markdown("**Ignition / fire-activity model** (FIRMS VIIRS detections as an activity proxy, not verified ignitions)")
    if fi.exists():
        st.json(json.load(open(fi)))
    else:
        st.warning("Not trained yet: needs a FIRMS CSV in data/raw/firms (see README). Until then, risk maps use simulated burn probability with uniform ignitions.")

# ---------------- tab 6: data ----------------
with tabs[5]:
    st.markdown("Every layer carries its source, native resolution and type (observed / derived / estimated / synthetic / simulated).")
    st.json(json.load(open(path("data/processed/provenance.json"))))
    st.markdown("**Data-quality report**")
    st.json(json.load(open(path("reports/data_quality.json"))))

with tabs[6]:
    st.markdown((ROOT / "docs" / "EVALUATOR_GUIDE.md").read_text() if (ROOT / "docs" / "EVALUATOR_GUIDE.md").exists() else "See README.md")
