"""One experiment runner and one results format.

run_scenario() owns the loop:  plan (optimiser) -> agents act through the simulator -> simulator advances 10 min
-> metrics recorded -> repeat. The dashboard and the experiment scripts both call this; neither re-implements science.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import json
import time
import numpy as np

from fireline.sim.engine import Simulator, BURNING, BURNED, FIRELINE, WET, NEIGH, shift
from fireline.agents import AgentManager
from fireline.optimiser import make_strategy
from fireline.scenario import Scenario


@dataclass
class RunResult:
    scenario: dict
    strategy: str
    frames_state: np.ndarray        # (T+1, H, W) uint8 fire state per 10-minute step
    frames_intensity: np.ndarray    # (T+1, H, W) float32 kW/m
    agents: list                    # per frame: list of agent snapshots
    decisions: list                 # assignment log
    new_ignitions: list
    weather: list
    metrics: dict
    forecast_last: np.ndarray | None = None

    def save(self, path_prefix):
        np.savez_compressed(f"{path_prefix}.npz", state=self.frames_state, intensity=self.frames_intensity)
        with open(f"{path_prefix}.json", "w") as f:
            json.dump({"scenario": self.scenario, "strategy": self.strategy, "agents": self.agents,
                       "decisions": self.decisions, "new_ignitions": self.new_ignitions, "weather": self.weather,
                       "metrics": self.metrics}, f, default=float)


def containment(new_ign: list, burning_counts: list, quiet: int, step_min: float):
    """Separate the four fire phases (docs/METHODS.md):
    active fire exists     : burning cells > 0
    spreading              : new cells ignited during the step
    spread contained       : from step t on, no new ignitions until the end, observed for >= `quiet` steps
    extinguished           : burning cells == 0
    Containment time = end of the last step in which the fire spread (only if contained by the definition above)."""
    T = len(new_ign)
    spread_steps = [i for i, n in enumerate(new_ign) if n > 0]
    last = spread_steps[-1] + 1 if spread_steps else 0
    contained = (T - last) >= quiet
    ext = next((i + 1 for i, b in enumerate(burning_counts) if b == 0), None)
    return {"contained": bool(contained),
            "containment_time_min": float(last * step_min) if contained else float("nan"),
            "extinguished": ext is not None,
            "extinguish_time_min": float(ext * step_min) if ext is not None else float("nan")}


def run_scenario(grid, layers, cfg, scenario: Scenario, strategy: str, record: bool = True) -> RunResult:
    t0 = time.perf_counter()
    sim = Simulator(grid, layers, cfg)
    sim.reset([tuple(x) for x in scenario.ignitions], scenario.weather_at(0))
    mgr = AgentManager(grid, layers, cfg, scenario.fleet if strategy != "no_suppression" else {})
    strat = make_strategy(strategy, cfg)
    step_min = cfg["grid"]["step_s"] / 60
    frames_s, frames_i, snaps, burning_counts = [sim.state.state.copy()], [sim.state.intensity.astype(np.float32)], [mgr.snapshot()], []
    ctx = {}
    for t in range(scenario.duration_steps):
        w = scenario.weather_at(t)
        sim.state.weather = w
        if mgr.agents and (sim.state.state == BURNING).any() and sim.state.t_min >= cfg["agents"]["dispatch_delay_min"]:
            strat.plan(sim, mgr, ctx)
        if sim.state.t_min >= cfg["agents"]["dispatch_delay_min"]:
            mgr.step(sim, step_min)
        sim.step(w)
        burning_counts.append(int((sim.state.state == BURNING).sum()))
        if record:
            frames_s.append(sim.state.state.copy()); frames_i.append(sim.state.intensity.astype(np.float32)); snaps.append(mgr.snapshot())
    s = sim.state.state
    burned = (s == BURNING) | (s == BURNED)
    near_burn = np.zeros_like(burned)
    for dr, dc, _ in NEIGH:
        near_burn |= shift(burned, dr, dc, False)
    built = layers["built"] > 0
    hours = scenario.duration_steps * step_min / 60
    m = {
        "burned_ha": float(burned.sum() * (grid.cell_m ** 2) / 1e4),
        "exposed_built_cells": int((built & near_burn).sum()),
        "fireline_m": float(sum(a.line_cells for a in mgr.agents) * grid.cell_m),
        "water_l": float(sum(a.water_used_l for a in mgr.agents)),
        "agent_active_h": float(sum(a.active_min for a in mgr.agents) / 60),
        "travel_km": float(sum(a.travel_m for a in mgr.agents) / 1000),
        "cells_extinguished": int(sum(a.cells_extinguished for a in mgr.agents)),
        "refused_assignments": int(sum(a.refused for a in mgr.agents)),
        "reassignments": int(sum(1 for d in mgr.log if d.get("reassigned"))),
        "spread_rate_ha_h": float(burned.sum() * (grid.cell_m ** 2) / 1e4 / hours),
        "compute_s": float(time.perf_counter() - t0),
    }
    m.update(containment(sim.state.new_ignitions, burning_counts, cfg["containment"]["quiet_steps"], step_min))
    return RunResult(scenario.to_dict(), strategy, np.array(frames_s), np.array(frames_i), snaps, mgr.log,
                     sim.state.new_ignitions, scenario.weather, m, ctx.get("forecast_arrival_min"))
