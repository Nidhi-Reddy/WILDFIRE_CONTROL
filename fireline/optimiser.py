"""Containment strategies. Every strategy implements plan(sim, manager, ctx) and acts ONLY through
AgentManager.assign(), so whatever it decides is executed inside the simulator.

Level 1  baseline      nearest feasible burning perimeter cell, idle agents only, agents in ID order.
Level 2  risk_aware    Hungarian assignment maximising protected value per hour (ha-equivalent / h), using a
                       no-suppression forecast to place firelines/wet lines ahead of the fire; idle agents only.
Level 3  dynamic       Level 2 + replanning every step for all non-cooldown agents, with hysteresis.
Level 4  (lookahead)   not built: see docs/METHODS.md (research extension).

Objective (Levels 2-3), in consistent units:
    score(agent, cell) = value(cell) [ha-equivalent] / (eta(agent, cell) + work_time(agent, action)) [h]
    value = A_cell * (1 + w_asset * exposed cells protected) * spread weight
where A_cell = 1 ha, w_asset = ha-equivalents per exposed built-up-adjacent cell (config), and the spread weight is
the number of unburned fuel neighbours (attack) or 1 (line/wet). Infeasible pairs (capability, resources, the fire
arriving before the work is done) are excluded, never penalised.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy import ndimage

from fireline.sim.engine import FUEL, BURNING, WET

BIG = 1e9


class Strategy:
    name = "none"
    level = 0

    def plan(self, sim, mgr, ctx: dict):
        return []


class NoSuppression(Strategy):
    name = "no_suppression"
    level = 0


class Baseline(Strategy):
    name = "baseline"
    level = 1

    def plan(self, sim, mgr, ctx):
        perim, fuel_n = sim.perimeter()
        cells = np.argwhere(perim)
        if not len(cells):
            return []
        decisions = []
        for a in mgr.agents:
            if a.status != "idle" or a.target is not None:
                continue
            act = "drop" if a.kind == "helicopter" else "attack"
            t = mgr.travel.times_from(a.kind, a.r, a.c, mgr.blocked(sim))
            # targets themselves are burning (blocked); use the best neighbouring approach time
            tt = ndimage.minimum_filter(np.where(np.isfinite(t), t, BIG), size=3)
            order = np.argsort(tt[cells[:, 0], cells[:, 1]])
            for j in order:
                r, c = map(int, cells[j])
                if tt[r, c] >= BIG:
                    break
                taken = any(b.target and b.target[:2] == (r, c) for b in mgr.agents if b is not a)
                if taken or not mgr.feasible(a, sim, r, c, act):
                    continue
                if mgr.assign(a, sim, r, c, act, score=-tt[r, c] / 3600, reason="nearest feasible perimeter cell"):
                    decisions.append((a.id, r, c, act))
                    break
        return decisions


class RiskAware(Strategy):
    name = "risk_aware"
    level = 2
    replan_all = False

    def __init__(self, cfg):
        self.cfg = cfg
        O = cfg["optimiser"]
        self.h, self.w_asset, self.margin, self.gain = O["horizon_steps"], O["asset_weight"], O["safety_margin_min"], O["reassign_gain"]

    def _values(self, sim, ctx):
        L = sim.L
        arr = sim.forecast(self.h)                     # minutes from now, no suppression
        ctx["forecast_arrival_min"] = arr
        exposed = L["exposure"] > 0
        # exposed cells the fire would reach within the horizon
        threatened = exposed & np.isfinite(arr)
        # protected value of stopping the fire at a cell: exposed cells within 300 m that it would reach later
        k = np.ones((7, 7))
        thr_count = ndimage.convolve(threatened.astype(float), k, mode="constant")
        perim, fuel_n = sim.perimeter()
        return arr, thr_count, perim, fuel_n

    def plan(self, sim, mgr, ctx):
        arr, thr_count, perim, fuel_n = self._values(sim, ctx)
        st = sim.state.state
        cand = []
        line_cells = np.argwhere(np.isfinite(arr) & (st == FUEL) & (arr > 0))
        for r, c in line_cells:
            cand.append((int(r), int(c), "ahead", 1.0 * (1 + self.w_asset * thr_count[r, c])))
        for r, c in np.argwhere(perim):
            cand.append((int(r), int(c), "attack", float(fuel_n[r, c]) * (1 + self.w_asset * thr_count[r, c])))
        if not cand:
            return []
        cand.sort(key=lambda x: -x[3])
        cand = cand[:250]
        agents = [a for a in mgr.agents if a.available and (self.replan_all or (a.status == "idle" and a.target is None))]
        if not agents:
            return []
        S = np.full((len(agents), len(cand)), -BIG)
        act_of = {}
        blocked = mgr.blocked(sim)
        for i, a in enumerate(agents):
            t = mgr.travel.times_from(a.kind, a.r, a.c, blocked)
            tt = ndimage.minimum_filter(np.where(np.isfinite(t), t, BIG), size=3) if a.kind != "helicopter" else t
            for j, (r, c, kind, val) in enumerate(cand):
                if kind == "ahead":
                    act = {"crew": "line", "engine": "wet", "helicopter": "drop"}[a.kind]
                    eta_s = t[r, c] if np.isfinite(t[r, c]) else BIG
                else:
                    act = "drop" if a.kind == "helicopter" else "attack"
                    eta_s = tt[r, c]
                if eta_s >= BIG or not mgr.feasible(a, sim, r, c, act):
                    continue
                work = mgr.work_minutes(a, act)
                if kind == "ahead" and eta_s / 60 + work + self.margin >= arr[r, c]:
                    continue                                   # fire would arrive first: infeasible
                hours = (eta_s / 60 + work) / 60.0
                S[i, j] = val / max(hours, 1 / 60)
                act_of[(i, j)] = act
        rows, cols = linear_sum_assignment(-S)
        out = []
        for i, j in zip(rows, cols):
            if S[i, j] <= -BIG / 2:
                continue
            a = agents[i]
            r, c, kind, val = cand[j]
            if self.replan_all and a.target is not None:
                same = a.target[:2] == (r, c)
                cur_ok = mgr.feasible(a, sim, a.target[0], a.target[1], a.target[2])
                if same or (cur_ok and S[i, j] < self.gain * max(a.target_score, 1e-9)):
                    continue
                prev = a.target
                a.target = None  # release before reassigning
            else:
                prev = None
            if mgr.assign(a, sim, r, c, act_of[(i, j)], score=S[i, j],
                          reason=f"{kind}: value {val:.1f} ha-eq, {S[i, j]:.1f} ha-eq/h" + (f" (replaces {list(prev)})" if prev else "")):
                if prev is not None:
                    mgr.log[-1]["reassigned"] = True
                out.append((a.id, r, c, act_of[(i, j)]))
        return out


class Dynamic(RiskAware):
    name = "dynamic"
    level = 3
    replan_all = True


def make_strategy(name: str, cfg: dict) -> Strategy:
    return {"no_suppression": lambda: NoSuppression(), "baseline": lambda: Baseline(),
            "risk_aware": lambda: RiskAware(cfg), "dynamic": lambda: Dynamic(cfg)}[name]()


STRATEGIES = ["no_suppression", "baseline", "risk_aware", "dynamic"]
