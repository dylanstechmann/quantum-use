#!/usr/bin/env python3
"""Exact Python DP and continuous-SOC SciPy HiGHS MILP baselines for microgrid-mail.

Faithfully ports the Apache-2.0 24-hour interrupted microgrid dispatch model from
Lin, Ni, & Tang (IEEE PESGM 2024) / Das (2021) on frozen public NREL SAM (Phoenix, AZ)
and OpenEI residential load data, and compares discretized dynamic programming (N=50,
N=400) against continuous-SOC piecewise-linearized SciPy HiGHS MILP in both exact
upstream-parity and standard engineering dispatch modes.

Two cost conventions are exposed, and they are not interchangeable:

- ``upstream_bug_compat=True`` is the verbatim MATLAB ``F_costval_DP_FLT.m`` parity mode.
  It reproduces the upstream islanded-charging negative-credit bug exactly and therefore
  matches the frozen ``upstream_dp51_references`` (both total cost and SOC trajectory,
  from the committed upstream ``GM2024_Python/*_dp51.xls`` workbooks).
- ``upstream_bug_compat=False`` (default) is the bug-corrected upstream-rules model: the
  islanded surplus credit is clamped to ``0.0``. Every MILP parity comparison, gate
  evaluation and Tier-0 receipt uses this corrected convention.

Piecewise-linear DG cost envelope
---------------------------------
The MILP replaces the convex quadratic fuel term ``dg_a * p_dg**2`` with a tangent
(supporting-hyperplane) lower envelope using ``n_pwl_segments`` evenly spaced cuts over
``[min_dg, max_dg]``. A tangent at ``x_s`` underestimates ``a * p**2`` by ``a * (p - x_s)**2``,
so with segment width ``h = (max_dg - min_dg) / n_pwl_segments`` the exact worst-case
underestimate is ``a * h**2 / 4`` per generator-hour, attained midway between two adjacent cut
points. For the approved 24 segments that is ``0.0009 * 3.75**2 / 4 = 3.16e-3`` USD/h; the
measured envelope error on an optimal schedule is smaller because DG dispatch rarely lands
midway between cuts, and it is reported next to the analytic bound. The earlier plan sketch's
"< 5e-5 USD/hr" claim is not attainable with 24 or even 60 tangent cuts (60 cuts give
``5.1e-4`` USD/h, still an order of magnitude above the claim). The corrected bound is computed
by :func:`pwl_max_error_usd_per_hour` and every reported objective is re-evaluated exactly on the
returned schedule.
"""

from __future__ import annotations

import os

for _env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):  # must precede NumPy/SciPy imports
    os.environ.setdefault(_env, "1")

import math
import time
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

__all__ = (
    "SINGLE_SCENARIOS",
    "SINGLE_PWL_SEGMENTS",
    "evaluate_stage_upstream",
    "evaluate_soc_trajectory_upstream",
    "pwl_max_error_usd_per_hour",
    "pwl_max_error_bound_usd",
    "certified_gap",
    "solve_single_dp",
    "solve_single_milp",
    "verify_single_milp_solution",
)

# Approved piecewise-linear envelope size for the single-microgrid MILP.
SINGLE_PWL_SEGMENTS = 24

SINGLE_SCENARIOS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("fault_10_13", (10, 11, 12, 13)),
    ("fault_11_14", (11, 12, 13, 14)),
    ("fault_12_15", (12, 13, 14, 15)),
    ("fault_10_15", (10, 11, 12, 13, 14, 15)),
    ("fault_18_21", (18, 19, 20, 21)),
    ("fault_none", ()),
)


def pwl_max_error_usd_per_hour(dg_a: float, dg_min_kw: float, dg_max_kw: float, n_segments: int) -> float:
    """Exact worst-case tangent-envelope underestimate of ``dg_a * p**2`` per generator-hour.

    Tangent cuts underestimate ``a * p**2`` by ``a * (p - x_s)**2``; with ``S`` evenly spaced cut
    points the half-width of a covered segment is ``h/2`` with ``h = (max - min) / S``, giving a
    worst case of ``a * h**2 / 4``.
    """
    if isinstance(n_segments, bool) or not isinstance(n_segments, int) or n_segments < 1:
        raise ValueError(f"n_segments must be an int >= 1, got {n_segments!r}")
    width = (float(dg_max_kw) - float(dg_min_kw)) / float(n_segments)
    return float(dg_a) * width * width / 4.0


def pwl_max_error_bound_usd(
    data: dict[str, Any],
    n_segments: int,
    horizon_hours: int | None = None,
    mode: str = "engineering_standard",
) -> float:
    """Analytic bound on the total PWL underestimate over a 24-hour single-microgrid horizon."""
    params = data["parameters"]
    horizon = int(params["horizon_hours"]) if horizon_hours is None else int(horizon_hours)
    max_dg = 120.0 if mode == "upstream_parity" else float(params["max_dg_kw"])
    per_hour = pwl_max_error_usd_per_hour(
        float(params["dg_a_usd_per_kw2"]), float(params["min_dg_kw"]), max_dg, n_segments
    )
    return float(per_hour * horizon)


CERTIFIED_GAP_REL_TOL = 1e-9


def certified_gap(
    exact_cost_usd: float | None,
    best_bound_usd: float | None,
    *,
    rel_tol: float = CERTIFIED_GAP_REL_TOL,
) -> tuple[float | None, str]:
    """Certified nonlinear gap in percent plus a status string; fails closed.

    ``status`` is ``"certified"`` or one of ``"no_incumbent"``, ``"missing_bound"``,
    ``"invalid_bound"`` (the dual / best bound exceeds the exact incumbent cost beyond
    ``rel_tol``). A missing bound is never replaced by the incumbent objective and a violated
    bound is never clamped to a zero gap; both cases return ``None`` so the gap criterion fails.
    """
    if exact_cost_usd is None or not math.isfinite(float(exact_cost_usd)):
        return None, "no_incumbent"
    if best_bound_usd is None or not math.isfinite(float(best_bound_usd)):
        return None, "missing_bound"
    exact = float(exact_cost_usd)
    bound = float(best_bound_usd)
    scale = max(abs(exact), 1e-9)
    if bound - exact > rel_tol * scale:
        return None, "invalid_bound"
    return float(max(0.0, exact - bound) / scale * 100.0), "certified"


def evaluate_stage_upstream(
    real_batt: float,
    load_kw: float,
    ren_kw: float,
    price_usd: float,
    is_fault: bool,
    dg_a: float,
    dg_b: float,
    dg_c: float,
    min_dg: float,
    *,
    upstream_bug_compat: bool = False,
) -> tuple[float, dict[str, float]]:
    """Exact scalar port of F_costval_DP_FLT.m / F_costval_RL_FLT.m for one hour.

    Convention matches upstream MATLAB:
    - ``real_batt > 0``: battery charging power drawn at the AC bus (kW).
    - ``real_batt <= 0``: ``-real_batt`` is battery discharging power delivered at AC bus (kW).

    ``upstream_bug_compat=True`` reproduces the verbatim upstream MATLAB bug in
    ``F_costval_DP_FLT.m`` lines 106-117: during islanded surplus hours (``real_batt > 0``
    and ``enrgy_req <= 0``) ``fi_cost`` retains a negative export revenue even though
    ``to_grid`` is zeroed. That mode is kept only to reproduce the frozen
    ``upstream_dp51_references`` cost and SOC bit-for-bit.

    ``upstream_bug_compat=False`` (default) is the bug-corrected upstream-rules model: the
    islanded export credit is clamped to ``0.0``. This is the model used for the MILP
    parity comparison and for every Tier-0 gate decision.
    """
    if load_kw > ren_kw:
        if real_batt <= 0.0:
            batt_discharge = -real_batt
            batt_dch = min(batt_discharge, load_kw - ren_kw)
            remaining_demd = load_kw - ren_kw - batt_dch
            batt_charge = 0.0
            from_grid = max(0.0, remaining_demd)
            to_grid = 0.0
        else:
            remaining_demd = load_kw - ren_kw + real_batt
            batt_discharge = 0.0
            batt_charge = real_batt
            from_grid = max(0.0, remaining_demd)
            to_grid = 0.0

        dg_p = max(from_grid, min_dg)
        dg_cost = dg_a * dg_p * dg_p + dg_b * dg_p + dg_c
        if is_fault:
            dg_output = dg_p
            from_grid = 0.0
            cost = dg_cost
        else:
            grid_cost = from_grid * price_usd
            if grid_cost <= dg_cost:
                dg_output = 0.0
                cost = grid_cost
            else:
                dg_output = dg_p
                from_grid = 0.0
                cost = dg_cost
    else:
        if real_batt <= 0.0:
            batt_discharge = -real_batt
            extra_enrg = ren_kw - load_kw
            batt_charge = 0.0
            from_grid = 0.0
            dg_output = 0.0
            if is_fault:
                to_grid = 0.0
                cost = 0.0
            else:
                to_grid = extra_enrg + batt_discharge
                cost = -to_grid * price_usd
        else:
            enrgy_req = load_kw + real_batt - ren_kw
            batt_discharge = 0.0
            batt_charge = real_batt
            from_grid = max(0.0, enrgy_req)
            to_grid_signed = min(0.0, enrgy_req)
            to_grid = -to_grid_signed
            dg_output = 0.0
            cost = enrgy_req * price_usd
            if is_fault:
                if from_grid > 0.0:
                    dg_p = max(from_grid, min_dg)
                    dg_output = dg_p
                    cost = dg_a * dg_p * dg_p + dg_b * dg_p + dg_c
                elif not upstream_bug_compat:
                    cost = 0.0
                from_grid = 0.0
                to_grid = 0.0
            else:
                if enrgy_req > 0.0:
                    grid_cost = enrgy_req * price_usd
                    dg_p = max(from_grid, min_dg)
                    dg_cost = dg_a * dg_p * dg_p + dg_b * dg_p + dg_c
                    if dg_cost < grid_cost:
                        dg_output = dg_p
                        from_grid = 0.0
                        cost = dg_cost
                    else:
                        cost = grid_cost

    return float(cost), {
        "from_grid_kw": float(from_grid),
        "to_grid_kw": float(to_grid),
        "batt_discharge_kw": float(batt_discharge),
        "batt_charge_kw": float(batt_charge),
        "dg_output_kw": float(dg_output),
    }


def _evaluate_stage_upstream_vec(
    real_batt: np.ndarray,
    load_kw: float,
    ren_kw: float,
    price_usd: float,
    is_fault: bool,
    dg_a: float,
    dg_b: float,
    dg_c: float,
    min_dg: float,
    *,
    upstream_bug_compat: bool = False,
) -> np.ndarray:
    """Vectorized exact port of F_costval_DP_FLT.m over an array of candidate AC battery powers."""
    if load_kw > ren_kw:
        net = load_kw - ren_kw
        batt_dch = np.minimum(-real_batt, net)
        rem_neg = np.maximum(0.0, net - batt_dch)
        rem_pos = np.maximum(0.0, net + real_batt)
        from_grid = np.where(real_batt <= 0.0, rem_neg, rem_pos)
        dg_p = np.maximum(from_grid, min_dg)
        dg_cost = dg_a * (dg_p * dg_p) + dg_b * dg_p + dg_c
        if is_fault:
            return dg_cost
        grid_cost = from_grid * price_usd
        return np.minimum(grid_cost, dg_cost)

    extra = ren_kw - load_kw
    if is_fault:
        enrgy_req = load_kw + real_batt - ren_kw
        dg_p = np.maximum(np.maximum(0.0, enrgy_req), min_dg)
        dg_cost = dg_a * (dg_p * dg_p) + dg_b * dg_p + dg_c
        if upstream_bug_compat:
            pos_cost = np.where(enrgy_req > 0.0, dg_cost, enrgy_req * price_usd)
            return np.where(real_batt <= 0.0, 0.0, pos_cost)
        need_dg = (real_batt > 0.0) & (enrgy_req > 0.0)
        return np.where(need_dg, dg_cost, 0.0)

    cost_neg = -(extra - real_batt) * price_usd
    enrgy_req = load_kw + real_batt - ren_kw
    grid_cost_pos = enrgy_req * price_usd
    dg_p = np.maximum(np.maximum(0.0, enrgy_req), min_dg)
    dg_cost_pos = dg_a * (dg_p * dg_p) + dg_b * dg_p + dg_c
    cost_pos = np.where(enrgy_req > 0.0, np.minimum(grid_cost_pos, dg_cost_pos), grid_cost_pos)
    return np.where(real_batt <= 0.0, cost_neg, cost_pos)


def evaluate_soc_trajectory_upstream(
    data: dict[str, Any],
    soc_end_of_hour: Sequence[float],
    fault_hours_1based: Sequence[int],
    *,
    upstream_bug_compat: bool = False,
) -> dict[str, Any]:
    """Independently audit a 24-hour SOC trajectory under the exact upstream MATLAB rules."""
    params = data["parameters"]
    profiles = data["profiles"]
    horizon = int(params["horizon_hours"])
    if len(soc_end_of_hour) != horizon:
        raise ValueError(f"Expected {horizon} SOC values, got {len(soc_end_of_hour)}")

    eta_ch = float(params["eta_ch"])
    eta_dis = float(params["eta_dis"])
    es_kwh = float(params["es_kwh"])
    pmax_ch = float(params["pmax_ch_kw"])
    pmax_dis = float(params["pmax_dis_kw"])
    soc_min = float(params["soc_min"])
    soc_max = float(params["soc_max"])
    soc_prev = float(params["soc_init"])
    dg_a = float(params["dg_a_usd_per_kw2"])
    dg_b = float(params["dg_b_usd_per_kw"])
    dg_c = float(params["dg_c_usd"])
    min_dg = float(params["min_dg_kw"])

    loads = [float(x) for x in profiles["da_load_kw"]]
    rens = [float(x) for x in profiles["da_renewable_kw"]]
    prices = [float(x) for x in profiles["da_price_day1_usd_per_kwh"]]
    fault_set = {int(h) for h in fault_hours_1based}

    hourly_costs: list[float] = []
    hourly_dispatch: list[dict[str, float]] = []
    max_power_violation = 0.0
    max_soc_violation = 0.0

    for h_idx in range(horizon):
        soc_next = float(soc_end_of_hour[h_idx])
        max_soc_violation = max(max_soc_violation, soc_min - soc_next, soc_next - soc_max)
        pbatt = (soc_next - soc_prev) * es_kwh
        if pbatt > 0.0:
            real_batt = pbatt / eta_ch
            max_power_violation = max(max_power_violation, real_batt - pmax_ch)
        elif pbatt < 0.0:
            real_batt = pbatt * eta_dis
            max_power_violation = max(max_power_violation, -real_batt - pmax_dis)
        else:
            real_batt = 0.0

        c_hr, disp = evaluate_stage_upstream(
            real_batt,
            loads[h_idx],
            rens[h_idx],
            prices[h_idx],
            (h_idx + 1) in fault_set,
            dg_a,
            dg_b,
            dg_c,
            min_dg,
            upstream_bug_compat=upstream_bug_compat,
        )
        hourly_costs.append(c_hr)
        hourly_dispatch.append(disp)
        soc_prev = soc_next

    return {
        "total_cost_usd": float(sum(hourly_costs)),
        "hourly_costs_usd": hourly_costs,
        "hourly_dispatch": hourly_dispatch,
        "max_power_violation_kw": float(max(0.0, max_power_violation)),
        "max_soc_violation": float(max(0.0, max_soc_violation)),
        "terminal_soc_error": float(abs(soc_prev - float(params["soc_end"]))),
    }


def solve_single_dp(
    data: dict[str, Any],
    fault_hours_1based: Sequence[int],
    n_steps: int = 50,
    *,
    upstream_bug_compat: bool = False,
) -> dict[str, Any]:
    """Solve the exact upstream discrete-SOC DP (matching mainDP_Interrupted.m).

    ``upstream_bug_compat=True`` runs the verbatim MATLAB cost recurrence, including the
    islanded-charging negative-credit bug, and reproduces the frozen
    ``upstream_dp51_references`` cost and SOC trajectory at ``n_steps=50``.
    ``upstream_bug_compat=False`` (default) is the bug-corrected upstream-rules model that
    the Tier-0 MILP parity comparison and gate evaluation use.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 2:
        raise ValueError(f"n_steps must be an int >= 2, got {n_steps!r}")

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    params = data["parameters"]
    profiles = data["profiles"]
    horizon = int(params["horizon_hours"])
    eta_ch = float(params["eta_ch"])
    eta_dis = float(params["eta_dis"])
    es_kwh = float(params["es_kwh"])
    pmax_ch = float(params["pmax_ch_kw"])
    pmax_dis = float(params["pmax_dis_kw"])
    soc_min = float(params["soc_min"])
    soc_max = float(params["soc_max"])
    soc_init = float(params["soc_init"])
    soc_end = float(params["soc_end"])
    dg_a = float(params["dg_a_usd_per_kw2"])
    dg_b = float(params["dg_b_usd_per_kw"])
    dg_c = float(params["dg_c_usd"])
    min_dg = float(params["min_dg_kw"])

    loads = [float(x) for x in profiles["da_load_kw"]]
    rens = [float(x) for x in profiles["da_renewable_kw"]]
    prices = [float(x) for x in profiles["da_price_day1_usd_per_kwh"]]
    fault_set = {int(h) for h in fault_hours_1based}

    n_states = n_steps + 1
    delta = (soc_max - soc_min) / n_steps
    states = soc_min + delta * np.arange(n_states, dtype=np.float64)

    # Precompute static state-to-state AC power matrix (prev_state x next_state) and feasibility mask.
    # For hour 0, transitions start from soc_init rather than the full state grid.
    end_idx = int(round((soc_end - soc_min) / delta))
    if not math.isclose(float(states[end_idx]), soc_end, abs_tol=1e-9):
        raise ValueError(f"Terminal SOC {soc_end} does not lie on N={n_steps} grid")

    cur_states = np.array([soc_init], dtype=np.float64)
    cur_costs = np.array([0.0], dtype=np.float64)
    backpointers: list[np.ndarray] = []
    stage_state_indices: list[np.ndarray] = []

    for h_idx in range(horizon):
        pbatt = (states[None, :] - cur_states[:, None]) * es_kwh
        real_batt = np.where(pbatt > 0.0, pbatt / eta_ch, np.where(pbatt < 0.0, pbatt * eta_dis, 0.0))
        infeasible = (real_batt > pmax_ch + 1e-12) | (real_batt < -pmax_dis - 1e-12)

        stage_cost = _evaluate_stage_upstream_vec(
            real_batt,
            loads[h_idx],
            rens[h_idx],
            prices[h_idx],
            (h_idx + 1) in fault_set,
            dg_a,
            dg_b,
            dg_c,
            min_dg,
            upstream_bug_compat=upstream_bug_compat,
        )
        stage_cost = np.where(infeasible, np.inf, stage_cost)
        total_cand = cur_costs[:, None] + stage_cost
        best_prev = np.argmin(total_cand, axis=0)
        best_cost = total_cand[best_prev, np.arange(n_states)]
        feas_mask = np.isfinite(best_cost)
        feas_idx = np.flatnonzero(feas_mask)
        if len(feas_idx) == 0:
            raise RuntimeError(f"Infeasible DP stage at hour {h_idx + 1}")

        backpointers.append(best_prev[feas_idx])
        stage_state_indices.append(feas_idx)
        cur_costs = best_cost[feas_idx]
        cur_states = states[feas_idx]

    # Locate terminal SOC state in final feasible list.
    final_matches = np.flatnonzero(stage_state_indices[-1] == end_idx)
    if len(final_matches) == 0:
        raise RuntimeError(f"Terminal SOC {soc_end} unreachable for N={n_steps}")
    pos = int(final_matches[0])
    dp_cost = float(cur_costs[pos])

    soc_traj = [0.0] * horizon
    for h_idx in range(horizon - 1, -1, -1):
        soc_traj[h_idx] = float(states[int(stage_state_indices[h_idx][pos])])
        pos = int(backpointers[h_idx][pos])

    wall_s = float(time.perf_counter() - t_wall0)
    cpu_s = float(time.process_time() - t_cpu0)

    audit = evaluate_soc_trajectory_upstream(
        data, soc_traj, fault_hours_1based, upstream_bug_compat=upstream_bug_compat
    )
    if abs(audit["total_cost_usd"] - dp_cost) > 1e-9:
        raise RuntimeError(
            f"DP self-audit mismatch: dp_cost={dp_cost:.12f}, audit={audit['total_cost_usd']:.12f}"
        )

    return {
        "solver": f"exact_dp_N{n_steps}" + ("_upstream_bug_compat" if upstream_bug_compat else ""),
        "upstream_bug_compat": bool(upstream_bug_compat),
        "n_steps": n_steps,
        "n_states": n_states,
        "fault_hours_1based": [int(h) for h in fault_hours_1based],
        "total_cost_usd": dp_cost,
        "soc_end_of_hour": soc_traj,
        "hourly_costs_usd": audit["hourly_costs_usd"],
        "wall_time_s": wall_s,
        "cpu_time_s": cpu_s,
        "max_power_violation_kw": audit["max_power_violation_kw"],
        "max_soc_violation": audit["max_soc_violation"],
        "terminal_soc_error": audit["terminal_soc_error"],
    }


def verify_single_milp_solution(
    data: dict[str, Any],
    fault_hours_1based: Sequence[int],
    sol: dict[str, Any],
    *,
    mode: str,
    tol: float = 1e-5,
) -> dict[str, float]:
    """Independently audit every physical constraint and exact nonlinear cost of a single-microgrid MILP."""
    params = data["parameters"]
    profiles = data["profiles"]
    horizon = int(params["horizon_hours"])
    eta_ch = float(params["eta_ch"])
    eta_dis = float(params["eta_dis"])
    es_kwh = float(params["es_kwh"])
    pmax_ch = float(params["pmax_ch_kw"])
    pmax_dis = float(params["pmax_dis_kw"])
    soc_min = float(params["soc_min"])
    soc_max = float(params["soc_max"])
    soc_init = float(params["soc_init"])
    soc_end = float(params["soc_end"])
    dg_a = float(params["dg_a_usd_per_kw2"])
    dg_b = float(params["dg_b_usd_per_kw"])
    dg_c = float(params["dg_c_usd"])
    min_dg = float(params["min_dg_kw"])
    max_dg = 120.0 if mode == "upstream_parity" else float(params["max_dg_kw"])

    loads = [float(x) for x in profiles["da_load_kw"]]
    rens = [float(x) for x in profiles["da_renewable_kw"]]
    prices = [float(x) for x in profiles["da_price_day1_usd_per_kwh"]]
    fault_set = {int(h) for h in fault_hours_1based}

    soc = [float(x) for x in sol["soc_end_of_hour"]]
    p_ch = [float(x) for x in sol["batt_charge_kw"]]
    p_dis = [float(x) for x in sol["batt_discharge_kw"]]
    p_imp = [float(x) for x in sol["from_grid_kw"]]
    p_exp = [float(x) for x in sol["to_grid_kw"]]
    p_dg = [float(x) for x in sol["dg_output_kw"]]
    p_curt = [float(x) for x in sol["curtailment_kw"]]
    u_dg = [int(round(float(x))) for x in sol["dg_commit"]]

    max_bal_err = 0.0
    max_soc_dyn_err = 0.0
    max_bound_err = 0.0
    max_excl_err = 0.0
    exact_cost = 0.0

    soc_prev = soc_init
    for t in range(horizon):
        is_fault = (t + 1) in fault_set
        bal = (rens[t] + p_dis[t] + p_imp[t] + p_dg[t]) - (loads[t] + p_ch[t] + p_exp[t] + p_curt[t])
        max_bal_err = max(max_bal_err, abs(bal))

        soc_pred = soc_prev + (eta_ch * p_ch[t] - p_dis[t] / eta_dis) / es_kwh
        max_soc_dyn_err = max(max_soc_dyn_err, abs(soc[t] - soc_pred))

        max_bound_err = max(
            max_bound_err,
            soc_min - soc[t],
            soc[t] - soc_max,
            -p_ch[t],
            p_ch[t] - pmax_ch,
            -p_dis[t],
            p_dis[t] - pmax_dis,
            -p_imp[t],
            -p_exp[t],
            -p_curt[t],
            -p_dg[t],
        )
        if u_dg[t] == 1:
            max_bound_err = max(max_bound_err, min_dg - p_dg[t], p_dg[t] - max_dg)
        else:
            max_bound_err = max(max_bound_err, abs(p_dg[t]))
        if is_fault:
            max_bound_err = max(max_bound_err, abs(p_imp[t]), abs(p_exp[t]))
            if mode == "upstream_parity" and loads[t] > rens[t]:
                if u_dg[t] != 1:
                    raise ValueError(f"Hour {t + 1}: upstream_parity requires DG on during fault when load > ren")
        if mode == "upstream_parity":
            if loads[t] > rens[t]:
                max_bound_err = max(max_bound_err, abs(p_exp[t]))
            if u_dg[t] == 1:
                max_excl_err = max(max_excl_err, abs(p_imp[t]), abs(p_exp[t]))

        max_excl_err = max(max_excl_err, min(p_ch[t], p_dis[t]), min(p_imp[t], p_exp[t]))

        if u_dg[t] == 1:
            exact_cost += dg_a * p_dg[t] * p_dg[t] + dg_b * p_dg[t] + dg_c
        exact_cost += (p_imp[t] - p_exp[t]) * prices[t]
        soc_prev = soc[t]

    term_err = abs(soc[-1] - soc_end)
    max_violation = max(max_bal_err, max_soc_dyn_err, max_bound_err, max_excl_err, term_err)
    if max_violation > tol:
        raise ValueError(
            f"Single MILP ({mode}) constraint violation {max_violation:.3e} > {tol:.1e} "
            f"(bal={max_bal_err:.2e}, dyn={max_soc_dyn_err:.2e}, bnd={max_bound_err:.2e}, "
            f"excl={max_excl_err:.2e}, term={term_err:.2e})"
        )
    return {
        "exact_nonlinear_cost_usd": float(exact_cost),
        "max_constraint_violation": float(max_violation),
    }


def solve_single_milp(
    data: dict[str, Any],
    fault_hours_1based: Sequence[int],
    *,
    mode: str = "upstream_parity",
    n_pwl_segments: int = SINGLE_PWL_SEGMENTS,
    time_limit_s: float = 60.0,
    mip_rel_gap: float = 1e-4,
) -> dict[str, Any]:
    """Solve continuous-SOC 24-hour interrupted microgrid dispatch via SciPy HiGHS MILP."""
    if mode not in ("upstream_parity", "engineering_standard"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if isinstance(n_pwl_segments, bool) or not isinstance(n_pwl_segments, int) or n_pwl_segments < 4:
        raise ValueError(f"n_pwl_segments must be an int >= 4, got {n_pwl_segments!r}")

    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    params = data["parameters"]
    profiles = data["profiles"]
    horizon = int(params["horizon_hours"])
    eta_ch = float(params["eta_ch"])
    eta_dis = float(params["eta_dis"])
    es_kwh = float(params["es_kwh"])
    pmax_ch = float(params["pmax_ch_kw"])
    pmax_dis = float(params["pmax_dis_kw"])
    soc_min = float(params["soc_min"])
    soc_max = float(params["soc_max"])
    soc_init = float(params["soc_init"])
    soc_end = float(params["soc_end"])
    dg_a = float(params["dg_a_usd_per_kw2"])
    dg_b = float(params["dg_b_usd_per_kw"])
    dg_c = float(params["dg_c_usd"])
    min_dg = float(params["min_dg_kw"])
    # Upstream F_costval_DP_FLT.m does not impose an upper DG cap (peak load + max charge <= 120 kW).
    max_dg = 120.0 if mode == "upstream_parity" else float(params["max_dg_kw"])
    big_m_grid = 150.0

    loads = [float(x) for x in profiles["da_load_kw"]]
    rens = [float(x) for x in profiles["da_renewable_kw"]]
    prices = [float(x) for x in profiles["da_price_day1_usd_per_kwh"]]
    fault_set = {int(h) for h in fault_hours_1based}

    # Variable blocks (contiguous by type):
    # soc[0..H], p_ch[0..H-1], p_dis[0..H-1], p_imp[0..H-1], p_exp[0..H-1],
    # p_dg[0..H-1], p_curt[0..H-1], q_dg[0..H-1], u_dg[0..H-1], z_ch[0..H-1], g_imp[0..H-1]
    off_soc = 0
    off_ch = off_soc + (horizon + 1)
    off_dis = off_ch + horizon
    off_imp = off_dis + horizon
    off_exp = off_imp + horizon
    off_dg = off_exp + horizon
    off_curt = off_dg + horizon
    off_q = off_curt + horizon
    off_u = off_q + horizon
    off_z = off_u + horizon
    off_g = off_z + horizon
    n_vars = off_g + horizon

    c_obj = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int8)

    lb[off_soc : off_soc + horizon + 1] = soc_min
    ub[off_soc : off_soc + horizon + 1] = soc_max
    lb[off_soc] = ub[off_soc] = soc_init
    lb[off_soc + horizon] = ub[off_soc + horizon] = soc_end

    ub[off_ch : off_ch + horizon] = pmax_ch
    ub[off_dis : off_dis + horizon] = pmax_dis
    ub[off_imp : off_imp + horizon] = big_m_grid
    ub[off_exp : off_exp + horizon] = big_m_grid
    ub[off_dg : off_dg + horizon] = max_dg
    ub[off_curt : off_curt + horizon] = big_m_grid
    ub[off_q : off_q + horizon] = dg_a * max_dg * max_dg + 1.0

    for off_bin in (off_u, off_z, off_g):
        ub[off_bin : off_bin + horizon] = 1.0
        integrality[off_bin : off_bin + horizon] = 1

    for t in range(horizon):
        is_fault = (t + 1) in fault_set
        c_obj[off_imp + t] = prices[t]
        c_obj[off_exp + t] = -prices[t]
        c_obj[off_dg + t] = dg_b
        c_obj[off_q + t] = 1.0
        c_obj[off_u + t] = dg_c

        if is_fault:
            ub[off_imp + t] = 0.0
            ub[off_exp + t] = 0.0
            if mode == "upstream_parity" and loads[t] > rens[t]:
                lb[off_u + t] = 1.0
        else:
            if mode == "upstream_parity" and loads[t] > rens[t]:
                ub[off_exp + t] = 0.0

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    con_lb: list[float] = []
    con_ub: list[float] = []

    def _add_row(entries: Sequence[tuple[int, float]], low: float, high: float) -> None:
        r_idx = len(con_lb)
        for col, coef in entries:
            rows.append(r_idx)
            cols.append(col)
            vals.append(coef)
        con_lb.append(low)
        con_ub.append(high)

    pwl_pts = np.linspace(min_dg, max_dg, n_pwl_segments + 1)

    for t in range(horizon):
        # 1. Power balance: p_dis + p_imp + p_dg - p_ch - p_exp - p_curt == load - ren
        _add_row(
            (
                (off_dis + t, 1.0),
                (off_imp + t, 1.0),
                (off_dg + t, 1.0),
                (off_ch + t, -1.0),
                (off_exp + t, -1.0),
                (off_curt + t, -1.0),
            ),
            loads[t] - rens[t],
            loads[t] - rens[t],
        )
        # 2. SOC dynamics: es_kwh * soc[t+1] - es_kwh * soc[t] - eta_ch * p_ch + (1/eta_dis) * p_dis == 0
        _add_row(
            (
                (off_soc + t + 1, es_kwh),
                (off_soc + t, -es_kwh),
                (off_ch + t, -eta_ch),
                (off_dis + t, 1.0 / eta_dis),
            ),
            0.0,
            0.0,
        )
        # 3. Charge/discharge exclusivity via z_ch[t]
        _add_row(((off_ch + t, 1.0), (off_z + t, -pmax_ch)), -np.inf, 0.0)
        _add_row(((off_dis + t, 1.0), (off_z + t, pmax_dis)), -np.inf, pmax_dis)
        # 4. Import/export exclusivity via g_imp[t]
        _add_row(((off_imp + t, 1.0), (off_g + t, -big_m_grid)), -np.inf, 0.0)
        _add_row(((off_exp + t, 1.0), (off_g + t, big_m_grid)), -np.inf, big_m_grid)
        # 5. DG commitment bounds: min_dg * u <= p_dg <= max_dg * u
        _add_row(((off_dg + t, 1.0), (off_u + t, -min_dg)), 0.0, np.inf)
        _add_row(((off_dg + t, 1.0), (off_u + t, -max_dg)), -np.inf, 0.0)
        # 6. Upstream parity: mutually exclusive grid vs DG
        if mode == "upstream_parity":
            _add_row(((off_imp + t, 1.0), (off_u + t, big_m_grid)), -np.inf, big_m_grid)
            _add_row(((off_exp + t, 1.0), (off_u + t, big_m_grid)), -np.inf, big_m_grid)
        # 7. Convex PWL tangent lower envelope for q_dg >= dg_a * p_dg^2 (0 when u == 0)
        for x_s in pwl_pts:
            slope = 2.0 * dg_a * float(x_s)
            intercept = dg_a * float(x_s) * float(x_s)
            _add_row(((off_q + t, 1.0), (off_dg + t, -slope), (off_u + t, intercept)), 0.0, np.inf)

    mat = csc_matrix((vals, (rows, cols)), shape=(len(con_lb), n_vars), dtype=np.float64)
    build_s = float(time.perf_counter() - t_wall0)

    # ``threads`` and ``random_seed`` are not first-class SciPy options; SciPy forwards unknown
    # keys to HiGHS verbatim with a RuntimeWarning (verified against SciPy 1.11.4).
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
        t_solve0 = time.perf_counter()
        res = milp(
            c=c_obj,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(mat, np.asarray(con_lb), np.asarray(con_ub)),
            options={
                "time_limit": float(time_limit_s),
                "mip_rel_gap": float(mip_rel_gap),
                "presolve": True,
                "threads": 1,
                "random_seed": 0,
            },
        )
        solve_s = float(time.perf_counter() - t_solve0)
    wall_s = float(time.perf_counter() - t_wall0)
    cpu_s = float(time.process_time() - t_cpu0)

    if res.x is None:
        raise RuntimeError(f"HiGHS single MILP returned no incumbent ({mode}): status={res.status}, msg={res.message}")

    x = res.x
    sol_dict = {
        "soc_end_of_hour": [float(v) for v in x[off_soc + 1 : off_soc + horizon + 1]],
        "batt_charge_kw": [float(v) for v in x[off_ch : off_ch + horizon]],
        "batt_discharge_kw": [float(v) for v in x[off_dis : off_dis + horizon]],
        "from_grid_kw": [float(v) for v in x[off_imp : off_imp + horizon]],
        "to_grid_kw": [float(v) for v in x[off_exp : off_exp + horizon]],
        "dg_output_kw": [float(v) for v in x[off_dg : off_dg + horizon]],
        "curtailment_kw": [float(v) for v in x[off_curt : off_curt + horizon]],
        "dg_commit": [int(round(float(v))) for v in x[off_u : off_u + horizon]],
    }
    audit = verify_single_milp_solution(data, fault_hours_1based, sol_dict, mode=mode)
    # No substitution: a missing dual bound stays missing and fails the gap criterion.
    raw_bound = getattr(res, "mip_dual_bound", None)
    mip_lb = None if raw_bound is None else float(raw_bound)
    pwl_gap = audit["exact_nonlinear_cost_usd"] - float(res.fun)
    gap_pct, certification_status = certified_gap(audit["exact_nonlinear_cost_usd"], mip_lb)
    raw_gap = getattr(res, "mip_gap", None)

    return {
        "solver": f"scipy_highs_milp_{mode}",
        "mode": mode,
        "fault_hours_1based": [int(h) for h in fault_hours_1based],
        "n_vars": n_vars,
        "n_binary_vars": int(np.sum(integrality == 1)),
        "n_constraints": len(con_lb),
        "n_pwl_segments": n_pwl_segments,
        "status": int(res.status),
        "status_name": "OPTIMAL" if int(res.status) == 0 else f"STATUS_{int(res.status)}",
        "milp_objective_usd": float(res.fun),
        "mip_dual_bound_usd": mip_lb,
        "solver_mip_gap_pct": None if raw_gap is None else float(raw_gap) * 100.0,
        "exact_nonlinear_cost_usd": audit["exact_nonlinear_cost_usd"],
        "pwl_approximation_gap_usd": float(pwl_gap),
        "pwl_error_bound_usd": pwl_max_error_bound_usd(data, n_pwl_segments, mode=mode),
        "certified_nonlinear_gap_pct": gap_pct,
        "certification_status": certification_status,
        "max_constraint_violation": audit["max_constraint_violation"],
        "build_time_s": build_s,
        "solve_time_s": solve_s,
        "wall_time_s": wall_s,
        "cpu_time_s": cpu_s,
        **sol_dict,
    }
