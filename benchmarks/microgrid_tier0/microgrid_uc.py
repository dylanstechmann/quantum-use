#!/usr/bin/env python3
"""Coupled Multi-Microgrid Unit-Commitment (MMG-UC) Tier-0 scaling stress test.

Tests whether a physically grounded combinatorial extension of microgrid-mail
(M heterogeneous microgrids over T=24..168 hours sharing a constrained distribution
feeder with islanding windows, DG binary commitment, startup/shutdown costs,
minimum up/down times, ramp limits, BESS exclusivity, and islanded spinning reserve)
creates a classical solver bottleneck for SciPy HiGHS MILP or OR-Tools CP-SAT.

This is the final frozen Tier-0 formulation; the physics and instance generator are
frozen and must not be retuned:

- Generator ranges: per-microgrid load scale ``U(0.75, 1.05)``, renewable scale
  ``U(0.75, 1.20)``, a per-microgrid whole-day shift of ``-1/0/+1`` hours (``np.roll``),
  per-day load factor ``U(0.93, 1.07)``, per-day renewable factor ``U(0.75, 1.15)``,
  and per-hour load jitter ``U(0.97, 1.03)``; profiles are rounded to 0.1 kW so both
  solvers see identical data.
- Feeder cap: ``FEEDER_CAP_LOAD_FRAC = 0.55`` of the peak aggregate load, zero during
  fault hours.
- Islanded spinning reserve: ``SPINNING_RESERVE_FRAC = 0.10`` applied to
  ``max(0, sum_m(load - ren))`` in fault hours. The reserve left-hand side uses DG
  headroom only (``sum_m(dg_max * u - p_dg)``), since BESS output is not committing.
- Inter-microgrid tie flow limit ``tie_limit_kw = 150``; minimum up/down times 3/2 h.
- DG ramp limit ``U(35, 50)`` kW/h; startup/shutdown decisions are modelled with
  ``v``/``w`` binaries and a ``max(dg_min, ramp)`` startup ramp allowance.
- CP-SAT integer scaling: 0.1 kW for powers and 1e-5 USD for the objective, with the
  SOC dynamics multiplied by 90 so ``eta_ch = 0.9`` and ``1 / eta_dis = 10/9`` stay exact.

HiGHS (SciPy ``milp``) and CP-SAT solve the same MILP, with a convex piecewise-linear
tangent lower envelope for the quadratic DG cost; every reported objective is
re-evaluated exactly on the returned schedule by ``verify_mmg_uc_solution``.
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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

__all__ = (
    "MMG_UC_SWEEP_GRID",
    "FEED_IN_TARIFF_RATIO",
    "SPINNING_RESERVE_FRAC",
    "FEEDER_CAP_LOAD_FRAC",
    "MMGUCInstance",
    "generate_mmg_uc_instance",
    "verify_mmg_uc_solution",
    "solve_mmg_uc_highs",
    "solve_mmg_uc_cpsat",
)

# Pre-committed coupled MMG-UC scaling grid: (n_microgrids, horizon_hours, seeds, run_cpsat)
MMG_UC_SWEEP_GRID: tuple[tuple[int, int, tuple[int, ...], bool], ...] = (
    (1, 24, (0, 1, 2), True),
    (4, 24, (0, 1, 2), True),
    (8, 24, (0, 1, 2), True),
    (16, 24, (0, 1, 2), False),
    (8, 72, (0, 1, 2), False),
    (16, 168, (0, 1), False),
    (32, 168, (0, 1), False),
)

FEED_IN_TARIFF_RATIO = 0.90
SPINNING_RESERVE_FRAC = 0.10
FEEDER_CAP_LOAD_FRAC = 0.55
BASE_MMG_SEED = 20261230


@dataclass(frozen=True)
class MMGUCInstance:
    """Deterministic coupled multi-microgrid unit-commitment problem instance."""

    n_microgrids: int
    horizon_hours: int
    seed: int
    load_kw: np.ndarray  # shape (M, T)
    ren_kw: np.ndarray  # shape (M, T)
    price_buy: np.ndarray  # shape (T,) USD/kWh
    price_sell: np.ndarray  # shape (T,) USD/kWh
    fault_mask: np.ndarray  # shape (T,) bool
    feeder_cap_kw: np.ndarray  # shape (T,) kW (0 during fault)
    reserve_req_kw: np.ndarray  # shape (T,) kW (positive during fault)
    es_kwh: np.ndarray  # shape (M,)
    pmax_batt_kw: np.ndarray  # shape (M,)
    eta_ch: float
    eta_dis: float
    soc_min: float
    soc_max: float
    soc_init: np.ndarray  # shape (M,)
    soc_end_min: np.ndarray  # shape (M,)
    dg_a: np.ndarray  # shape (M,)
    dg_b: np.ndarray  # shape (M,)
    dg_c: np.ndarray  # shape (M,)
    dg_min_kw: np.ndarray  # shape (M,)
    dg_max_kw: np.ndarray  # shape (M,)
    dg_su_usd: np.ndarray  # shape (M,)
    dg_sd_usd: np.ndarray  # shape (M,)
    dg_ramp_kw: np.ndarray  # shape (M,)
    min_up_hours: int
    min_down_hours: int
    tie_limit_kw: float


def generate_mmg_uc_instance(
    data: dict[str, Any],
    n_microgrids: int,
    horizon_hours: int,
    seed: int,
) -> MMGUCInstance:
    """Deterministically generate a coupled M-microgrid, T-hour UC instance from frozen public data."""
    if isinstance(n_microgrids, bool) or not isinstance(n_microgrids, int) or n_microgrids < 1:
        raise ValueError(f"n_microgrids must be an int >= 1, got {n_microgrids!r}")
    if (
        isinstance(horizon_hours, bool)
        or not isinstance(horizon_hours, int)
        or horizon_hours < 24
        or horizon_hours > 168
        or horizon_hours % 24 != 0
    ):
        raise ValueError(f"horizon_hours must be a multiple of 24 in [24, 168], got {horizon_hours!r}")

    profiles = data["profiles"]
    base_load = np.asarray(profiles["da_load_kw"], dtype=np.float64)
    base_ren = np.asarray(profiles["da_renewable_kw"], dtype=np.float64)
    prices_168 = np.asarray(profiles["hourly_price_168h_usd_per_kwh"], dtype=np.float64)

    rng = np.random.default_rng(BASE_MMG_SEED + 10_000 * n_microgrids + 100 * horizon_hours + int(seed))
    n_days = horizon_hours // 24

    price_buy = prices_168[:horizon_hours].copy()
    price_sell = FEED_IN_TARIFF_RATIO * price_buy

    load_kw = np.empty((n_microgrids, horizon_hours), dtype=np.float64)
    ren_kw = np.empty((n_microgrids, horizon_hours), dtype=np.float64)
    for m in range(n_microgrids):
        m_load_scale = float(rng.uniform(0.75, 1.05))
        m_ren_scale = float(rng.uniform(0.75, 1.20))
        shift = int(rng.integers(-1, 2))
        rolled_load = np.roll(base_load, shift)
        rolled_ren = np.roll(base_ren, shift)
        for d in range(n_days):
            day_load_fac = float(rng.uniform(0.93, 1.07))
            day_ren_fac = float(rng.uniform(0.75, 1.15))
            h_jitter = rng.uniform(0.97, 1.03, size=24)
            load_kw[m, 24 * d : 24 * (d + 1)] = m_load_scale * day_load_fac * h_jitter * rolled_load
            ren_kw[m, 24 * d : 24 * (d + 1)] = m_ren_scale * day_ren_fac * rolled_ren

    # Round profiles to 0.1 kW so continuous HiGHS and 0.1 kW integer CP-SAT solve the identical data.
    load_kw = np.round(load_kw, 1)
    ren_kw = np.round(ren_kw, 1)

    fault_mask = np.zeros(horizon_hours, dtype=bool)
    for d in range(n_days):
        if d % 2 == 0:
            # 1-based hours 10..13 (0-based 9..12) plus evening peak 18..19 (0-based 17..18)
            fault_mask[24 * d + 9 : 24 * d + 13] = True
            fault_mask[24 * d + 17 : 24 * d + 19] = True
        else:
            # Alternating afternoon/evening 4-hour outage (0-based 14..17)
            fault_mask[24 * d + 14 : 24 * d + 18] = True

    peak_agg_load = float(np.max(np.sum(load_kw, axis=0)))
    feeder_cap_kw = np.where(fault_mask, 0.0, np.round(FEEDER_CAP_LOAD_FRAC * peak_agg_load, 1))

    agg_net_pos = np.maximum(0.0, np.sum(load_kw - ren_kw, axis=0))
    reserve_req_kw = np.where(fault_mask, np.round(SPINNING_RESERVE_FRAC * agg_net_pos, 1), 0.0)

    es_kwh = np.round(rng.uniform(140.0, 200.0, size=n_microgrids), 1)
    pmax_batt_kw = np.round(0.18 * es_kwh, 1)
    soc_init = np.round(rng.uniform(0.40, 0.60, size=n_microgrids), 2)
    soc_end_min = np.full(n_microgrids, 0.20, dtype=np.float64)

    dg_a = np.round(rng.uniform(0.0008, 0.0011, size=n_microgrids), 6)
    dg_b = np.round(rng.uniform(0.019, 0.025, size=n_microgrids), 5)
    dg_c = np.round(rng.uniform(0.95, 1.35, size=n_microgrids), 3)
    dg_min_kw = np.round(rng.uniform(25.0, 35.0, size=n_microgrids), 1)
    # Guarantee strict islanded feasibility + spinning reserve headroom for every microgrid.
    per_m_peak = np.max(load_kw, axis=1)
    dg_max_kw = np.round(np.maximum(110.0, 1.20 * per_m_peak) + rng.uniform(0.0, 15.0, size=n_microgrids), 1)
    dg_su_usd = np.round(rng.uniform(4.5, 8.5, size=n_microgrids), 2)
    dg_sd_usd = np.round(rng.uniform(1.5, 3.0, size=n_microgrids), 2)
    dg_ramp_kw = np.round(np.maximum(dg_min_kw, rng.uniform(35.0, 50.0, size=n_microgrids)), 1)

    return MMGUCInstance(
        n_microgrids=n_microgrids,
        horizon_hours=horizon_hours,
        seed=int(seed),
        load_kw=load_kw,
        ren_kw=ren_kw,
        price_buy=price_buy,
        price_sell=price_sell,
        fault_mask=fault_mask,
        feeder_cap_kw=feeder_cap_kw,
        reserve_req_kw=reserve_req_kw,
        es_kwh=es_kwh,
        pmax_batt_kw=pmax_batt_kw,
        eta_ch=0.9,
        eta_dis=0.9,
        soc_min=0.1,
        soc_max=0.9,
        soc_init=soc_init,
        soc_end_min=soc_end_min,
        dg_a=dg_a,
        dg_b=dg_b,
        dg_c=dg_c,
        dg_min_kw=dg_min_kw,
        dg_max_kw=dg_max_kw,
        dg_su_usd=dg_su_usd,
        dg_sd_usd=dg_sd_usd,
        dg_ramp_kw=dg_ramp_kw,
        min_up_hours=3,
        min_down_hours=2,
        tie_limit_kw=150.0,
    )


def verify_mmg_uc_solution(
    inst: MMGUCInstance,
    sol: dict[str, np.ndarray],
    *,
    tol: float = 1e-4,
) -> dict[str, float]:
    """Independently verify every physical/UC constraint and compute exact nonlinear quadratic cost."""
    M, T = inst.n_microgrids, inst.horizon_hours
    soc = np.asarray(sol["soc"], dtype=np.float64)  # (M, T+1)
    p_ch = np.asarray(sol["p_ch"], dtype=np.float64)
    p_dis = np.asarray(sol["p_dis"], dtype=np.float64)
    p_dg = np.asarray(sol["p_dg"], dtype=np.float64)
    p_curt = np.asarray(sol["p_curt"], dtype=np.float64)
    p_tie_imp = np.asarray(sol["p_tie_imp"], dtype=np.float64)
    p_tie_exp = np.asarray(sol["p_tie_exp"], dtype=np.float64)
    p_grid_imp = np.asarray(sol["p_grid_imp"], dtype=np.float64)  # (T,)
    p_grid_exp = np.asarray(sol["p_grid_exp"], dtype=np.float64)  # (T,)
    u = np.rint(np.asarray(sol["u"], dtype=np.float64)).astype(np.int64)
    v = np.rint(np.asarray(sol["v"], dtype=np.float64)).astype(np.int64)
    w = np.rint(np.asarray(sol["w"], dtype=np.float64)).astype(np.int64)

    max_viol = 0.0
    # 1. Per-microgrid energy balance, SOC dynamics, bounds, exclusivity, UC logic, min up/down, ramps.
    for m in range(M):
        max_viol = max(max_viol, abs(soc[m, 0] - inst.soc_init[m]))
        max_viol = max(max_viol, inst.soc_end_min[m] - soc[m, T])
        for t in range(T):
            bal = (
                inst.ren_kw[m, t] + p_dis[m, t] + p_dg[m, t] + p_tie_imp[m, t]
                - inst.load_kw[m, t] - p_ch[m, t] - p_tie_exp[m, t] - p_curt[m, t]
            )
            max_viol = max(max_viol, abs(bal))
            soc_pred = soc[m, t] + (inst.eta_ch * p_ch[m, t] - p_dis[m, t] / inst.eta_dis) / inst.es_kwh[m]
            max_viol = max(max_viol, abs(soc[m, t + 1] - soc_pred))
            max_viol = max(
                max_viol,
                inst.soc_min - soc[m, t + 1],
                soc[m, t + 1] - inst.soc_max,
                -p_ch[m, t],
                p_ch[m, t] - inst.pmax_batt_kw[m],
                -p_dis[m, t],
                p_dis[m, t] - inst.pmax_batt_kw[m],
                min(p_ch[m, t], p_dis[m, t]),
                -p_curt[m, t],
                -p_tie_imp[m, t],
                p_tie_imp[m, t] - inst.tie_limit_kw,
                -p_tie_exp[m, t],
                p_tie_exp[m, t] - inst.tie_limit_kw,
                -p_dg[m, t],
            )
            if u[m, t] not in (0, 1) or v[m, t] not in (0, 1) or w[m, t] not in (0, 1):
                raise ValueError(f"Non-binary UC variable at m={m}, t={t}")
            if u[m, t] == 1:
                max_viol = max(max_viol, inst.dg_min_kw[m] - p_dg[m, t], p_dg[m, t] - inst.dg_max_kw[m])
            else:
                max_viol = max(max_viol, abs(p_dg[m, t]))
            u_prev = 0 if t == 0 else int(u[m, t - 1])
            if (int(v[m, t]) - int(w[m, t])) != (int(u[m, t]) - u_prev):
                raise ValueError(f"Startup/shutdown mismatch at m={m}, t={t}")
            if int(v[m, t]) + int(w[m, t]) > 1:
                raise ValueError(f"Simultaneous startup and shutdown at m={m}, t={t}")
            # Min up-time
            t0_up = max(0, t - inst.min_up_hours + 1)
            if int(np.sum(v[m, t0_up : t + 1])) > int(u[m, t]):
                raise ValueError(f"Min up-time violation at m={m}, t={t}")
            # Min down-time
            t0_dn = max(0, t - inst.min_down_hours + 1)
            if int(np.sum(w[m, t0_dn : t + 1])) > (1 - int(u[m, t])):
                raise ValueError(f"Min down-time violation at m={m}, t={t}")
            # Ramp limits
            p_prev = 0.0 if t == 0 else float(p_dg[m, t - 1])
            ru_lim = inst.dg_ramp_kw[m] * u_prev + max(inst.dg_min_kw[m], inst.dg_ramp_kw[m]) * int(v[m, t])
            rd_lim = inst.dg_ramp_kw[m] * int(u[m, t]) + max(inst.dg_min_kw[m], inst.dg_ramp_kw[m]) * int(w[m, t])
            max_viol = max(max_viol, (p_dg[m, t] - p_prev) - ru_lim, (p_prev - p_dg[m, t]) - rd_lim)

    # 2. Shared community bus balance, feeder capacity, and islanded spinning reserve.
    for t in range(T):
        bus_bal = (p_grid_imp[t] - p_grid_exp[t]) - float(np.sum(p_tie_imp[:, t] - p_tie_exp[:, t]))
        max_viol = max(
            max_viol,
            abs(bus_bal),
            -p_grid_imp[t],
            p_grid_imp[t] - inst.feeder_cap_kw[t],
            -p_grid_exp[t],
            p_grid_exp[t] - inst.feeder_cap_kw[t],
        )
        if inst.fault_mask[t]:
            spin_avail = float(np.sum(inst.dg_max_kw * u[:, t] - p_dg[:, t]))
            max_viol = max(max_viol, inst.reserve_req_kw[t] - spin_avail)

    if max_viol > tol:
        raise ValueError(f"MMG-UC constraint violation {max_viol:.4e} > {tol:.1e}")

    # Exact nonlinear quadratic objective evaluation.
    exact_cost = float(np.sum(inst.price_buy * p_grid_imp - inst.price_sell * p_grid_exp))
    for m in range(M):
        on = u[m].astype(np.float64)
        exact_cost += float(
            np.sum(
                inst.dg_a[m] * (p_dg[m] ** 2)
                + inst.dg_b[m] * p_dg[m]
                + inst.dg_c[m] * on
                + inst.dg_su_usd[m] * v[m]
                + inst.dg_sd_usd[m] * w[m]
            )
        )

    return {
        "exact_nonlinear_cost_usd": float(exact_cost),
        "max_constraint_violation": float(max_viol),
    }


def solve_mmg_uc_highs(
    inst: MMGUCInstance,
    *,
    time_limit_s: float = 60.0,
    mip_rel_gap: float = 1e-4,
    n_pwl_segments: int = 12,
) -> dict[str, Any]:
    """Solve coupled MMG-UC via sparse SciPy HiGHS MILP (single-threaded)."""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    M, T = inst.n_microgrids, inst.horizon_hours
    MT = M * T
    M_T1 = M * (T + 1)

    # Variable blocks:
    # soc (M*(T+1)), p_ch (MT), p_dis (MT), p_dg (MT), p_curt (MT),
    # p_tie_imp (MT), p_tie_exp (MT), q_dg (MT), u (MT), v (MT), w (MT), z_ch (MT),
    # p_grid_imp (T), p_grid_exp (T)
    off_soc = 0
    off_ch = off_soc + M_T1
    off_dis = off_ch + MT
    off_dg = off_dis + MT
    off_curt = off_dg + MT
    off_timp = off_curt + MT
    off_texp = off_timp + MT
    off_q = off_texp + MT
    off_u = off_q + MT
    off_v = off_u + MT
    off_w = off_v + MT
    off_z = off_w + MT
    off_gimp = off_z + MT
    off_gexp = off_gimp + T
    n_vars = off_gexp + T

    def _s_idx(m: int, t: int) -> int:
        return off_soc + m * (T + 1) + t

    def _mt_idx(base: int, m: int, t: int) -> int:
        return base + m * T + t

    c_obj = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int8)

    for m in range(M):
        s0 = off_soc + m * (T + 1)
        lb[s0 : s0 + T + 1] = inst.soc_min
        ub[s0 : s0 + T + 1] = inst.soc_max
        lb[s0] = ub[s0] = float(inst.soc_init[m])
        lb[s0 + T] = float(inst.soc_end_min[m])

        sl = slice(m * T, (m + 1) * T)
        ub[off_ch + sl.start : off_ch + sl.stop] = float(inst.pmax_batt_kw[m])
        ub[off_dis + sl.start : off_dis + sl.stop] = float(inst.pmax_batt_kw[m])
        ub[off_dg + sl.start : off_dg + sl.stop] = float(inst.dg_max_kw[m])
        ub[off_curt + sl.start : off_curt + sl.stop] = float(inst.dg_max_kw[m] + inst.tie_limit_kw + 150.0)
        ub[off_timp + sl.start : off_timp + sl.stop] = inst.tie_limit_kw
        ub[off_texp + sl.start : off_texp + sl.stop] = inst.tie_limit_kw
        ub[off_q + sl.start : off_q + sl.stop] = float(inst.dg_a[m] * inst.dg_max_kw[m] ** 2 + 1.0)

        c_obj[off_dg + sl.start : off_dg + sl.stop] = float(inst.dg_b[m])
        c_obj[off_q + sl.start : off_q + sl.stop] = 1.0
        c_obj[off_u + sl.start : off_u + sl.stop] = float(inst.dg_c[m])
        c_obj[off_v + sl.start : off_v + sl.stop] = float(inst.dg_su_usd[m])
        c_obj[off_w + sl.start : off_w + sl.stop] = float(inst.dg_sd_usd[m])

    for off_bin in (off_u, off_v, off_w, off_z):
        ub[off_bin : off_bin + MT] = 1.0
        integrality[off_bin : off_bin + MT] = 1

    ub[off_gimp : off_gimp + T] = inst.feeder_cap_kw
    ub[off_gexp : off_gexp + T] = inst.feeder_cap_kw
    c_obj[off_gimp : off_gimp + T] = inst.price_buy
    c_obj[off_gexp : off_gexp + T] = -inst.price_sell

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

    for m in range(M):
        es_m = float(inst.es_kwh[m])
        pmax_b = float(inst.pmax_batt_kw[m])
        dg_min = float(inst.dg_min_kw[m])
        dg_max = float(inst.dg_max_kw[m])
        dg_a = float(inst.dg_a[m])
        ramp = float(inst.dg_ramp_kw[m])
        su_ramp = max(dg_min, ramp)
        pwl_pts = np.linspace(dg_min, dg_max, n_pwl_segments + 1)

        for t in range(T):
            i_ch = _mt_idx(off_ch, m, t)
            i_dis = _mt_idx(off_dis, m, t)
            i_dg = _mt_idx(off_dg, m, t)
            i_curt = _mt_idx(off_curt, m, t)
            i_timp = _mt_idx(off_timp, m, t)
            i_texp = _mt_idx(off_texp, m, t)
            i_q = _mt_idx(off_q, m, t)
            i_u = _mt_idx(off_u, m, t)
            i_v = _mt_idx(off_v, m, t)
            i_w = _mt_idx(off_w, m, t)
            i_z = _mt_idx(off_z, m, t)

            # Power balance
            net_load = float(inst.load_kw[m, t] - inst.ren_kw[m, t])
            _add_row(
                ((i_dis, 1.0), (i_dg, 1.0), (i_timp, 1.0), (i_ch, -1.0), (i_texp, -1.0), (i_curt, -1.0)),
                net_load,
                net_load,
            )
            # SOC dynamics
            _add_row(
                ((_s_idx(m, t + 1), es_m), (_s_idx(m, t), -es_m), (i_ch, -inst.eta_ch), (i_dis, 1.0 / inst.eta_dis)),
                0.0,
                0.0,
            )
            # Charge/discharge exclusivity
            _add_row(((i_ch, 1.0), (i_z, -pmax_b)), -np.inf, 0.0)
            _add_row(((i_dis, 1.0), (i_z, pmax_b)), -np.inf, pmax_b)
            # DG output bounds
            _add_row(((i_dg, 1.0), (i_u, -dg_min)), 0.0, np.inf)
            _add_row(((i_dg, 1.0), (i_u, -dg_max)), -np.inf, 0.0)
            # Startup/shutdown transition logic (initial u_{-1} = 0)
            if t == 0:
                _add_row(((i_v, 1.0), (i_w, -1.0), (i_u, -1.0)), 0.0, 0.0)
            else:
                _add_row(((i_v, 1.0), (i_w, -1.0), (i_u, -1.0), (_mt_idx(off_u, m, t - 1), 1.0)), 0.0, 0.0)
            _add_row(((i_v, 1.0), (i_w, 1.0)), -np.inf, 1.0)
            # Min up-time: sum_{tau=t-UT+1}^t v_{m,tau} <= u_{m,t}
            t0_up = max(0, t - inst.min_up_hours + 1)
            up_entries = [(_mt_idx(off_v, m, tau), 1.0) for tau in range(t0_up, t + 1)]
            up_entries.append((i_u, -1.0))
            _add_row(up_entries, -np.inf, 0.0)
            # Min down-time: sum_{tau=t-DT+1}^t w_{m,tau} + u_{m,t} <= 1
            t0_dn = max(0, t - inst.min_down_hours + 1)
            dn_entries = [(_mt_idx(off_w, m, tau), 1.0) for tau in range(t0_dn, t + 1)]
            dn_entries.append((i_u, 1.0))
            _add_row(dn_entries, -np.inf, 1.0)
            # Ramp-up and ramp-down constraints
            if t == 0:
                _add_row(((i_dg, 1.0), (i_v, -su_ramp)), -np.inf, 0.0)
            else:
                i_dg_prev = _mt_idx(off_dg, m, t - 1)
                i_u_prev = _mt_idx(off_u, m, t - 1)
                _add_row(((i_dg, 1.0), (i_dg_prev, -1.0), (i_u_prev, -ramp), (i_v, -su_ramp)), -np.inf, 0.0)
                _add_row(((i_dg_prev, 1.0), (i_dg, -1.0), (i_u, -ramp), (i_w, -su_ramp)), -np.inf, 0.0)
            # Convex PWL tangent cuts for q_dg >= dg_a * p_dg^2
            for x_s in pwl_pts:
                slope = 2.0 * dg_a * float(x_s)
                intercept = dg_a * float(x_s) * float(x_s)
                _add_row(((i_q, 1.0), (i_dg, -slope), (i_u, intercept)), 0.0, np.inf)

    # System-wide coupling constraints across all M microgrids per hour.
    for t in range(T):
        bus_entries: list[tuple[int, float]] = [(off_gimp + t, 1.0), (off_gexp + t, -1.0)]
        for m in range(M):
            bus_entries.append((_mt_idx(off_timp, m, t), -1.0))
            bus_entries.append((_mt_idx(off_texp, m, t), 1.0))
        _add_row(bus_entries, 0.0, 0.0)

        if inst.fault_mask[t]:
            res_entries: list[tuple[int, float]] = []
            for m in range(M):
                res_entries.append((_mt_idx(off_u, m, t), float(inst.dg_max_kw[m])))
                res_entries.append((_mt_idx(off_dg, m, t), -1.0))
            _add_row(res_entries, float(inst.reserve_req_kw[t]), np.inf)

    mat = csc_matrix((vals, (rows, cols)), shape=(len(con_lb), n_vars), dtype=np.float64)
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(mat, np.asarray(con_lb), np.asarray(con_ub)),
        options={"time_limit": float(time_limit_s), "mip_rel_gap": float(mip_rel_gap), "presolve": True},
    )
    wall_s = float(time.perf_counter() - t_wall0)
    cpu_s = float(time.process_time() - t_cpu0)

    if res.x is None:
        raise RuntimeError(f"HiGHS MMG-UC returned no primal solution: status={res.status}, msg={res.message}")

    x = res.x
    sol_arrays = {
        "soc": x[off_soc : off_soc + M_T1].reshape(M, T + 1),
        "p_ch": x[off_ch : off_ch + MT].reshape(M, T),
        "p_dis": x[off_dis : off_dis + MT].reshape(M, T),
        "p_dg": x[off_dg : off_dg + MT].reshape(M, T),
        "p_curt": x[off_curt : off_curt + MT].reshape(M, T),
        "p_tie_imp": x[off_timp : off_timp + MT].reshape(M, T),
        "p_tie_exp": x[off_texp : off_texp + MT].reshape(M, T),
        "u": x[off_u : off_u + MT].reshape(M, T),
        "v": x[off_v : off_v + MT].reshape(M, T),
        "w": x[off_w : off_w + MT].reshape(M, T),
        "p_grid_imp": x[off_gimp : off_gimp + T],
        "p_grid_exp": x[off_gexp : off_gexp + T],
    }
    audit = verify_mmg_uc_solution(inst, sol_arrays)
    mip_obj = float(res.fun)
    mip_lb = float(getattr(res, "mip_dual_bound", mip_obj))
    mip_gap = float(getattr(res, "mip_gap", max(0.0, mip_obj - mip_lb) / max(1.0, abs(mip_obj))))
    exact_rel_gap = max(0.0, audit["exact_nonlinear_cost_usd"] - mip_lb) / max(1.0, abs(audit["exact_nonlinear_cost_usd"]))

    return {
        "solver": "scipy_highs_milp",
        "n_microgrids": M,
        "horizon_hours": T,
        "seed": inst.seed,
        "n_vars": n_vars,
        "n_binary_vars": int(np.sum(integrality == 1)),
        "n_constraints": len(con_lb),
        "status": int(res.status),
        "optimal": bool(res.success),
        "milp_objective_usd": mip_obj,
        "mip_dual_bound_usd": mip_lb,
        "mip_rel_gap_pct": float(mip_gap * 100.0),
        "exact_nonlinear_cost_usd": audit["exact_nonlinear_cost_usd"],
        "certified_nonlinear_gap_pct": float(exact_rel_gap * 100.0),
        "max_constraint_violation": audit["max_constraint_violation"],
        "wall_time_s": wall_s,
        "cpu_time_s": cpu_s,
    }


def solve_mmg_uc_cpsat(
    inst: MMGUCInstance,
    *,
    time_limit_s: float = 60.0,
    n_pwl_segments: int = 12,
) -> dict[str, Any]:
    """Integer-scaled (0.1 kW, 1e-5 USD) OR-Tools CP-SAT cross-check for coupled MMG-UC."""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    M, T = inst.n_microgrids, inst.horizon_hours
    scale_kw = 10  # 0.1 kW units
    scale_usd = 100_000  # 1e-5 USD objective units (< 0.05% tariff rounding error)
    # Multiply SOC dynamics by 90 * scale_kw so eta_ch=0.9 (81/90) and 1/eta_dis=10/9 (100/90) are exact ints.
    eta_ch_num = 81  # 0.9 * 90
    eta_dis_inv_num = 100  # (1 / 0.9) * 90
    soc_denom = 90

    model = cp_model.CpModel()

    soc_v: list[list[cp_model.IntVar]] = []
    p_ch_v: list[list[cp_model.IntVar]] = []
    p_dis_v: list[list[cp_model.IntVar]] = []
    p_dg_v: list[list[cp_model.IntVar]] = []
    p_curt_v: list[list[cp_model.IntVar]] = []
    p_timp_v: list[list[cp_model.IntVar]] = []
    p_texp_v: list[list[cp_model.IntVar]] = []
    q_dg_v: list[list[cp_model.IntVar]] = []
    u_v: list[list[cp_model.IntVar]] = []
    v_v: list[list[cp_model.IntVar]] = []
    w_v: list[list[cp_model.IntVar]] = []
    z_v: list[list[cp_model.IntVar]] = []

    obj_terms: list[Any] = []

    p_gimp_v = [
        model.new_int_var(0, int(round(inst.feeder_cap_kw[t] * scale_kw)), f"gimp_{t}") for t in range(T)
    ]
    p_gexp_v = [
        model.new_int_var(0, int(round(inst.feeder_cap_kw[t] * scale_kw)), f"gexp_{t}") for t in range(T)
    ]
    for t in range(T):
        c_buy = int(round(float(inst.price_buy[t]) * scale_usd / scale_kw))
        c_sell = int(round(float(inst.price_sell[t]) * scale_usd / scale_kw))
        obj_terms.append(c_buy * p_gimp_v[t])
        obj_terms.append(-c_sell * p_gexp_v[t])

    tie_max = int(round(inst.tie_limit_kw * scale_kw))

    for m in range(M):
        # Stored battery energy variable e_m_t in units of (1 / (90 * 10)) kWh = 1/900 kWh.
        es_units = int(round(float(inst.es_kwh[m]) * scale_kw * soc_denom))
        e_min = int(math.ceil(inst.soc_min * es_units - 1e-9))
        e_max = int(math.floor(inst.soc_max * es_units + 1e-9))
        e_init = int(round(float(inst.soc_init[m]) * es_units))
        e_end_min = int(math.ceil(float(inst.soc_end_min[m]) * es_units - 1e-9))

        pmax_b = int(round(float(inst.pmax_batt_kw[m]) * scale_kw))
        dg_min = int(round(float(inst.dg_min_kw[m]) * scale_kw))
        dg_max = int(round(float(inst.dg_max_kw[m]) * scale_kw))
        ramp = int(round(float(inst.dg_ramp_kw[m]) * scale_kw))
        su_ramp = max(dg_min, ramp)
        curt_max = dg_max + tie_max + 1500
        q_max = int(math.ceil((float(inst.dg_a[m]) * float(inst.dg_max_kw[m]) ** 2 + 1.0) * scale_usd))

        s_row = [model.new_int_var(e_init, e_init, f"e_{m}_0")]
        for t in range(1, T):
            s_row.append(model.new_int_var(e_min, e_max, f"e_{m}_{t}"))
        s_row.append(model.new_int_var(e_end_min, e_max, f"e_{m}_{T}"))
        soc_v.append(s_row)

        ch_row, dis_row, dg_row, curt_row = [], [], [], []
        timp_row, texp_row, q_row = [], [], []
        u_row, v_row, w_row, z_row = [], [], [], []

        pwl_pts = np.linspace(float(inst.dg_min_kw[m]), float(inst.dg_max_kw[m]), n_pwl_segments + 1)
        dg_a = float(inst.dg_a[m])
        c_b = int(round(float(inst.dg_b[m]) * scale_usd / scale_kw))
        c_c = int(round(float(inst.dg_c[m]) * scale_usd))
        c_su = int(round(float(inst.dg_su_usd[m]) * scale_usd))
        c_sd = int(round(float(inst.dg_sd_usd[m]) * scale_usd))

        for t in range(T):
            ch = model.new_int_var(0, pmax_b, f"ch_{m}_{t}")
            dis = model.new_int_var(0, pmax_b, f"dis_{m}_{t}")
            dg = model.new_int_var(0, dg_max, f"dg_{m}_{t}")
            curt = model.new_int_var(0, curt_max, f"curt_{m}_{t}")
            timp = model.new_int_var(0, tie_max, f"timp_{m}_{t}")
            texp = model.new_int_var(0, tie_max, f"texp_{m}_{t}")
            q = model.new_int_var(0, q_max, f"q_{m}_{t}")
            u = model.new_bool_var(f"u_{m}_{t}")
            v = model.new_bool_var(f"v_{m}_{t}")
            w = model.new_bool_var(f"w_{m}_{t}")
            z = model.new_bool_var(f"z_{m}_{t}")

            ch_row.append(ch)
            dis_row.append(dis)
            dg_row.append(dg)
            curt_row.append(curt)
            timp_row.append(timp)
            texp_row.append(texp)
            q_row.append(q)
            u_row.append(u)
            v_row.append(v)
            w_row.append(w)
            z_row.append(z)

            net_load_i = int(round((float(inst.load_kw[m, t]) - float(inst.ren_kw[m, t])) * scale_kw))
            model.add(dis + dg + timp - ch - texp - curt == net_load_i)
            model.add(s_row[t + 1] - s_row[t] == eta_ch_num * ch - eta_dis_inv_num * dis)
            model.add(ch <= pmax_b * z)
            model.add(dis <= pmax_b * (1 - z))
            model.add(dg >= dg_min * u)
            model.add(dg <= dg_max * u)
            if t == 0:
                model.add(v - w == u)
                model.add(dg <= su_ramp * v)
            else:
                model.add(v - w == u - u_row[t - 1])
                model.add(dg - dg_row[t - 1] <= ramp * u_row[t - 1] + su_ramp * v)
                model.add(dg_row[t - 1] - dg <= ramp * u + su_ramp * w)
            model.add(v + w <= 1)

            t0_up = max(0, t - inst.min_up_hours + 1)
            model.add(sum(v_row[t0_up : t + 1]) <= u)
            t0_dn = max(0, t - inst.min_down_hours + 1)
            model.add(sum(w_row[t0_dn : t + 1]) <= 1 - u)

            for x_s in pwl_pts:
                # q_millidollars >= (2*a*x_s * 1000 / 10) * dg_tenths - (a*x_s^2 * 1000) * u
                # Scale by 10 to preserve sub-millidollar slope precision.
                slope_10 = int(round(2.0 * dg_a * float(x_s) * scale_usd))
                inter_10 = int(round(dg_a * float(x_s) * float(x_s) * scale_usd * 10))
                model.add(10 * q >= slope_10 * dg - inter_10 * u)

            obj_terms.extend((c_b * dg, q, c_c * u, c_su * v, c_sd * w))

        p_ch_v.append(ch_row)
        p_dis_v.append(dis_row)
        p_dg_v.append(dg_row)
        p_curt_v.append(curt_row)
        p_timp_v.append(timp_row)
        p_texp_v.append(texp_row)
        q_dg_v.append(q_row)
        u_v.append(u_row)
        v_v.append(v_row)
        w_v.append(w_row)
        z_v.append(z_row)

    for t in range(T):
        model.add(p_gimp_v[t] - p_gexp_v[t] == sum(p_timp_v[m][t] - p_texp_v[m][t] for m in range(M)))
        if inst.fault_mask[t]:
            req_i = int(math.ceil(float(inst.reserve_req_kw[t]) * scale_kw - 1e-9))
            model.add(
                sum(int(round(float(inst.dg_max_kw[m]) * scale_kw)) * u_v[m][t] - p_dg_v[m][t] for m in range(M))
                >= req_i
            )

    model.minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    # Proven deterministic configuration: one worker starves the search and returns UNKNOWN
    # on M >= 4, so use 8 workers with interleaved search (repeatable across runs) and a
    # 1e-4 relative gap limit that already certifies the 0.5% gate target.
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = 8
    solver.parameters.interleave_search = True
    solver.parameters.random_seed = 42
    solver.parameters.relative_gap_limit = 1e-4

    status = solver.solve(model)
    wall_s = float(time.perf_counter() - t_wall0)
    cpu_s = float(time.process_time() - t_cpu0)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if status == cp_model.UNKNOWN:
            # No incumbent: keep the sweep alive and report a non-solved record instead of raising.
            best_bound_usd: float | None = None
            try:
                candidate_bound = float(solver.best_objective_bound) / scale_usd
            except (AttributeError, RuntimeError, ValueError):
                candidate_bound = math.nan
            if math.isfinite(candidate_bound):
                best_bound_usd = candidate_bound
            return {
                "solver": "ortools_cpsat",
                "n_microgrids": M,
                "horizon_hours": T,
                "seed": inst.seed,
                "status": solver.status_name(status),
                "optimal": False,
                "scaled_objective_usd": None,
                "best_bound_usd": best_bound_usd,
                "mip_rel_gap_pct": None,
                "exact_nonlinear_cost_usd": None,
                "max_constraint_violation": None,
                "wall_time_s": wall_s,
                "cpu_time_s": cpu_s,
                "num_branches": int(solver.num_branches),
                "num_conflicts": int(solver.num_conflicts),
            }
        raise RuntimeError(f"CP-SAT MMG-UC failed: status={solver.status_name(status)}")

    soc_arr = np.empty((M, T + 1), dtype=np.float64)
    p_ch_arr = np.empty((M, T), dtype=np.float64)
    p_dis_arr = np.empty((M, T), dtype=np.float64)
    p_dg_arr = np.empty((M, T), dtype=np.float64)
    p_curt_arr = np.empty((M, T), dtype=np.float64)
    p_timp_arr = np.empty((M, T), dtype=np.float64)
    p_texp_arr = np.empty((M, T), dtype=np.float64)
    u_arr = np.empty((M, T), dtype=np.float64)
    v_arr = np.empty((M, T), dtype=np.float64)
    w_arr = np.empty((M, T), dtype=np.float64)

    for m in range(M):
        es_units = float(round(float(inst.es_kwh[m]) * scale_kw * soc_denom))
        for t in range(T + 1):
            soc_arr[m, t] = solver.value(soc_v[m][t]) / es_units
        for t in range(T):
            p_ch_arr[m, t] = solver.value(p_ch_v[m][t]) / scale_kw
            p_dis_arr[m, t] = solver.value(p_dis_v[m][t]) / scale_kw
            p_dg_arr[m, t] = solver.value(p_dg_v[m][t]) / scale_kw
            p_curt_arr[m, t] = solver.value(p_curt_v[m][t]) / scale_kw
            p_timp_arr[m, t] = solver.value(p_timp_v[m][t]) / scale_kw
            p_texp_arr[m, t] = solver.value(p_texp_v[m][t]) / scale_kw
            u_arr[m, t] = float(solver.value(u_v[m][t]))
            v_arr[m, t] = float(solver.value(v_v[m][t]))
            w_arr[m, t] = float(solver.value(w_v[m][t]))

    sol_arrays = {
        "soc": soc_arr,
        "p_ch": p_ch_arr,
        "p_dis": p_dis_arr,
        "p_dg": p_dg_arr,
        "p_curt": p_curt_arr,
        "p_tie_imp": p_timp_arr,
        "p_tie_exp": p_texp_arr,
        "u": u_arr,
        "v": v_arr,
        "w": w_arr,
        "p_grid_imp": np.array([solver.value(p_gimp_v[t]) / scale_kw for t in range(T)], dtype=np.float64),
        "p_grid_exp": np.array([solver.value(p_gexp_v[t]) / scale_kw for t in range(T)], dtype=np.float64),
    }
    audit = verify_mmg_uc_solution(inst, sol_arrays, tol=1e-3)
    obj_usd = float(solver.objective_value) / scale_usd
    bound_usd = float(solver.best_objective_bound) / scale_usd
    gap_pct = max(0.0, obj_usd - bound_usd) / max(1.0, abs(obj_usd)) * 100.0

    return {
        "solver": "ortools_cpsat",
        "n_microgrids": M,
        "horizon_hours": T,
        "seed": inst.seed,
        "status": solver.status_name(status),
        "optimal": bool(status == cp_model.OPTIMAL),
        "scaled_objective_usd": obj_usd,
        "best_bound_usd": bound_usd,
        "mip_rel_gap_pct": float(gap_pct),
        "exact_nonlinear_cost_usd": audit["exact_nonlinear_cost_usd"],
        "max_constraint_violation": audit["max_constraint_violation"],
        "wall_time_s": wall_s,
        "cpu_time_s": cpu_s,
    }
