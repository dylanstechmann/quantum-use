#!/usr/bin/env python3
"""Coupled Multi-Microgrid Unit-Commitment (MMG-UC) Tier-0 scaling stress test.

Tests whether a physically grounded combinatorial extension of microgrid-mail
(M heterogeneous microgrids over T=24..168 hours sharing a constrained distribution
feeder with islanding windows, DG binary commitment, startup/shutdown costs,
minimum up/down times, ramp limits, BESS exclusivity, and islanded spinning reserve)
creates a classical solver bottleneck for SciPy HiGHS MILP or OR-Tools CP-SAT.

Approved formulation (restored; owner-selected "Restore approved protocol")
----------------------------------------------------------------------------
Generator ranges (per microgrid, all drawn once per instance and seed):

- load scale ``U(0.80, 1.25)``,
- renewable (PV/wind) scale ``U(0.75, 1.25)``,
- BESS usable capacity ``U(120, 200)`` kWh,
- DG minimum output ``U(25, 35)`` kW and maximum output ``U(85, 115)`` kW,
- DG startup cost ``U(4.0, 8.0)`` USD and shutdown cost ``U(1.5, 3.0)`` USD,
- DG ramp limit fixed at ``35`` kW/h, minimum up-time ``3`` h, minimum down-time ``2`` h.

Constraints:

- Shared feeder thermal capacity ``|sum_m (p_imp_{m,t} - p_exp_{m,t})| <= F_cap(t)`` with
  ``F_cap(t) = 0`` during islanding (fault) hours and ``F_cap(t) = 0.55 * sum_m peak_net_load_m``
  during peak hours.
- Islanded spinning reserve during fault hours:
  ``sum_m (dg_max_m * u_{m,t} - p_dg_{m,t}) + sum_m p_dis_avail_{m,t} >= 0.15 * sum_m load_{m,t}``,
  i.e. DG headroom plus available battery discharge power against 15% of gross load. The
  requirement is rounded up (``ceil``) to the 0.1 kW power grid so continuous HiGHS, integer
  CP-SAT and the verifier apply the same conservative value. The additional battery headroom is
  ``p_dis_avail_{m,t} = min(max(0, pmax_batt_m - p_dis_{m,t}),
  max(0, (soc_{m,t} - soc_min) * es_m * eta_dis - p_dis_{m,t}))``: it subtracts the concurrent
  discharge already used in that hour from both the power rating and the energy stored above
  ``soc_min`` for one hour, so the reserve plus concurrent discharge can never exceed the stored
  energy. It is linearized in the MILP as an auxiliary variable bounded above by both terms, so
  the model can never overstate availability or double-count discharge already serving load.

Pre-committed definitions where the plan sketch is ambiguous (choose + document)
-------------------------------------------------------------------------------
- **Peak hours (``PEAK_HOUR_NET_LOAD_FRAC = 0.80``, per day).** Let
  ``N_t = sum_m max(0, load_{m,t} - ren_{m,t})`` be the aggregate positive net load. A
  grid-connected hour of day ``d`` is a *peak hour* iff ``N_t >= 0.80 * max_{t in day d, not in
  fault} N_t``. The threshold is per calendar day, so every non-fault day of a multi-day horizon
  has at least one peak hour (the day's own aggregate net-load maximum), which a horizon-wide
  threshold would not guarantee at ``T = 72``/``168``. The rule is scale-free and deterministic
  for every ``M``/``T``/seed.
- **Feeder capacity is peak-and-islanding constrained.** ``F_cap(t) = 0`` in fault hours and
  ``0.55 * sum_m peak_net_load_m`` in peak hours, exactly as the plan specifies, where
  ``peak_net_load_m = max_{t not in fault} max(0, load_{m,t} - ren_{m,t})`` is the per-microgrid
  peak positive net load and ``sum_m peak_net_load_m`` is the plan's denominator. All other
  (non-peak, grid-connected) hours carry the design thermal rating
  ``FEEDER_CAP_OFFPEAK_FRAC * sum_m peak_net_load_m`` with ``FEEDER_CAP_OFFPEAK_FRAC = 1.0``,
  which is >= any aggregate net import, so it never binds on net flow and only caps gross
  import / battery charging above the design rating. In other words the approved 0.55 squeeze is
  applied *only* to peak hours (never relaxed), and there is no additional unapproved off-peak
  tightening.
- **Certified gap.** ``certified_gap_pct = 100 * max(0, exact_cost - best_bound) / |exact_cost|``,
  where ``exact_cost`` is the exact nonlinear (quadratic DG fuel + startup/shutdown + grid
  energy) cost re-evaluated on the returned schedule and ``best_bound`` is the solver's dual /
  best bound for the piecewise-linear MILP. Because the tangent envelope underestimates the
  quadratic, the MILP optimum and its dual bound are both valid lower bounds of the exact
  nonlinear optimum, so the certified gap remains a valid (conservative) bound.

Disclosed implementation additions (kept because they are plan-compatible)
-------------------------------------------------------------------------
- ``FEED_IN_TARIFF_RATIO = 0.90`` of the import price for exports. The plan's
  ``|sum_m (p_imp - p_exp)|`` feeder constraint presumes exports exist; a below-retail feed-in
  tariff keeps export from being an arbitrage source.
- ``TIE_LIMIT_KW = 150`` per-microgrid tie flow limit, a physical interconnection rating that is
  subordinate to the system-level feeder cap.
- Renewable curtailment variable ``p_curt >= 0`` (bounded by renewable output plus DG capacity
  plus the tie limit) so islanded surplus hours stay feasible, as in the single-microgrid model.
- Per-day load factor ``U(0.93, 1.07)``, per-day renewable factor ``U(0.75, 1.15)``, per-hour load
  jitter ``U(0.97, 1.03)`` and a per-microgrid whole-day ``-1/0/+1`` hour ``np.roll`` shift keep
  multi-day horizons heterogeneous instead of repeating day 1. Profiles are rounded to 0.1 kW so
  continuous HiGHS and 0.1 kW integer CP-SAT see identical data.
- Battery power rating ``pmax_batt = 0.18 * es`` (the frozen upstream ratio of 30 kW to 166.7 kWh)
  and terminal SOC ``>= 0.20`` with initial SOC ``U(0.40, 0.60)``.
- Islanding windows: on even day indices the 0-based hours ``9..12`` (midday) and ``17..18``
  (evening peak), on odd day indices the 0-based hours ``14..17`` (afternoon/evening).
- Piecewise-linear DG cost uses tangent (supporting-hyperplane) cuts over
  ``[dg_min_m, dg_max_m]``. With ``a = dg_a`` and segment width ``h = (dg_max - dg_min) / S``, the
  worst-case underestimate of ``a * p^2`` per generator-hour is exactly ``a * h**2 / 4``, attained
  midway between two adjacent cut points where each tangent is ``a * (h/2)**2`` below the curve.
  The measured gap is re-evaluated exactly on the returned schedule and reported alongside this
  analytic bound.

HiGHS (SciPy ``milp``) and CP-SAT solve the same MILP. Solver settings follow the approved
protocol: HiGHS ``mip_rel_gap = 1e-4``, ``presolve = True``, 60 s limit, ``threads = 1`` and a
fixed ``random_seed`` (passed to HiGHS verbatim through SciPy, which supports only ``disp``,
``presolve``, ``time_limit``, ``node_limit`` and ``mip_rel_gap`` and forwards other keys with a
``RuntimeWarning``); CP-SAT with one search worker (no interleaving), a fixed seed, 0.1 kW power
resolution and ``relative_gap_limit = 1e-4``.

CP-SAT objective unit (declared honestly): the plan asks for a ``$0.001`` cost resolution.
Millidollar coefficients would quantize each 0.056-0.093 USD/kWh tariff coefficient -- worth only
5-10 md per 0.1 kWh decision unit -- to an integer, a rounding error of up to 0.5 md, i.e. **up to
10% per coefficient**. That would swamp the 0.50% gate and could also push the model's bound off
the exact optimum, so the objective is instead solved in ``CPSAT_OBJECTIVE_UNIT_USD = 1e-9`` USD,
the coarsest unit that keeps every coefficient exact given the frozen price precision (7 decimals,
plus one more from the 0.90 feed-in tariff). Every CP-SAT record and the receipt config declare
the unit actually used (``objective_unit_usd``), the approved unit
(``approved_cost_unit_usd``) and the reason (``objective_unit_note``), so nothing is claimed at
``1e-3`` while solving finer. ``cpsat_tariff_quantization`` reports the resulting coefficient
rounding for both units.

Certification fails closed: ``certified_nonlinear_gap_pct`` is ``None`` (and the gap criterion
fails) when the solver returns no incumbent, no usable dual / best bound, or a bound that exceeds
the exact nonlinear incumbent cost beyond a ``1e-9`` relative tolerance. The incumbent objective is
never substituted for a missing bound and the gap is never silently clamped to zero; a
``certification_status`` string records which case applied.

Every solver returns a structured record. Non-incumbent outcomes (``TIME_LIMIT``/``UNKNOWN``/
``INFEASIBLE``) carry explicit ``None`` gap fields, ``has_incumbent = False`` and
``certified_nonlinear_gap_pct = None`` so they can never be mistaken for a passing run.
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
from dataclasses import dataclass
from typing import Any

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

__all__ = (
    "MMG_UC_SWEEP_GRID",
    "MMG_PWL_SEGMENTS",
    "FEED_IN_TARIFF_RATIO",
    "TIE_LIMIT_KW",
    "SPINNING_RESERVE_FRAC",
    "FEEDER_CAP_LOAD_FRAC",
    "FEEDER_CAP_OFFPEAK_FRAC",
    "PEAK_HOUR_NET_LOAD_FRAC",
    "LOAD_SCALE_RANGE",
    "REN_SCALE_RANGE",
    "BESS_KWH_RANGE",
    "DG_MIN_KW_RANGE",
    "DG_MAX_KW_RANGE",
    "DG_STARTUP_USD_RANGE",
    "DG_SHUTDOWN_USD_RANGE",
    "DG_RAMP_KW",
    "MIN_UP_HOURS",
    "MIN_DOWN_HOURS",
    "CPSAT_POWER_UNIT_KW",
    "CPSAT_OBJECTIVE_UNIT_USD",
    "CPSAT_APPROVED_COST_UNIT_USD",
    "CPSAT_NUM_SEARCH_WORKERS",
    "CPSAT_RANDOM_SEED",
    "CPSAT_RELATIVE_GAP_LIMIT",
    "PWL_SEGMENT_RANGE",
    "MMGUCInstance",
    "generate_mmg_uc_instance",
    "pwl_max_error_usd_per_hour",
    "pwl_max_error_bound_usd",
    "battery_discharge_availability_kw",
    "certified_gap",
    "cpsat_tariff_quantization",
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

# Approved generator ranges and dispatch physics.
LOAD_SCALE_RANGE = (0.80, 1.25)
REN_SCALE_RANGE = (0.75, 1.25)
BESS_KWH_RANGE = (120.0, 200.0)
BESS_POWER_FRAC = 0.18
DG_MIN_KW_RANGE = (25.0, 35.0)
DG_MAX_KW_RANGE = (85.0, 115.0)
DG_STARTUP_USD_RANGE = (4.0, 8.0)
DG_SHUTDOWN_USD_RANGE = (1.5, 3.0)
DG_RAMP_KW = 35.0
MIN_UP_HOURS = 3
MIN_DOWN_HOURS = 2
SOC_INIT_RANGE = (0.40, 0.60)
SOC_END_MIN = 0.20

# Shared feeder / reserve protocol.
SPINNING_RESERVE_FRAC = 0.15
FEEDER_CAP_LOAD_FRAC = 0.55
FEEDER_CAP_OFFPEAK_FRAC = 1.0
PEAK_HOUR_NET_LOAD_FRAC = 0.80
FEED_IN_TARIFF_RATIO = 0.90
TIE_LIMIT_KW = 150.0

# Approved piecewise-linear segment count (the plan names 24 for the single microgrid and does
# not permit a coarser envelope for the coupled model).
MMG_PWL_SEGMENTS = 24
PWL_SEGMENT_RANGE = (4, 240)

# Approved CP-SAT integer scaling: 0.1 kW powers, one search worker, fixed seed.
CPSAT_POWER_UNIT_KW = 0.1
# The plan asks for a $0.001 (millidollar) cost resolution. In millidollars each 0.056-0.093
# USD/kWh tariff coefficient is worth only 5-10 md per 0.1 kWh decision unit and must round to an
# integer, a rounding error of up to 0.5 md, i.e. up to 10% per coefficient -- which would swamp
# the 0.50% certification target before any search error and would also let a rounded model bound
# drift above the exact optimum. The objective therefore uses the finest unit the frozen price
# data needs to stay exact: prices carry 7 decimals and the 0.90 feed-in tariff adds an eighth, so
# 0.1 kWh at 1e-8 USD/kWh is 1e-9 USD. Every tariff and cost coefficient is then an exact integer
# and the declared unit in each record / the receipt config is the unit actually solved.
CPSAT_OBJECTIVE_UNIT_USD = 1e-9
CPSAT_APPROVED_COST_UNIT_USD = 1e-3
CPSAT_NUM_SEARCH_WORKERS = 1
CPSAT_RANDOM_SEED = 42
CPSAT_RELATIVE_GAP_LIMIT = 1e-4
CPSAT_OBJECTIVE_UNIT_NOTE = (
    "CP-SAT solves in 1e-9 USD objective units, not the approved 1e-3 millidollar unit. At 1e-3 "
    "the 0.056-0.093 USD/kWh tariff coefficients are only 5-10 md per 0.1 kWh unit, so integer "
    "rounding is up to 0.5 md (up to 10% relative), which exceeds the 0.50% certification target "
    "and can move the model bound off the exact optimum. 1e-9 USD is the coarsest unit that keeps "
    "every tariff (7 decimals, 0.90 feed-in adds one more) and cost coefficient exact, so the "
    "solved objective equals the exact objective and the bound stays valid."
)
CERTIFIED_GAP_REL_TOL = 1e-9

BASE_MMG_SEED = 20261230

_HIGHS_STATUS_NAMES = {
    0: "OPTIMAL",
    1: "TIME_LIMIT",
    2: "INFEASIBLE",
    3: "UNBOUNDED",
    4: "ERROR",
}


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
    fault_mask: np.ndarray  # shape (T,) bool (islanding windows)
    peak_mask: np.ndarray  # shape (T,) bool (pre-committed peak hours)
    feeder_cap_kw: np.ndarray  # shape (T,) kW (0 during fault, 0.55x peak-hours)
    reserve_req_kw: np.ndarray  # shape (T,) kW (0.15 * gross load during fault)
    peak_net_load_kw: np.ndarray  # shape (M,) kW per-microgrid peak positive net load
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


def _validate_segment_count(n_pwl_segments: Any) -> int:
    if isinstance(n_pwl_segments, bool) or not isinstance(n_pwl_segments, int):
        raise ValueError(f"n_pwl_segments must be an int, got {n_pwl_segments!r}")
    if not PWL_SEGMENT_RANGE[0] <= n_pwl_segments <= PWL_SEGMENT_RANGE[1]:
        raise ValueError(
            f"n_pwl_segments must be in [{PWL_SEGMENT_RANGE[0]}, {PWL_SEGMENT_RANGE[1]}], "
            f"got {n_pwl_segments!r}"
        )
    return n_pwl_segments


def pwl_max_error_usd_per_hour(dg_a: float, dg_min_kw: float, dg_max_kw: float, n_segments: int) -> float:
    """Exact worst-case tangent-envelope underestimate of ``dg_a * p**2`` per generator-hour.

    A tangent (supporting hyperplane) at ``x_s`` underestimates ``a * x**2`` by ``a * (x - x_s)**2``.
    With ``S`` evenly spaced cut points the half-width is ``h/2`` with ``h = (max - min) / S``, so
    the maximum underestimate is ``a * h**2 / 4``.
    """
    if n_segments < 1:
        raise ValueError(f"n_segments must be >= 1, got {n_segments!r}")
    width = (float(dg_max_kw) - float(dg_min_kw)) / float(n_segments)
    return float(dg_a) * width * width / 4.0


def pwl_max_error_bound_usd(inst: MMGUCInstance, n_segments: int) -> float:
    """Analytic bound on the total PWL underestimate over the whole MMG-UC horizon."""
    per_hour = sum(
        pwl_max_error_usd_per_hour(inst.dg_a[m], inst.dg_min_kw[m], inst.dg_max_kw[m], n_segments)
        for m in range(inst.n_microgrids)
    )
    return float(per_hour * inst.horizon_hours)


def certified_gap(
    exact_cost_usd: float | None,
    best_bound_usd: float | None,
    *,
    rel_tol: float = CERTIFIED_GAP_REL_TOL,
) -> tuple[float | None, str]:
    """Certified nonlinear gap in percent plus a status string; fails closed.

    Returns ``(gap_pct, status)`` where ``status`` is ``"certified"`` or one of
    ``"no_incumbent"``, ``"missing_bound"``, ``"invalid_bound"`` (bound above the exact incumbent
    beyond ``rel_tol``). A gap is only produced when both an exact incumbent cost and a usable
    dual / best bound exist and the bound is a valid lower bound within numeric tolerance; the
    incumbent objective is never used as a substitute for a missing bound and the gap is never
    clamped up from a violated dual.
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
    slack = max(0.0, exact - bound)
    return float(slack / scale * 100.0), "certified"


def cpsat_tariff_quantization(
    price_buy: np.ndarray,
    *,
    unit_usd: float = CPSAT_OBJECTIVE_UNIT_USD,
    power_unit_kw: float = CPSAT_POWER_UNIT_KW,
) -> dict[str, float]:
    """Worst relative quantization of the tariff coefficient at a given objective unit.

    A grid-import coefficient is ``price * power_unit_kw / unit_usd`` objective units per
    ``power_unit_kw`` kWh purchased and is rounded to an integer, so the worst relative error is
    ``0.5 / round(price * power_unit_kw / unit_usd)``.
    """
    prices = np.asarray(price_buy, dtype=np.float64)
    coef = np.rint(prices * float(power_unit_kw) / float(unit_usd))
    worst = 0.0
    for value in coef:
        if value > 0.0:
            worst = max(worst, 0.5 / float(value))
    return {
        "unit_usd": float(unit_usd),
        "min_coefficient_units": float(np.min(coef)),
        "max_coefficient_units": float(np.max(coef)),
        "max_relative_quantization": float(worst),
    }


def _peak_hour_mask(
    load_kw: np.ndarray,
    ren_kw: np.ndarray,
    fault_mask: np.ndarray,
    frac: float = PEAK_HOUR_NET_LOAD_FRAC,
) -> np.ndarray:
    """Pre-committed peak hours, evaluated per calendar day.

    Within each day the grid-connected hours whose aggregate positive net load
    ``N_t = sum_m max(0, load - ren)`` is at least ``frac`` of that day's maximum grid-connected
    ``N_t`` are peak hours. Because the day maximum itself qualifies, every non-fault day has at
    least one peak hour at any horizon length (a single horizon-wide threshold could leave whole
    days without peak hours at T=72/168).
    """
    net = np.sum(np.maximum(0.0, load_kw - ren_kw), axis=0)
    horizon = net.shape[0]
    mask = np.zeros(horizon, dtype=bool)
    for start in range(0, horizon, 24):
        stop = min(start + 24, horizon)
        eligible = ~fault_mask[start:stop]
        if not np.any(eligible):
            continue
        reference = float(np.max(net[start:stop][eligible]))
        if reference <= 0.0:
            continue
        mask[start:stop] = eligible & (net[start:stop] >= frac * reference - 1e-12)
    return mask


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
        m_load_scale = float(rng.uniform(*LOAD_SCALE_RANGE))
        m_ren_scale = float(rng.uniform(*REN_SCALE_RANGE))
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

    peak_mask = _peak_hour_mask(load_kw, ren_kw, fault_mask)

    net_nonfault = np.where(fault_mask[None, :], 0.0, np.maximum(0.0, load_kw - ren_kw))
    peak_net_load_kw = np.max(net_nonfault, axis=1) if horizon_hours else np.zeros(n_microgrids)
    thermal_cap_kw = float(np.sum(peak_net_load_kw))
    feeder_cap_kw = np.round(
        np.where(
            fault_mask,
            0.0,
            np.where(
                peak_mask,
                FEEDER_CAP_LOAD_FRAC * thermal_cap_kw,
                FEEDER_CAP_OFFPEAK_FRAC * thermal_cap_kw,
            ),
        ),
        1,
    )

    # Requirement is the ceiling of 0.15 * sum_m load at 0.1 kW resolution, so HiGHS, CP-SAT
    # (integer tenths) and the verifier all apply the identical, strictly conservative value.
    gross_load_kw = np.sum(load_kw, axis=0)
    reserve_req_kw = np.where(
        fault_mask, np.ceil(SPINNING_RESERVE_FRAC * gross_load_kw * 10.0 - 1e-9) / 10.0, 0.0
    )

    es_kwh = np.round(rng.uniform(*BESS_KWH_RANGE, size=n_microgrids), 1)
    pmax_batt_kw = np.round(BESS_POWER_FRAC * es_kwh, 1)
    soc_init = np.round(rng.uniform(*SOC_INIT_RANGE, size=n_microgrids), 2)
    soc_end_min = np.full(n_microgrids, SOC_END_MIN, dtype=np.float64)

    dg_a = np.round(rng.uniform(0.0008, 0.0011, size=n_microgrids), 6)
    dg_b = np.round(rng.uniform(0.019, 0.025, size=n_microgrids), 5)
    dg_c = np.round(rng.uniform(0.95, 1.35, size=n_microgrids), 3)
    dg_min_kw = np.round(rng.uniform(*DG_MIN_KW_RANGE, size=n_microgrids), 1)
    # Deterministic bounded resampling inside the approved [85, 115] kW range keeps every
    # microgrid able to serve its own islanded net load with DG + battery at peak discharge, so a
    # model-infeasible instance can never be mistaken for a classical solver bottleneck. The guard
    # never leaves the approved range and never relaxes physics; it only redraws dg_max (same RNG
    # stream, documented order) and raises if even the range maximum is insufficient.
    islanded_need_kw = np.zeros(n_microgrids, dtype=np.float64)
    if np.any(fault_mask):
        net_at_fault = load_kw[:, fault_mask] - ren_kw[:, fault_mask]
        islanded_need_kw = np.max(net_at_fault - pmax_batt_kw[:, None], axis=1)
    dg_max_kw = np.empty(n_microgrids, dtype=np.float64)
    for m in range(n_microgrids):
        needed = float(islanded_need_kw[m])
        if needed > DG_MAX_KW_RANGE[1] + 1e-9:
            raise ValueError(
                f"Microgrid {m} needs {needed:.1f} kW of DG output to stay islanded-feasible, "
                f"above the approved DG maximum {DG_MAX_KW_RANGE[1]:.1f} kW"
            )
        drawn = np.round(rng.uniform(*DG_MAX_KW_RANGE), 1)
        attempts = 0
        while drawn < needed and attempts < 64:
            drawn = np.round(rng.uniform(*DG_MAX_KW_RANGE), 1)
            attempts += 1
        if drawn < needed:
            drawn = np.round(min(DG_MAX_KW_RANGE[1], needed), 1)
        dg_max_kw[m] = drawn
    dg_max_kw = np.minimum(np.maximum(dg_max_kw, np.round(dg_min_kw + 50.0, 1)), DG_MAX_KW_RANGE[1])
    dg_su_usd = np.round(rng.uniform(*DG_STARTUP_USD_RANGE, size=n_microgrids), 2)
    dg_sd_usd = np.round(rng.uniform(*DG_SHUTDOWN_USD_RANGE, size=n_microgrids), 2)
    dg_ramp_kw = np.full(n_microgrids, DG_RAMP_KW, dtype=np.float64)

    return MMGUCInstance(
        n_microgrids=n_microgrids,
        horizon_hours=horizon_hours,
        seed=int(seed),
        load_kw=load_kw,
        ren_kw=ren_kw,
        price_buy=price_buy,
        price_sell=price_sell,
        fault_mask=fault_mask,
        peak_mask=peak_mask,
        feeder_cap_kw=feeder_cap_kw,
        reserve_req_kw=reserve_req_kw,
        peak_net_load_kw=peak_net_load_kw,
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
        min_up_hours=MIN_UP_HOURS,
        min_down_hours=MIN_DOWN_HOURS,
        tie_limit_kw=TIE_LIMIT_KW,
    )


def battery_discharge_availability_kw(
    inst: MMGUCInstance, soc: np.ndarray, p_dis: np.ndarray
) -> np.ndarray:
    """Per-hour *additional* discharge headroom (shape (M, T)).

    ``min(pmax_batt - p_dis, (soc - soc_min) * es * eta_dis - p_dis)``: the power rating that is
    not already being discharged this hour, capped by the energy stored above ``soc_min`` after
    the concurrent discharge has been taken out. Both terms are floored at zero, so
    ``p_dis + availability <= min(pmax_batt, (soc - soc_min) * es * eta_dis)`` and the availability
    can never be counted twice against the same kW of battery output or the remaining hour energy.
    """
    soc = np.asarray(soc, dtype=np.float64)
    p_dis = np.asarray(p_dis, dtype=np.float64)
    energy_above_min_kwh = np.maximum(0.0, soc[:, :-1] - inst.soc_min) * inst.es_kwh[:, None]
    energy_headroom = np.maximum(0.0, energy_above_min_kwh * inst.eta_dis - p_dis)
    power_headroom = np.maximum(0.0, inst.pmax_batt_kw[:, None] - p_dis)
    return np.minimum(power_headroom, energy_headroom)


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
    dis_avail = battery_discharge_availability_kw(inst, soc, p_dis)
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
            spin_avail = float(np.sum(inst.dg_max_kw * u[:, t] - p_dg[:, t])) + float(np.sum(dis_avail[:, t]))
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


def _highs_failure_record(
    inst: MMGUCInstance,
    *,
    status: int,
    message: str,
    n_vars: int,
    n_binary_vars: int,
    n_constraints: int,
    n_pwl_segments: int,
    build_time_s: float,
    solve_time_s: float,
    wall_time_s: float,
    cpu_time_s: float,
) -> dict[str, Any]:
    """Structured non-solving HiGHS record: explicit nulls, never a pass."""
    return {
        "solver": "scipy_highs_milp",
        "n_microgrids": inst.n_microgrids,
        "horizon_hours": inst.horizon_hours,
        "seed": inst.seed,
        "status": int(status),
        "status_name": _HIGHS_STATUS_NAMES.get(int(status), f"STATUS_{status}"),
        "solver_message": str(message)[:300],
        "optimal": False,
        "has_incumbent": False,
        "n_vars": int(n_vars),
        "n_binary_vars": int(n_binary_vars),
        "n_constraints": int(n_constraints),
        "n_pwl_segments": int(n_pwl_segments),
        "milp_objective_usd": None,
        "mip_dual_bound_usd": None,
        "solver_mip_gap_pct": None,
        "exact_nonlinear_cost_usd": None,
        "certified_nonlinear_gap_pct": None,
        "certification_status": "no_incumbent",
        "pwl_approximation_gap_usd": None,
        "pwl_error_bound_usd": float(pwl_max_error_bound_usd(inst, n_pwl_segments)),
        "max_constraint_violation": None,
        "build_time_s": float(build_time_s),
        "solve_time_s": float(solve_time_s),
        "wall_time_s": float(wall_time_s),
        "cpu_time_s": float(cpu_time_s),
    }


def solve_mmg_uc_highs(
    inst: MMGUCInstance,
    *,
    time_limit_s: float = 60.0,
    mip_rel_gap: float = 1e-4,
    n_pwl_segments: int = MMG_PWL_SEGMENTS,
) -> dict[str, Any]:
    """Solve coupled MMG-UC via sparse SciPy HiGHS MILP (single-threaded, fixed seed)."""
    _validate_segment_count(n_pwl_segments)
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    M, T = inst.n_microgrids, inst.horizon_hours
    MT = M * T
    M_T1 = M * (T + 1)

    # Variable blocks:
    # soc (M*(T+1)), p_ch (MT), p_dis (MT), p_dis_avail (MT), p_dg (MT), p_curt (MT),
    # p_tie_imp (MT), p_tie_exp (MT), q_dg (MT), u (MT), v (MT), w (MT), z_ch (MT),
    # p_grid_imp (T), p_grid_exp (T)
    off_soc = 0
    off_ch = off_soc + M_T1
    off_dis = off_ch + MT
    off_avail = off_dis + MT
    off_dg = off_avail + MT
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
        ub[off_avail + sl.start : off_avail + sl.stop] = float(inst.pmax_batt_kw[m])
        ub[off_dg + sl.start : off_dg + sl.stop] = float(inst.dg_max_kw[m])
        curb = inst.ren_kw[m] + float(inst.dg_max_kw[m]) + inst.tie_limit_kw
        ub[off_curt + sl.start : off_curt + sl.stop] = np.maximum(0.0, curb)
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
            i_avail = _mt_idx(off_avail, m, t)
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
            # Extra discharge headroom, never double counted:
            #   p_dis_avail + p_dis <= pmax_batt   and
            #   p_dis_avail + p_dis <= (soc - soc_min) * es * eta_dis
            _add_row(((i_avail, 1.0), (i_dis, 1.0)), -np.inf, pmax_b)
            _add_row(
                ((i_avail, 1.0), (i_dis, 1.0), (_s_idx(m, t), -es_m * inst.eta_dis)),
                -np.inf,
                -es_m * inst.eta_dis * inst.soc_min,
            )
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
                res_entries.append((_mt_idx(off_avail, m, t), 1.0))
            _add_row(res_entries, float(inst.reserve_req_kw[t]), np.inf)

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

    n_binary = int(np.sum(integrality == 1))
    if res.x is None:
        return _highs_failure_record(
            inst,
            status=int(res.status),
            message=str(res.message),
            n_vars=n_vars,
            n_binary_vars=n_binary,
            n_constraints=len(con_lb),
            n_pwl_segments=n_pwl_segments,
            build_time_s=build_s,
            solve_time_s=solve_s,
            wall_time_s=wall_s,
            cpu_time_s=cpu_s,
        )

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
    # No substitution: a missing dual bound stays missing and fails the gap criterion.
    raw_bound = getattr(res, "mip_dual_bound", None)
    mip_lb = None if raw_bound is None else float(raw_bound)
    raw_gap = getattr(res, "mip_gap", None)
    raw_gap_pct = None if raw_gap is None else float(raw_gap) * 100.0
    exact_cost = float(audit["exact_nonlinear_cost_usd"])
    gap_pct, certification_status = certified_gap(exact_cost, mip_lb)

    return {
        "solver": "scipy_highs_milp",
        "n_microgrids": M,
        "horizon_hours": T,
        "seed": inst.seed,
        "status": int(res.status),
        "status_name": _HIGHS_STATUS_NAMES.get(int(res.status), f"STATUS_{res.status}"),
        "solver_message": str(res.message)[:300],
        "optimal": bool(int(res.status) == 0),
        "has_incumbent": True,
        "n_vars": n_vars,
        "n_binary_vars": n_binary,
        "n_constraints": len(con_lb),
        "n_pwl_segments": int(n_pwl_segments),
        "milp_objective_usd": mip_obj,
        "mip_dual_bound_usd": mip_lb,
        "solver_mip_gap_pct": raw_gap_pct,
        "exact_nonlinear_cost_usd": exact_cost,
        "certified_nonlinear_gap_pct": gap_pct,
        "certification_status": certification_status,
        "pwl_approximation_gap_usd": float(exact_cost - mip_obj),
        "pwl_error_bound_usd": float(pwl_max_error_bound_usd(inst, n_pwl_segments)),
        "max_constraint_violation": float(audit["max_constraint_violation"]),
        "build_time_s": build_s,
        "solve_time_s": solve_s,
        "wall_time_s": wall_s,
        "cpu_time_s": cpu_s,
    }


def _cpsat_failure_record(
    inst: MMGUCInstance,
    *,
    status_name: str,
    n_pwl_segments: int,
    best_bound_usd: float | None,
    build_time_s: float,
    solve_time_s: float,
    wall_time_s: float,
    cpu_time_s: float,
    num_branches: int,
    num_conflicts: int,
) -> dict[str, Any]:
    """Structured non-solving CP-SAT record: explicit nulls, never a pass."""
    return {
        "solver": "ortools_cpsat",
        "n_microgrids": inst.n_microgrids,
        "horizon_hours": inst.horizon_hours,
        "seed": inst.seed,
        "status": status_name,
        "optimal": False,
        "has_incumbent": False,
        "n_pwl_segments": int(n_pwl_segments),
        "power_unit_kw": float(CPSAT_POWER_UNIT_KW),
        "objective_unit_usd": float(CPSAT_OBJECTIVE_UNIT_USD),
        "scaled_objective_usd": None,
        "best_bound_usd": best_bound_usd,
        "solver_mip_gap_pct": None,
        "exact_nonlinear_cost_usd": None,
        "certified_nonlinear_gap_pct": None,
        "certification_status": "no_incumbent",
        "pwl_error_bound_usd": float(pwl_max_error_bound_usd(inst, n_pwl_segments)),
        "max_constraint_violation": None,
        "build_time_s": float(build_time_s),
        "solve_time_s": float(solve_time_s),
        "wall_time_s": float(wall_time_s),
        "cpu_time_s": float(cpu_time_s),
        "num_branches": int(num_branches),
        "num_conflicts": int(num_conflicts),
    }


def build_cpsat_solver(time_limit_s: float = 60.0) -> cp_model.CpSolver:
    """Configured single-worker CP-SAT solver (approved deterministic settings)."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = CPSAT_NUM_SEARCH_WORKERS
    solver.parameters.random_seed = CPSAT_RANDOM_SEED
    solver.parameters.relative_gap_limit = CPSAT_RELATIVE_GAP_LIMIT
    return solver


def solve_mmg_uc_cpsat(
    inst: MMGUCInstance,
    *,
    time_limit_s: float = 60.0,
    n_pwl_segments: int = MMG_PWL_SEGMENTS,
) -> dict[str, Any]:
    """Integer-scaled (0.1 kW, 1e-9 USD objective units) single-worker OR-Tools CP-SAT cross-check.

    The approved 1e-3 USD unit would quantize the 0.056-0.093 USD/kWh tariffs to 5-10 md per
    0.1 kWh step (up to 10% coefficient error), so this solver declares and uses the exact
    ``CPSAT_OBJECTIVE_UNIT_USD`` unit instead.
    """
    _validate_segment_count(n_pwl_segments)
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    M, T = inst.n_microgrids, inst.horizon_hours
    scale_kw = int(round(1.0 / CPSAT_POWER_UNIT_KW))  # 10 -> 0.1 kW units
    # Objective units per USD, i.e. exactly the declared CPSAT_OBJECTIVE_UNIT_USD.
    scale_usd = int(round(1.0 / CPSAT_OBJECTIVE_UNIT_USD))
    # Multiply SOC dynamics by 90 * scale_kw so eta_ch=0.9 (81/90) and 1/eta_dis=10/9 (100/90) are exact ints.
    eta_ch_num = 81  # 0.9 * 90
    eta_dis_inv_num = 100  # (1 / 0.9) * 90
    soc_denom = 90

    model = cp_model.CpModel()

    soc_v: list[list[cp_model.IntVar]] = []
    p_ch_v: list[list[cp_model.IntVar]] = []
    p_dis_v: list[list[cp_model.IntVar]] = []
    p_avail_v: list[list[cp_model.IntVar]] = []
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
        q_max = int(math.ceil((float(inst.dg_a[m]) * float(inst.dg_max_kw[m]) ** 2 + 1.0) * scale_usd))
        # Extra discharge headroom above what is already discharged this hour. s_row stores
        # energy in 1/900 kWh units (es * scale_kw * soc_denom = es * 900), while av and dis are
        # in 0.1 kW (0.1 kWh/h = 90 energy units): 90 * (av + dis) <= eta_dis * (s_row - soc_min
        # * es * 900). With the model's fixed eta_dis = 0.9 this is exactly
        #   100 * (av + dis) <= s_row - soc_min * es * 900, plus av + dis <= pmax.
        avail_offset = int(round(float(inst.es_kwh[m]) * scale_kw * soc_denom * inst.soc_min))

        s_row = [model.new_int_var(e_init, e_init, f"e_{m}_0")]
        for t in range(1, T):
            s_row.append(model.new_int_var(e_min, e_max, f"e_{m}_{t}"))
        s_row.append(model.new_int_var(e_end_min, e_max, f"e_{m}_{T}"))
        soc_v.append(s_row)

        ch_row, dis_row, av_row, dg_row, curt_row = [], [], [], [], []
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
            av = model.new_int_var(0, pmax_b, f"av_{m}_{t}")
            dg = model.new_int_var(0, dg_max, f"dg_{m}_{t}")
            curt_max = int(round(max(0.0, float(inst.ren_kw[m, t]) + float(inst.dg_max_kw[m])) * scale_kw)) + tie_max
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
            av_row.append(av)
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
            model.add(100 * (av + dis) <= s_row[t] - avail_offset)
            model.add(av + dis <= pmax_b)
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
                # Scale the row by 10 for sub-unit slope precision, and round in the direction that
                # can only lower the right-hand side (slope floored, intercept ceiled) so the
                # epigraph remains a valid lower bound of dg_a * p^2 after integer rounding.
                slope_10 = int(math.floor(2.0 * dg_a * float(x_s) * scale_usd))
                inter_10 = int(math.ceil(dg_a * float(x_s) * float(x_s) * scale_usd * 10))
                model.add(10 * q >= slope_10 * dg - inter_10 * u)

            obj_terms.extend((c_b * dg, q, c_c * u, c_su * v, c_sd * w))

        p_ch_v.append(ch_row)
        p_dis_v.append(dis_row)
        p_avail_v.append(av_row)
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
                + sum(p_avail_v[m][t] for m in range(M))
                >= req_i
            )

    model.minimize(sum(obj_terms))
    build_s = float(time.perf_counter() - t_wall0)

    solver = build_cpsat_solver(time_limit_s)
    t_solve0 = time.perf_counter()
    status = solver.solve(model)
    solve_s = float(time.perf_counter() - t_solve0)
    wall_s = float(time.perf_counter() - t_wall0)
    cpu_s = float(time.process_time() - t_cpu0)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        best_bound_usd: float | None = None
        try:
            candidate_bound = float(solver.best_objective_bound) / scale_usd
        except (AttributeError, RuntimeError, ValueError):
            candidate_bound = math.nan
        if math.isfinite(candidate_bound):
            best_bound_usd = candidate_bound
        return _cpsat_failure_record(
            inst,
            status_name=solver.status_name(status),
            n_pwl_segments=n_pwl_segments,
            best_bound_usd=best_bound_usd,
            build_time_s=build_s,
            solve_time_s=solve_s,
            wall_time_s=wall_s,
            cpu_time_s=cpu_s,
            num_branches=int(solver.num_branches),
            num_conflicts=int(solver.num_conflicts),
        )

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
    raw_bound = solver.best_objective_bound
    bound_usd = float(raw_bound) / scale_usd if raw_bound is not None else None
    exact_cost = float(audit["exact_nonlinear_cost_usd"])
    gap_pct, certification_status = certified_gap(exact_cost, bound_usd)

    return {
        "solver": "ortools_cpsat",
        "n_microgrids": M,
        "horizon_hours": T,
        "seed": inst.seed,
        "status": solver.status_name(status),
        "optimal": bool(status == cp_model.OPTIMAL),
        "has_incumbent": True,
        "n_pwl_segments": int(n_pwl_segments),
        "power_unit_kw": float(CPSAT_POWER_UNIT_KW),
        "objective_unit_usd": float(CPSAT_OBJECTIVE_UNIT_USD),
        "scaled_objective_usd": obj_usd,
        "best_bound_usd": bound_usd,
        "solver_mip_gap_pct": (
            None
            if (bound_usd is None or obj_usd <= 0.0)
            else float(max(0.0, (obj_usd - bound_usd) / max(abs(obj_usd), 1e-9)) * 100.0)
        ),
        "exact_nonlinear_cost_usd": exact_cost,
        "certified_nonlinear_gap_pct": gap_pct,
        "certification_status": certification_status,
        "pwl_approximation_gap_usd": float(exact_cost - obj_usd),
        "pwl_error_bound_usd": float(pwl_max_error_bound_usd(inst, n_pwl_segments)),
        "max_constraint_violation": float(audit["max_constraint_violation"]),
        "build_time_s": build_s,
        "solve_time_s": solve_s,
        "wall_time_s": wall_s,
        "cpu_time_s": cpu_s,
        "num_branches": int(solver.num_branches),
        "num_conflicts": int(solver.num_conflicts),
    }
