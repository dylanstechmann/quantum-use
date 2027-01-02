#!/usr/bin/env python3
"""Pre-receipt and frozen-receipt tests for the MICROGRID-TIER0 benchmark.

Pre-receipt checks cover the frozen data and upstream DP parity against the committed
51-point references, single-microgrid MILP parity/ordering/PWL bounds, the restored
coupled MMG-UC generator and verifier (including islanded spinning reserve and feeder
caps), HiGHS/CP-SAT cross-solver agreement with the approved solver settings, the
uniform certified-gap/latency gate, receipt coverage rejection, structured solver-failure
records, and the runner's path/integrity guards.

Frozen-receipt checks pin ``results.json`` by SHA-256 and canonical bytes, verify its
provenance, config constants, gate outcome, and rendered review-note tables, exercise
``runner.main(["--verify-receipt", ...])`` against the frozen, tampered, and malformed
inputs, and replay the single-microgrid and M=1/M=4 MMG-UC seed-0 solves using the
configured (not hardcoded) time limits and solver settings. These checks always execute;
a receipt that has not yet been regenerated fails them rather than being skipped.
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
):  # must precede NumPy/SciPy/OR-Tools imports
    os.environ.setdefault(_env, "1")

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import microgrid_single as single  # noqa: E402
import microgrid_uc as uc  # noqa: E402
import run_microgrid_tier0 as runner  # noqa: E402

MICROGRID_DATA_SHA256 = "2cd3dccdb1f7d607a4f8edf729bf42822880b27162121705366f822a789b6801"
REQUIREMENTS_SHA256 = "5e798ace42cfec917c228a36dfd4cd408b4a85426453e86926d377eeed20bb86"
SOURCE_FILES = runner.SOURCE_FILES
REFERENCE_SCENARIOS = ("fault_10_13", "fault_10_15", "fault_11_14", "fault_12_15")
PARITY_ATOL = 1e-9
RESULTS_PATH = BENCH_DIR / "results.json"
REVIEW_NOTE_PATH = REPO_ROOT / "reviews" / "2027-01-01-microgrid-tier0-grounding.md"

# Frozen-receipt expectations for the restored approved protocol with summary cross-check and
# tightened reserve, regenerated on a clean tree at commit 77476cd. Update RESULTS_SHA256,
# RESULTS_BYTES and FROZEN_COMMIT together with a new clean-tree receipt.
RESULTS_SHA256 = "9dc94e3a45b20d5015701075c002c614f0d3d516da64c4281fabfbf2ea6bad04"
RESULTS_BYTES = 107082
FROZEN_COMMIT = "77476cdc2c8cdd43d65e29cff76c298f4aee3141"

_MMG_CACHE: dict[tuple[str, int, int], dict] = {}
_SINGLE_CACHE: dict[str, dict] | None = None


def load_data() -> dict:
    return runner.load_verified_data()


def _single_results() -> dict:
    global _SINGLE_CACHE
    if _SINGLE_CACHE is None:
        data = load_data()
        results: dict[str, dict] = {}
        for scenario, fault_hours in single.SINGLE_SCENARIOS:
            dp50 = single.solve_single_dp(data, fault_hours, n_steps=50, upstream_bug_compat=False)
            dp400 = single.solve_single_dp(data, fault_hours, n_steps=400, upstream_bug_compat=False)
            dp50_bug = single.solve_single_dp(data, fault_hours, n_steps=50, upstream_bug_compat=True)
            parity = single.solve_single_milp(
                data,
                fault_hours,
                mode="upstream_parity",
                n_pwl_segments=runner.SINGLE_PWL_SEGMENTS,
                time_limit_s=runner.SINGLE_MILP_TIME_LIMIT_S,
                mip_rel_gap=runner.SINGLE_MIP_REL_GAP,
            )
            engineering = single.solve_single_milp(
                data,
                fault_hours,
                mode="engineering_standard",
                n_pwl_segments=runner.SINGLE_PWL_SEGMENTS,
                time_limit_s=runner.SINGLE_MILP_TIME_LIMIT_S,
                mip_rel_gap=runner.SINGLE_MIP_REL_GAP,
            )
            results[scenario] = {
                "fault_hours": fault_hours,
                "dp50": dp50,
                "dp400": dp400,
                "dp50_bug": dp50_bug,
                "parity": parity,
                "engineering": engineering,
            }
        _SINGLE_CACHE = results
    return _SINGLE_CACHE


def _mmg_highs(n_microgrids: int, seed: int, horizon_hours: int = 24) -> dict:
    key = ("highs", n_microgrids, seed)
    if key not in _MMG_CACHE:
        data = load_data()
        inst = uc.generate_mmg_uc_instance(data, n_microgrids, horizon_hours, seed)
        _MMG_CACHE[key] = uc.solve_mmg_uc_highs(
            inst,
            time_limit_s=runner.MMG_TIME_LIMIT_S,
            mip_rel_gap=runner.MMG_MIP_REL_GAP,
            n_pwl_segments=runner.MMG_PWL_SEGMENTS,
        )
    return _MMG_CACHE[key]


def _mmg_cpsat(n_microgrids: int, seed: int, horizon_hours: int = 24) -> dict:
    key = ("cpsat", n_microgrids, seed)
    if key not in _MMG_CACHE:
        data = load_data()
        inst = uc.generate_mmg_uc_instance(data, n_microgrids, horizon_hours, seed)
        _MMG_CACHE[key] = uc.solve_mmg_uc_cpsat(
            inst,
            time_limit_s=runner.MMG_TIME_LIMIT_S,
            n_pwl_segments=runner.MMG_PWL_SEGMENTS,
        )
    return _MMG_CACHE[key]


def _synth_instance() -> uc.MMGUCInstance:
    """Small hand-built instance whose all-zero schedule is trivially feasible."""
    return uc.MMGUCInstance(
        n_microgrids=1,
        horizon_hours=4,
        seed=0,
        load_kw=np.full((1, 4), 10.0),
        ren_kw=np.full((1, 4), 10.0),
        price_buy=np.full(4, 0.10),
        price_sell=np.full(4, 0.09),
        fault_mask=np.zeros(4, dtype=bool),
        peak_mask=np.zeros(4, dtype=bool),
        feeder_cap_kw=np.full(4, 100.0),
        reserve_req_kw=np.zeros(4),
        peak_net_load_kw=np.zeros(1),
        es_kwh=np.array([150.0]),
        pmax_batt_kw=np.array([25.0]),
        eta_ch=0.9,
        eta_dis=0.9,
        soc_min=0.1,
        soc_max=0.9,
        soc_init=np.array([0.5]),
        soc_end_min=np.array([0.2]),
        dg_a=np.array([0.001]),
        dg_b=np.array([0.02]),
        dg_c=np.array([1.0]),
        dg_min_kw=np.array([30.0]),
        dg_max_kw=np.array([110.0]),
        dg_su_usd=np.array([5.0]),
        dg_sd_usd=np.array([2.0]),
        dg_ramp_kw=np.array([35.0]),
        min_up_hours=3,
        min_down_hours=2,
        tie_limit_kw=150.0,
    )


def _synth_solution(inst: uc.MMGUCInstance) -> dict:
    m, t = inst.n_microgrids, inst.horizon_hours
    return {
        "soc": np.tile(inst.soc_init[:, None], (1, t + 1)),
        "p_ch": np.zeros((m, t)),
        "p_dis": np.zeros((m, t)),
        "p_dg": np.zeros((m, t)),
        "p_curt": np.zeros((m, t)),
        "p_tie_imp": np.zeros((m, t)),
        "p_tie_exp": np.zeros((m, t)),
        "u": np.zeros((m, t)),
        "v": np.zeros((m, t)),
        "w": np.zeros((m, t)),
        "p_grid_imp": np.zeros(t),
        "p_grid_exp": np.zeros(t),
    }


def _dp_record(name: str, cost: float, n_steps: int) -> dict:
    return {
        "solver": name,
        "n_steps": n_steps,
        "status": "OPTIMAL",
        "optimal": True,
        "total_cost_usd": float(cost),
        "solver_mip_gap_pct": None,
        "max_constraint_violation": 0.0,
        "build_time_s": 0.0,
        "solve_time_s": 0.05,
        "wall_time_s": 0.05,
        "cpu_time_s": 0.05,
        "soc_end_of_hour": [0.5] * 24,
    }


def _single_milp_record(
    mode: str,
    *,
    gap_pct: float | None = 0.01,
    solve_s: float | None = 1.0,
    has_incumbent: bool = True,
    exact_cost: float = 20.0,
    bound: float | None = None,
) -> dict:
    if bound is None and has_incumbent and gap_pct is not None:
        bound = exact_cost * (1.0 - gap_pct / 100.0)
    record = {
        "solver": f"scipy_highs_milp_{mode}",
        "mode": mode,
        "status": 0 if has_incumbent else 2,
        "optimal": bool(has_incumbent),
        "has_incumbent": bool(has_incumbent),
        "total_cost_usd": exact_cost if has_incumbent else None,
        "exact_nonlinear_cost_usd": exact_cost if has_incumbent else None,
        "milp_objective_usd": 19.99 if has_incumbent else None,
        "mip_dual_bound_usd": bound if has_incumbent else None,
        "pwl_approximation_gap_usd": 0.01 if has_incumbent else None,
        "pwl_error_bound_usd": 0.08,
        "solver_mip_gap_pct": 0.0 if has_incumbent else None,
        "certified_nonlinear_gap_pct": gap_pct if has_incumbent else None,
        "certification_status": (
            "certified" if (has_incumbent and gap_pct is not None) else (
                "no_incumbent" if not has_incumbent else "missing_bound"
            )
        ),
        "max_constraint_violation": 0.0 if has_incumbent else None,
        "n_pwl_segments": runner.SINGLE_PWL_SEGMENTS,
        "build_time_s": 0.1,
        "solve_time_s": solve_s,
        "wall_time_s": 0.15,
        "cpu_time_s": 0.15,
    }
    return runner._with_gate_targets(record)


def _mmg_run_record(
    n_microgrids: int,
    horizon_hours: int,
    seed: int,
    solver: str,
    *,
    gap_pct: float | None = 0.01,
    solve_s: float | None = 1.0,
    has_incumbent: bool = True,
    exact_cost: float = 100.0,
    bound: float | None = None,
) -> dict:
    if bound is None and has_incumbent and gap_pct is not None:
        bound = exact_cost * (1.0 - gap_pct / 100.0)
    record = {
        "solver": solver,
        "n_microgrids": int(n_microgrids),
        "horizon_hours": int(horizon_hours),
        "seed": int(seed),
        "status": "OPTIMAL" if solver == "ortools_cpsat" else 0,
        "optimal": True,
        "has_incumbent": bool(has_incumbent),
        "n_pwl_segments": runner.MMG_PWL_SEGMENTS,
        "milp_objective_usd": exact_cost if has_incumbent else None,
        "mip_dual_bound_usd": bound if has_incumbent else None,
        "solver_mip_gap_pct": 0.0 if has_incumbent else None,
        "exact_nonlinear_cost_usd": exact_cost if has_incumbent else None,
        "certified_nonlinear_gap_pct": gap_pct if has_incumbent else None,
        "certification_status": (
            "certified" if (has_incumbent and gap_pct is not None) else (
                "no_incumbent" if not has_incumbent else "missing_bound"
            )
        ),
        "pwl_approximation_gap_usd": 0.01 if has_incumbent else None,
        "pwl_error_bound_usd": 0.1,
        "max_constraint_violation": 0.0 if has_incumbent else None,
        "build_time_s": 0.1,
        "solve_time_s": solve_s,
        "wall_time_s": 0.15,
        "cpu_time_s": 0.15,
    }
    return runner._with_gate_targets(record)


_MMG_SUMMARY_FIELDS = (
    "solver",
    "status",
    "optimal",
    "has_incumbent",
    "certified_nonlinear_gap_pct",
    "solver_mip_gap_pct",
    "exact_nonlinear_cost_usd",
    "gap_meets_target",
    "latency_meets_target",
    "meets_gate_target",
    "solve_time_s",
    "wall_time_s",
)


def _solver_label(solver: str) -> str:
    return "HiGHS" if solver == "scipy_highs_milp" else "CP-SAT"


def _opt_text(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def _mmg_run_row(run: dict) -> str:
    """Render one MMG-UC receipt run as the review-note table row."""
    return (
        f"| {run['n_microgrids']} | {run['horizon_hours']} | {run['seed']} | "
        f"{_solver_label(str(run['solver']))} | {run.get('status_name', run.get('status'))} | "
        f"{'yes' if run.get('optimal') else 'no'} | "
        f"{_opt_text(run.get('solver_mip_gap_pct'), '.5f')} | "
        f"{_opt_text(run.get('certified_nonlinear_gap_pct'), '.5f')} | "
        f"{_opt_text(run.get('exact_nonlinear_cost_usd'), '.6f')} | "
        f"{_opt_text(run.get('solve_time_s'), '.3f')} | "
        f"{_opt_text(run.get('wall_time_s'), '.3f')} | "
        f"{'yes' if run.get('meets_gate_target') else 'no'} |"
    )


def _mmg_problem_row(record: dict, status_name: str) -> str:
    """Render one escalated/covered run as the review-note problem table row."""
    return (
        f"| {record['n_microgrids']} | {record['horizon_hours']} | {record['seed']} | "
        f"{_solver_label(str(record['solver']))} | {status_name} | "
        f"{_opt_text(record.get('certified_nonlinear_gap_pct'), '.5f')} | "
        f"{_opt_text(record.get('solve_time_s'), '.3f')} | "
        f"{_opt_text(record.get('wall_time_s'), '.3f')} | "
    )


def _synthetic_receipt(*, gap_pct: float = 0.01, solve_s: float = 1.0) -> dict:
    """Complete, coverage-valid synthetic receipt (all 6 scenarios + the full MMG-UC grid)."""
    scenarios = []
    for name, fault_hours in single.SINGLE_SCENARIOS:
        solvers = [
            _dp_record("exact_dp_N50", 20.0, 50),
            _dp_record("exact_dp_N400", 19.99, 400),
            _dp_record("exact_dp_N50_upstream_bug_compat", 18.0, 50),
            _single_milp_record("upstream_parity", gap_pct=gap_pct, solve_s=solve_s),
            _single_milp_record("engineering_standard", gap_pct=gap_pct, solve_s=solve_s),
        ]
        scenarios.append(
            {
                "scenario": name,
                "fault_hours_1based": [int(h) for h in fault_hours],
                "meets_gate_target": True,
                "failing_milp_modes": [],
                "solvers": solvers,
                "upstream_parity": None,
            }
        )
    single_section = {"scenarios": scenarios, "single_gate_meets_target": True}

    grid = []
    runs = []
    for n_microgrids, horizon_hours, seeds, run_cpsat in uc.MMG_UC_SWEEP_GRID:
        instance_results = []
        for seed in seeds:
            solver_records = [
                _mmg_run_record(
                    n_microgrids, horizon_hours, seed, "scipy_highs_milp", gap_pct=gap_pct, solve_s=solve_s
                )
            ]
            if run_cpsat:
                solver_records.append(
                    _mmg_run_record(
                        n_microgrids, horizon_hours, seed, "ortools_cpsat", gap_pct=gap_pct, solve_s=solve_s
                    )
                )
            runs.extend(solver_records)
            instance_results.append(
                {
                    "seed": int(seed),
                    "instance_meets_target": True,
                    "solvers": [{field: record[field] for field in _MMG_SUMMARY_FIELDS} for record in solver_records],
                }
            )
        grid.append(
            {
                "n_microgrids": int(n_microgrids),
                "horizon_hours": int(horizon_hours),
                "seeds": [int(s) for s in seeds],
                "run_cpsat": bool(run_cpsat),
                "instance_results": instance_results,
                "family_solved_all_seeds": True,
                "all_instances_meet_target": True,
            }
        )
    mmg_section = {"grid": grid, "runs": runs}

    return {
        "schema_version": runner.SCHEMA_VERSION,
        "benchmark_id": runner.BENCHMARK_ID,
        "stage": runner.STAGE,
        "provenance": {
            "generated_at_utc": "2027-01-01T00:00:00Z",
            "git_commit": "0" * 40,
            "git_uncommitted_changes": False,
            "data_sha256": runner.MICROGRID_DATA_SHA256,
            "dataset_id": "microgrid-mail-public-tier0-v1",
            "source_sha256": {name: runner.sha256_file(BENCH_DIR / name) for name in SOURCE_FILES},
            "python_version": "3.12.0",
            "numpy_version": "1.26.4",
            "scipy_version": "1.11.4",
            "ortools_version": "9.14.6206",
            "platform": "Linux-test",
        },
        "config": {
            "single": {
                "scenarios": [name for name, _ in single.SINGLE_SCENARIOS],
                "dp_steps": [int(n) for n in runner.SINGLE_DP_STEPS],
                "pwl_segments": runner.SINGLE_PWL_SEGMENTS,
                "milp_time_limit_s": runner.SINGLE_MILP_TIME_LIMIT_S,
                "mip_rel_gap": runner.SINGLE_MIP_REL_GAP,
                "milp_modes": list(runner.SINGLE_MILP_MODES),
            },
            "mmg": {
                "pwl_segments": runner.MMG_PWL_SEGMENTS,
                "time_limit_s": runner.MMG_TIME_LIMIT_S,
                "mip_rel_gap": runner.MMG_MIP_REL_GAP,
                "feeder_cap_load_frac": uc.FEEDER_CAP_LOAD_FRAC,
                "spinning_reserve_frac": uc.SPINNING_RESERVE_FRAC,
                "load_scale_range": list(uc.LOAD_SCALE_RANGE),
                "renewable_scale_range": list(uc.REN_SCALE_RANGE),
                "dg_max_kw_range": list(uc.DG_MAX_KW_RANGE),
                "cpsat_solver_options": {
                    "num_search_workers": uc.CPSAT_NUM_SEARCH_WORKERS,
                    "random_seed": uc.CPSAT_RANDOM_SEED,
                    "relative_gap_limit": uc.CPSAT_RELATIVE_GAP_LIMIT,
                    "power_unit_kw": uc.CPSAT_POWER_UNIT_KW,
                    "objective_unit_usd": uc.CPSAT_OBJECTIVE_UNIT_USD,
                    "approved_cost_unit_usd": uc.CPSAT_APPROVED_COST_UNIT_USD,
                    "objective_unit_note": uc.CPSAT_OBJECTIVE_UNIT_NOTE,
                    "tariff_quantization": {"at_objective_unit": {}, "at_approved_cost_unit": {}},
                },
            },
            "gate": {
                "target_certified_gap_pct": runner.GATE_TARGET_CERTIFIED_GAP_PCT,
                "target_solve_time_s": runner.GATE_TIME_LIMIT_S,
                "timer_allowance_s": 0.0,
                "criterion": "uniform",
            },
            "thread_environment": {name: "1" for name in runner._THREAD_ENV_VARS},
        },
        "operational": {
            "marginal_cloud_cost_usd": 0.0,
            "total_wall_time_s": 1.0,
            "total_cpu_time_s": 1.0,
            "single_wall_time_s": 0.5,
            "single_cpu_time_s": 0.5,
            "mmg_uc_wall_time_s": 0.5,
            "mmg_uc_cpu_time_s": 0.5,
        },
        "single_microgrid": single_section,
        "mmg_uc": mmg_section,
        "gate": runner.evaluate_gate(single_section, mmg_section),
    }


class TestDataIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = (BENCH_DIR / "microgrid_data.json").read_bytes()
        cls.data = load_data()

    def test_pinned_data_hash(self) -> None:
        self.assertEqual(runner.sha256_bytes(self.raw), MICROGRID_DATA_SHA256)
        self.assertEqual(runner.MICROGRID_DATA_SHA256, MICROGRID_DATA_SHA256)

    def test_requirements_hash(self) -> None:
        self.assertEqual(runner.sha256_file(BENCH_DIR / "requirements.txt"), REQUIREMENTS_SHA256)

    def test_schema_and_dataset_id(self) -> None:
        self.assertEqual(self.data["schema_version"], 1)
        self.assertEqual(self.data["dataset_id"], "microgrid-mail-public-tier0-v1")

    def test_profile_lengths(self) -> None:
        profiles = self.data["profiles"]
        for key in (
            "da_load_kw",
            "da_renewable_kw",
            "da_price_day1_usd_per_kwh",
            "da_load_raw_kw",
            "da_wind_raw_kw",
            "pv_raw_kw",
            "pv_irradiation_w_m2",
        ):
            self.assertEqual(len(profiles[key]), 24, key)
        self.assertEqual(len(profiles["hourly_price_168h_usd_per_kwh"]), 168)

    def test_attribution_and_price_sha(self) -> None:
        attribution = self.data["attribution"]
        self.assertEqual(
            attribution["upstream_repo"],
            "YanbinLin94/An-Imitation-Learning-Method-with-Multi-Virtual-Agents-for-Microgrid-Energy-Optimization",
        )
        self.assertEqual(attribution["upstream_license"], "Apache-2.0")
        self.assertEqual(len(attribution["citations"]), 2)
        price_sha = attribution["public_data_sources"]["electricity_price_xlsx_sha256"]
        self.assertEqual(len(price_sha), 64)
        int(price_sha, 16)

    def test_reference_soc_lies_on_n50_grid(self) -> None:
        params = self.data["parameters"]
        delta = (float(params["soc_max"]) - float(params["soc_min"])) / 50
        for scenario, ref in self.data["upstream_dp51_references"].items():
            self.assertEqual(len(ref["soc_end_of_hour"]), 24, scenario)
            for value in ref["soc_end_of_hour"]:
                offset = (float(value) - float(params["soc_min"])) / delta
                self.assertAlmostEqual(offset, round(offset), delta=PARITY_ATOL, msg=scenario)

    def test_reference_total_cost_present(self) -> None:
        refs = self.data["upstream_dp51_references"]
        self.assertEqual(set(refs), set(REFERENCE_SCENARIOS))
        for scenario, ref in refs.items():
            self.assertIsInstance(ref["total_cost_usd"], float)
            self.assertGreater(ref["total_cost_usd"], 0.0)
            self.assertTrue(ref["source_xls"].endswith("_dp51.xls"), scenario)

    def test_canonical_json(self) -> None:
        canonical = json.dumps(self.data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        self.assertEqual(self.raw, canonical.encode("utf-8"))
        self.assertNotIn(b"\r\n", self.raw)


class TestUpstreamDpParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_data()

    def test_dp_reproduces_reference_cost_and_soc(self) -> None:
        refs = self.data["upstream_dp51_references"]
        for scenario, fault_hours in single.SINGLE_SCENARIOS:
            if scenario not in refs:
                continue
            ref = refs[scenario]
            result = single.solve_single_dp(
                self.data, fault_hours, n_steps=50, upstream_bug_compat=True
            )
            self.assertEqual(len(result["soc_end_of_hour"]), 24)
            for got, want in zip(result["soc_end_of_hour"], ref["soc_end_of_hour"]):
                self.assertAlmostEqual(got, float(want), delta=PARITY_ATOL, msg=scenario)
            self.assertAlmostEqual(
                result["total_cost_usd"], float(ref["total_cost_usd"]), delta=PARITY_ATOL, msg=scenario
            )
            self.assertEqual(result["max_power_violation_kw"], 0.0)
            self.assertEqual(result["max_soc_violation"], 0.0)
            self.assertEqual(result["terminal_soc_error"], 0.0)

    def test_reference_trajectory_audit_matches(self) -> None:
        refs = self.data["upstream_dp51_references"]
        for scenario, ref in refs.items():
            audit = single.evaluate_soc_trajectory_upstream(
                self.data,
                [float(v) for v in ref["soc_end_of_hour"]],
                [int(h) for h in ref["fault_hours_1based"]],
                upstream_bug_compat=True,
            )
            self.assertAlmostEqual(
                audit["total_cost_usd"], float(ref["total_cost_usd"]), delta=PARITY_ATOL, msg=scenario
            )
            self.assertEqual(audit["max_power_violation_kw"], 0.0)
            self.assertEqual(audit["max_soc_violation"], 0.0)
            self.assertEqual(audit["terminal_soc_error"], 0.0)

    def test_bug_flag_changes_policy(self) -> None:
        refs = self.data["upstream_dp51_references"]
        for scenario, fault_hours in single.SINGLE_SCENARIOS:
            if scenario not in refs:
                continue
            buggy = single.solve_single_dp(self.data, fault_hours, n_steps=50, upstream_bug_compat=True)
            fixed = single.solve_single_dp(self.data, fault_hours, n_steps=50, upstream_bug_compat=False)
            soc_diff = max(abs(a - b) for a, b in zip(buggy["soc_end_of_hour"], fixed["soc_end_of_hour"]))
            self.assertGreater(soc_diff, 0.01, scenario)
            self.assertGreater(fixed["total_cost_usd"], buggy["total_cost_usd"] + 0.01, scenario)

    def test_trajectory_length_validated(self) -> None:
        ref = self.data["upstream_dp51_references"]["fault_10_13"]
        with self.assertRaises(ValueError):
            single.evaluate_soc_trajectory_upstream(
                self.data,
                [float(v) for v in ref["soc_end_of_hour"][:-1]],
                [int(h) for h in ref["fault_hours_1based"]],
                upstream_bug_compat=True,
            )


class TestSingleMicrogridMilp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_data()
        cls.results = _single_results()

    def test_upstream_parity_not_worse_than_dp50(self) -> None:
        for scenario, bundle in self.results.items():
            self.assertLessEqual(
                bundle["parity"]["exact_nonlinear_cost_usd"],
                bundle["dp50"]["total_cost_usd"] + 1e-6,
                scenario,
            )

    def test_upstream_parity_within_half_percent_of_dp400(self) -> None:
        for scenario, bundle in self.results.items():
            rel = abs(
                bundle["parity"]["exact_nonlinear_cost_usd"] - bundle["dp400"]["total_cost_usd"]
            ) / max(abs(bundle["dp400"]["total_cost_usd"]), 1e-9)
            self.assertLessEqual(rel, 0.005, scenario)

    def test_engineering_not_below_upstream(self) -> None:
        for scenario, bundle in self.results.items():
            self.assertLessEqual(
                bundle["engineering"]["exact_nonlinear_cost_usd"],
                bundle["parity"]["exact_nonlinear_cost_usd"] + 1e-6,
                scenario,
            )

    def test_solutions_are_certified(self) -> None:
        for scenario, bundle in self.results.items():
            for mode in runner.SINGLE_MILP_MODES:
                sol = bundle["parity"] if mode == "upstream_parity" else bundle["engineering"]
                self.assertEqual(sol["status"], 0, f"{scenario}/{mode}")
                self.assertLessEqual(sol["max_constraint_violation"], 1e-5, f"{scenario}/{mode}")
                audit = single.verify_single_milp_solution(
                    self.data, bundle["fault_hours"], sol, mode=mode
                )
                self.assertLessEqual(audit["max_constraint_violation"], 1e-5)
                self.assertAlmostEqual(
                    audit["exact_nonlinear_cost_usd"], sol["exact_nonlinear_cost_usd"], delta=1e-9
                )
                self.assertEqual(sol["n_pwl_segments"], runner.SINGLE_PWL_SEGMENTS)
                self.assertIsNotNone(sol["certified_nonlinear_gap_pct"])
                self.assertLessEqual(sol["certified_nonlinear_gap_pct"], 0.5, f"{scenario}/{mode}")
                self.assertLessEqual(sol["solve_time_s"], runner.GATE_TIME_LIMIT_S)

    def test_pwl_envelope_error_is_bounded_and_measured(self) -> None:
        params = self.data["parameters"]
        a = float(params["dg_a_usd_per_kw2"])
        lo = float(params["min_dg_kw"])
        hi = float(params["max_dg_kw"])
        n = runner.SINGLE_PWL_SEGMENTS
        bound = single.pwl_max_error_usd_per_hour(a, lo, hi, n)
        self.assertAlmostEqual(bound, a * ((hi - lo) / n) ** 2 / 4.0, places=12)
        # The plan sketch's "< 5e-5 USD/hr" claim is not attainable with tangent cuts.
        self.assertGreater(bound, 5e-5)

        cuts = np.linspace(lo, hi, n + 1)
        grid = np.linspace(lo, hi, 4001)
        envelope = np.max(np.array([2.0 * a * x * (grid - x) + a * x * x for x in cuts]), axis=0)
        error = a * grid * grid - envelope
        self.assertGreaterEqual(float(error.min()), -1e-12)
        self.assertLessEqual(float(error.max()), bound + 1e-9)
        self.assertGreater(float(error.max()), 0.99 * bound)

        for scenario, bundle in self.results.items():
            for key in ("parity", "engineering"):
                sol = bundle[key]
                self.assertGreaterEqual(sol["pwl_approximation_gap_usd"], -1e-9, scenario)
                self.assertLessEqual(
                    sol["pwl_approximation_gap_usd"], sol["pwl_error_bound_usd"] + 1e-9, scenario
                )
                self.assertAlmostEqual(
                    sol["exact_nonlinear_cost_usd"] - sol["milp_objective_usd"],
                    sol["pwl_approximation_gap_usd"],
                    delta=1e-9,
                )

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            single.solve_single_milp(self.data, (10, 11), mode="not_a_mode")
        with self.assertRaises(ValueError):
            single.solve_single_milp(self.data, (10, 11), n_pwl_segments=3)
        with self.assertRaises(ValueError):
            single.solve_single_dp(self.data, (10, 11), n_steps=1)

    def test_verifier_rejects_crafted_violations(self) -> None:
        bundle = self.results["fault_10_13"]
        base = bundle["parity"]
        keys = (
            "soc_end_of_hour",
            "batt_charge_kw",
            "batt_discharge_kw",
            "from_grid_kw",
            "to_grid_kw",
            "dg_output_kw",
            "curtailment_kw",
            "dg_commit",
        )

        balance_broken = copy.deepcopy({key: base[key] for key in keys})
        balance_broken["from_grid_kw"][3] += 1.0
        with self.assertRaises(ValueError):
            single.verify_single_milp_solution(
                self.data, bundle["fault_hours"], balance_broken, mode="upstream_parity"
            )

        terminal_broken = copy.deepcopy({key: base[key] for key in keys})
        terminal_broken["soc_end_of_hour"][-1] += 0.05
        with self.assertRaises(ValueError):
            single.verify_single_milp_solution(
                self.data, bundle["fault_hours"], terminal_broken, mode="upstream_parity"
            )


class TestMmgUcGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_data()
        cls.inst_a = uc.generate_mmg_uc_instance(cls.data, 2, 24, 0)
        cls.inst_b = uc.generate_mmg_uc_instance(cls.data, 2, 24, 0)
        cls.inst_seed1 = uc.generate_mmg_uc_instance(cls.data, 2, 24, 1)
        cls.inst_multi = uc.generate_mmg_uc_instance(cls.data, 8, 24, 0)

    def test_deterministic_for_same_seed(self) -> None:
        for field in (
            "load_kw",
            "ren_kw",
            "feeder_cap_kw",
            "reserve_req_kw",
            "fault_mask",
            "peak_mask",
            "es_kwh",
            "dg_max_kw",
            "dg_ramp_kw",
        ):
            self.assertTrue(np.array_equal(getattr(self.inst_a, field), getattr(self.inst_b, field)), field)

    def test_different_seed_differs(self) -> None:
        self.assertFalse(np.array_equal(self.inst_a.load_kw, self.inst_seed1.load_kw))
        self.assertFalse(np.array_equal(self.inst_a.dg_max_kw, self.inst_seed1.dg_max_kw))

    def test_restored_generator_ranges(self) -> None:
        self.assertEqual(uc.LOAD_SCALE_RANGE, (0.80, 1.25))
        self.assertEqual(uc.REN_SCALE_RANGE, (0.75, 1.25))
        self.assertEqual(uc.BESS_KWH_RANGE, (120.0, 200.0))
        self.assertEqual(uc.DG_MIN_KW_RANGE, (25.0, 35.0))
        self.assertEqual(uc.DG_MAX_KW_RANGE, (85.0, 115.0))
        self.assertEqual(uc.DG_STARTUP_USD_RANGE, (4.0, 8.0))
        self.assertEqual(uc.DG_SHUTDOWN_USD_RANGE, (1.5, 3.0))
        self.assertEqual(uc.DG_RAMP_KW, 35.0)
        self.assertEqual(uc.SPINNING_RESERVE_FRAC, 0.15)
        self.assertEqual(uc.FEEDER_CAP_LOAD_FRAC, 0.55)

        for inst in (self.inst_a, self.inst_multi, uc.generate_mmg_uc_instance(self.data, 32, 168, 0)):
            self.assertTrue(np.all(inst.es_kwh >= 120.0), inst.es_kwh)
            self.assertTrue(np.all(inst.es_kwh <= 200.0), inst.es_kwh)
            self.assertTrue(np.all(inst.dg_min_kw >= 25.0), inst.dg_min_kw)
            self.assertTrue(np.all(inst.dg_min_kw <= 35.0), inst.dg_min_kw)
            self.assertTrue(np.all(inst.dg_max_kw >= 85.0), inst.dg_max_kw)
            self.assertTrue(np.all(inst.dg_max_kw <= 115.0), inst.dg_max_kw)
            self.assertTrue(np.all(inst.dg_su_usd >= 4.0), inst.dg_su_usd)
            self.assertTrue(np.all(inst.dg_su_usd <= 8.0), inst.dg_su_usd)
            self.assertTrue(np.all(inst.dg_sd_usd >= 1.5), inst.dg_sd_usd)
            self.assertTrue(np.all(inst.dg_sd_usd <= 3.0), inst.dg_sd_usd)
            self.assertTrue(np.allclose(inst.dg_ramp_kw, uc.DG_RAMP_KW), inst.dg_ramp_kw)
            self.assertTrue(np.all(inst.dg_max_kw >= inst.dg_min_kw))
            self.assertEqual(inst.min_up_hours, 3)
            self.assertEqual(inst.min_down_hours, 2)
            self.assertTrue(np.allclose(inst.pmax_batt_kw, np.round(0.18 * inst.es_kwh, 1)))

            load_ratio = inst.load_kw.max(axis=1) / 90.0
            ren_ratio = inst.ren_kw.max(axis=1) / 90.0
            self.assertTrue(np.all(load_ratio >= 0.80 * 0.93 * 0.97 - 1e-9), load_ratio)
            self.assertTrue(np.all(load_ratio <= 1.25 * 1.07 * 1.03 + 1e-9), load_ratio)
            self.assertTrue(np.all(ren_ratio >= 0.75 * 0.75 - 1e-9), ren_ratio)
            self.assertTrue(np.all(ren_ratio <= 1.25 * 1.15 + 1e-9), ren_ratio)

    def test_shapes_and_feeder_and_reserve_protocol(self) -> None:
        inst = self.inst_multi
        self.assertEqual(inst.load_kw.shape, (8, 24))
        self.assertEqual(inst.ren_kw.shape, (8, 24))
        self.assertEqual(inst.fault_mask.shape, (24,))
        self.assertEqual(inst.fault_mask.dtype, np.dtype(bool))
        self.assertEqual(inst.peak_mask.shape, (24,))
        self.assertTrue(np.any(inst.fault_mask))
        self.assertFalse(np.all(inst.fault_mask))
        self.assertFalse(np.any(inst.fault_mask[0:9]))

        # Feeder cap: zero while islanded, 0.55 * sum_m peak net load during peak hours,
        # design rating (sum_m peak net load) otherwise.
        net = np.where(inst.fault_mask[None, :], 0.0, np.maximum(0.0, inst.load_kw - inst.ren_kw))
        peak_net_load = net.max(axis=1)
        thermal = float(np.sum(peak_net_load))
        self.assertTrue(np.allclose(inst.peak_net_load_kw, peak_net_load))
        expected_cap = np.where(
            inst.fault_mask,
            0.0,
            np.where(inst.peak_mask, 0.55 * thermal, thermal),
        )
        self.assertTrue(np.allclose(inst.feeder_cap_kw, np.round(expected_cap, 1)))
        self.assertTrue(np.all(inst.feeder_cap_kw[inst.fault_mask] == 0.0))
        self.assertTrue(np.any(inst.peak_mask & ~inst.fault_mask))
        peak_caps = inst.feeder_cap_kw[inst.peak_mask & ~inst.fault_mask]
        self.assertTrue(np.allclose(peak_caps, np.round(0.55 * thermal, 1)))

        # Peak hours are per-day: grid-connected hours with aggregate positive net load >= 80%
        # of that day's maximum, so every non-fault day has at least one peak hour.
        agg_net = np.sum(np.maximum(0.0, inst.load_kw - inst.ren_kw), axis=0)
        expected_peak = np.zeros(24, dtype=bool)
        for start in range(0, 24, 24):
            eligible = ~inst.fault_mask[start : start + 24]
            reference = float(np.max(agg_net[start : start + 24][eligible]))
            expected_peak[start : start + 24] = eligible & (agg_net[start : start + 24] >= 0.80 * reference - 1e-12)
        self.assertTrue(np.array_equal(inst.peak_mask, expected_peak))
        argmax_hour = int(np.argmax(np.where(~inst.fault_mask, agg_net, -np.inf)))
        self.assertTrue(bool(inst.peak_mask[argmax_hour]))

        # Spinning reserve: ceiling of 15% of gross load in fault hours at 0.1 kW resolution,
        # zero otherwise; strictly positive in every fault hour.
        gross_load = np.sum(inst.load_kw, axis=0)
        expected_reserve = np.where(
            inst.fault_mask, np.ceil(uc.SPINNING_RESERVE_FRAC * gross_load * 10.0 - 1e-9) / 10.0, 0.0
        )
        self.assertTrue(np.allclose(inst.reserve_req_kw, expected_reserve))
        self.assertTrue(np.all(inst.reserve_req_kw[~inst.fault_mask] == 0.0))
        self.assertGreater(float(np.sum(inst.reserve_req_kw)), 0.0)
        self.assertTrue(np.all(inst.reserve_req_kw[inst.fault_mask] > 0.0))

        self.assertTrue(np.all(inst.soc_end_min <= inst.soc_init))
        self.assertTrue(np.allclose(inst.price_sell, uc.FEED_IN_TARIFF_RATIO * inst.price_buy))
        self.assertTrue(np.allclose(inst.load_kw, np.round(inst.load_kw, 1)))
        self.assertTrue(np.allclose(inst.ren_kw, np.round(inst.ren_kw, 1)))
        self.assertEqual(inst.tie_limit_kw, uc.TIE_LIMIT_KW)

    def test_peak_hours_cover_every_day(self) -> None:
        for horizon_hours in (72, 168):
            inst = uc.generate_mmg_uc_instance(self.data, 2, horizon_hours, 0)
            agg_net = np.sum(np.maximum(0.0, inst.load_kw - inst.ren_kw), axis=0)
            expected_peak = np.zeros(horizon_hours, dtype=bool)
            for d in range(horizon_hours // 24):
                day_slice = slice(24 * d, 24 * (d + 1))
                self.assertTrue(
                    bool(np.any(inst.peak_mask[day_slice])),
                    f"T={horizon_hours} day {d} has no peak hour",
                )
                eligible = ~inst.fault_mask[day_slice]
                reference = float(np.max(agg_net[day_slice][eligible]))
                expected_peak[day_slice] = (
                    eligible & (agg_net[day_slice] >= uc.PEAK_HOUR_NET_LOAD_FRAC * reference - 1e-12)
                )
            # Peak hours are recomputed per calendar day, not by one horizon-wide threshold.
            self.assertTrue(np.array_equal(inst.peak_mask, expected_peak))
            # Every peak hour is grid-connected and carries the 0.55 cap.
            self.assertFalse(bool(np.any(inst.peak_mask & inst.fault_mask)))
            thermal = float(np.sum(inst.peak_net_load_kw))
            self.assertTrue(
                np.allclose(
                    inst.feeder_cap_kw[inst.peak_mask], np.round(0.55 * thermal, 1)
                )
            )

    def test_restored_islanding_windows_and_uc_constants(self) -> None:
        for horizon_hours in (24, 72, 168):
            inst = uc.generate_mmg_uc_instance(self.data, 2, horizon_hours, 0)
            expected_fault = np.zeros(horizon_hours, dtype=bool)
            for d in range(horizon_hours // 24):
                if d % 2 == 0:
                    expected_fault[24 * d + 9 : 24 * d + 13] = True
                    expected_fault[24 * d + 17 : 24 * d + 19] = True
                else:
                    expected_fault[24 * d + 14 : 24 * d + 18] = True
            self.assertTrue(np.array_equal(inst.fault_mask, expected_fault), horizon_hours)
            self.assertTrue(np.allclose(inst.dg_ramp_kw, 35.0))
            self.assertEqual(inst.min_up_hours, 3)
            self.assertEqual(inst.min_down_hours, 2)
            self.assertTrue(np.all((inst.soc_init >= 0.40) & (inst.soc_init <= 0.60)))
            self.assertTrue(np.allclose(inst.soc_end_min, 0.20))
            self.assertEqual(inst.eta_ch, 0.9)
            self.assertEqual(inst.eta_dis, 0.9)
            self.assertEqual(inst.soc_min, 0.1)
            self.assertEqual(inst.soc_max, 0.9)
            self.assertTrue(np.allclose(inst.load_kw, np.round(inst.load_kw, 1)))
            self.assertTrue(np.allclose(inst.ren_kw, np.round(inst.ren_kw, 1)))
            self.assertTrue(np.all(inst.reserve_req_kw[inst.fault_mask] > 0.0))
            self.assertTrue(np.all(inst.reserve_req_kw[~inst.fault_mask] == 0.0))

    def test_multi_day_horizons(self) -> None:
        for horizon_hours in (72, 168):
            inst = uc.generate_mmg_uc_instance(self.data, 2, horizon_hours, 0)
            self.assertEqual(inst.load_kw.shape, (2, horizon_hours))
            self.assertEqual(inst.ren_kw.shape, (2, horizon_hours))
            self.assertEqual(inst.fault_mask.shape, (horizon_hours,))
            self.assertEqual(inst.peak_mask.shape, (horizon_hours,))
            self.assertEqual(inst.price_buy.shape, (horizon_hours,))
            self.assertEqual(len(inst.reserve_req_kw), horizon_hours)
            n_days = horizon_hours // 24
            for d in range(n_days):
                self.assertTrue(np.any(inst.fault_mask[24 * d : 24 * (d + 1)]), f"day {d}")
                self.assertTrue(np.any(inst.peak_mask[24 * d : 24 * (d + 1)]), f"day {d}")
            self.assertTrue(np.all(inst.feeder_cap_kw[inst.fault_mask] == 0.0))
            self.assertTrue(np.all(inst.reserve_req_kw[~inst.fault_mask] == 0.0))
            self.assertTrue(np.all(inst.peak_net_load_kw > 0.0))

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, 0, 24, 0)
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, True, 24, 0)
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, 1, 25, 0)
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, 1, 20, 0)
        inst = self.inst_a
        with self.assertRaises(ValueError):
            uc.solve_mmg_uc_highs(inst, n_pwl_segments=1)
        with self.assertRaises(ValueError):
            uc.solve_mmg_uc_cpsat(inst, n_pwl_segments=1)


class TestMmgUcVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.inst = _synth_instance()

    def _verify(self, sol: dict, inst: uc.MMGUCInstance | None = None) -> dict:
        return uc.verify_mmg_uc_solution(self.inst if inst is None else inst, sol)

    def test_all_zero_schedule_is_feasible(self) -> None:
        audit = self._verify(_synth_solution(self.inst))
        self.assertLessEqual(audit["max_constraint_violation"], 1e-9)

    def test_rejects_microgrid_power_balance(self) -> None:
        sol = _synth_solution(self.inst)
        sol["p_curt"][0, 0] = 1.0
        with self.assertRaises(ValueError):
            self._verify(sol)

    def test_rejects_community_bus_balance(self) -> None:
        sol = _synth_solution(self.inst)
        sol["p_grid_imp"][0] = 1.0
        with self.assertRaises(ValueError):
            self._verify(sol)

    def test_rejects_soc_dynamics(self) -> None:
        sol = _synth_solution(self.inst)
        sol["soc"][0, 1] += 0.01
        with self.assertRaises(ValueError):
            self._verify(sol)

    def test_rejects_feeder_capacity(self) -> None:
        sol = _synth_solution(self.inst)
        sol["p_tie_imp"][0, 0] = 101.0
        sol["p_curt"][0, 0] = 101.0
        sol["p_grid_imp"][0] = 101.0
        with self.assertRaises(ValueError):
            self._verify(sol)

    def test_rejects_spinning_reserve_shortfall(self) -> None:
        faulting = copy.deepcopy(self.inst)
        object.__setattr__(faulting, "fault_mask", np.array([True, False, False, False]))
        # 40 kW required: no DG committed (0 headroom) and the battery can only offer 25 kW.
        object.__setattr__(faulting, "reserve_req_kw", np.array([40.0, 0.0, 0.0, 0.0]))
        object.__setattr__(faulting, "feeder_cap_kw", np.array([0.0, 100.0, 100.0, 100.0]))
        synth = _synth_solution(faulting)
        availability = uc.battery_discharge_availability_kw(faulting, synth["soc"], synth["p_dis"])
        self.assertLessEqual(float(availability.max()), 25.0)
        with self.assertRaises(ValueError):
            uc.verify_mmg_uc_solution(faulting, _synth_solution(faulting))

    def test_reserve_availability_never_double_counts_discharge(self) -> None:
        """avail = min(pmax - p_dis, energy - p_dis) so p_dis + avail never exceeds either cap."""
        inst = copy.deepcopy(self.inst)
        soc = np.tile(inst.soc_init[:, None], (1, inst.horizon_hours + 1))
        energy_avail = np.maximum(0.0, soc[:, :-1] - inst.soc_min) * inst.es_kwh[:, None] * inst.eta_dis
        for p_dis_kw in (0.0, 10.0, 25.0):
            p_dis = np.full((inst.n_microgrids, inst.horizon_hours), p_dis_kw)
            avail = uc.battery_discharge_availability_kw(inst, soc, p_dis)
            expected = np.minimum(
                np.maximum(0.0, inst.pmax_batt_kw[:, None] - p_dis),
                np.maximum(0.0, energy_avail - p_dis),
            )
            self.assertTrue(np.allclose(avail, expected), p_dis_kw)
            self.assertTrue(
                np.all(p_dis + avail <= inst.pmax_batt_kw[:, None] + 1e-12),
                p_dis_kw,
            )
            self.assertTrue(
                np.all(p_dis + avail <= energy_avail + 1e-12),
                p_dis_kw,
            )
        full = np.full((inst.n_microgrids, inst.horizon_hours), 25.0)
        self.assertTrue(np.allclose(uc.battery_discharge_availability_kw(inst, soc, full), 0.0))
        # Energy headroom, not the power rating, binds when SOC is close to soc_min.
        low_soc = np.full((inst.n_microgrids, inst.horizon_hours + 1), inst.soc_min + 0.02)
        low_avail = uc.battery_discharge_availability_kw(
            inst, low_soc, np.zeros((inst.n_microgrids, inst.horizon_hours))
        )
        low_energy = 0.02 * inst.es_kwh[:, None] * inst.eta_dis * np.ones((1, inst.horizon_hours))
        self.assertTrue(np.allclose(low_avail, low_energy))
        self.assertTrue(np.all(low_avail < inst.pmax_batt_kw[:, None]))

    def test_reserve_availability_reduced_by_concurrent_discharge_under_energy_cap(self) -> None:
        """Near soc_min, concurrent discharge must reduce reserve below the remaining energy."""
        inst = copy.deepcopy(self.inst)
        soc = np.full((inst.n_microgrids, inst.horizon_hours + 1), inst.soc_min + 0.02)
        energy_avail = 0.02 * inst.es_kwh[:, None] * inst.eta_dis
        idle = uc.battery_discharge_availability_kw(
            inst, soc, np.zeros((inst.n_microgrids, inst.horizon_hours))
        )
        p_dis = np.full((inst.n_microgrids, inst.horizon_hours), 1.0)
        discharged = uc.battery_discharge_availability_kw(inst, soc, p_dis)
        self.assertTrue(np.allclose(idle, energy_avail))
        self.assertTrue(np.allclose(discharged, energy_avail - 1.0))
        self.assertTrue(np.all(p_dis + discharged <= energy_avail + 1e-12))
        # At the energy rating no reserve remains even though the power rating is much larger.
        p_dis_full = np.full((inst.n_microgrids, inst.horizon_hours), float(energy_avail[0, 0]))
        self.assertTrue(
            np.allclose(
                uc.battery_discharge_availability_kw(inst, soc, p_dis_full), 0.0, atol=1e-12
            )
        )

    def test_reserve_availability_reduced_by_concurrent_discharge_under_power_cap(self) -> None:
        """At high SOC the power rating binds, and concurrent discharge still subtracts from it."""
        inst = copy.deepcopy(self.inst)
        soc = np.full((inst.n_microgrids, inst.horizon_hours + 1), inst.soc_max)
        p_dis = np.full((inst.n_microgrids, inst.horizon_hours), 20.0)
        avail = uc.battery_discharge_availability_kw(inst, soc, p_dis)
        self.assertTrue(np.allclose(avail, inst.pmax_batt_kw[:, None] - p_dis))
        self.assertTrue(np.all(p_dis + avail <= inst.pmax_batt_kw[:, None] + 1e-12))

    def test_rejects_reserve_built_on_already_discharged_power(self) -> None:
        """A schedule that discharges at the rating cannot also claim that power as reserve."""
        inst = copy.deepcopy(self.inst)
        object.__setattr__(inst, "fault_mask", np.array([True, False, False, False]))
        object.__setattr__(inst, "feeder_cap_kw", np.array([0.0, 100.0, 100.0, 100.0]))
        sol = _synth_solution(inst)
        # Discharge at the 25 kW rating, curtailing the surplus, with DG off.
        sol["p_dis"][0, 0] = 25.0
        soc_after = inst.soc_init[0] - (25.0 / inst.eta_dis) / inst.es_kwh[0]
        sol["soc"][0, 1:] = soc_after
        sol["p_curt"][0, 0] = 25.0
        # With no reserve requirement the schedule is otherwise valid, isolating the reserve rule.
        no_reserve = copy.deepcopy(inst)
        object.__setattr__(no_reserve, "reserve_req_kw", np.zeros(4))
        audit = uc.verify_mmg_uc_solution(no_reserve, sol)
        self.assertLessEqual(audit["max_constraint_violation"], 1e-9)
        object.__setattr__(inst, "reserve_req_kw", np.array([20.0, 0.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            uc.verify_mmg_uc_solution(inst, sol)

    def test_battery_availability_counts_toward_reserve(self) -> None:
        faulting = copy.deepcopy(self.inst)
        object.__setattr__(faulting, "fault_mask", np.array([True, False, False, False]))
        object.__setattr__(faulting, "reserve_req_kw", np.array([20.0, 0.0, 0.0, 0.0]))
        object.__setattr__(faulting, "feeder_cap_kw", np.array([0.0, 100.0, 100.0, 100.0]))
        audit = uc.verify_mmg_uc_solution(faulting, _synth_solution(faulting))
        self.assertLessEqual(audit["max_constraint_violation"], 1e-9)

    def test_dg_headroom_counts_toward_reserve(self) -> None:
        inst = copy.deepcopy(self.inst)
        object.__setattr__(inst, "fault_mask", np.array([True, False, False, False]))
        object.__setattr__(inst, "reserve_req_kw", np.array([90.0, 0.0, 0.0, 0.0]))
        object.__setattr__(inst, "feeder_cap_kw", np.array([0.0, 100.0, 100.0, 100.0]))
        sol = _synth_solution(inst)
        # DG on at minimum output: headroom 110 - 30 = 80 kW plus 25 kW battery availability.
        sol["u"][0, :] = [1.0, 1.0, 1.0, 0.0]
        sol["v"][0, :] = [1.0, 0.0, 0.0, 0.0]
        sol["w"][0, :] = [0.0, 0.0, 0.0, 1.0]
        sol["p_dg"][0, :] = [30.0, 30.0, 30.0, 0.0]
        sol["p_curt"][0, :] = [30.0, 30.0, 30.0, 0.0]
        audit = uc.verify_mmg_uc_solution(inst, sol)
        self.assertLessEqual(audit["max_constraint_violation"], 1e-9)

        without_dg = _synth_solution(inst)
        with self.assertRaises(ValueError):
            uc.verify_mmg_uc_solution(inst, without_dg)

    def test_rejects_simultaneous_charge_discharge(self) -> None:
        sol = _synth_solution(self.inst)
        power = 0.5
        sol["p_ch"][0, 0] = power
        sol["p_dis"][0, 0] = power
        sol["soc"][0, 1] = 0.5 + (0.9 * power - power / 0.9) / 150.0
        with self.assertRaises(ValueError) as ctx:
            self._verify(sol)
        self.assertIn("violation", str(ctx.exception))

    def test_rejects_min_up_time(self) -> None:
        sol = _synth_solution(self.inst)
        sol["u"][0, :] = [1.0, 1.0, 0.0, 0.0]
        sol["v"][0, :] = [1.0, 0.0, 0.0, 0.0]
        sol["w"][0, :] = [0.0, 0.0, 1.0, 0.0]
        sol["p_dg"][0, :] = [30.0, 30.0, 0.0, 0.0]
        with self.assertRaises(ValueError) as ctx:
            self._verify(sol)
        self.assertIn("Min up-time", str(ctx.exception))

    def test_rejects_ramp_limit(self) -> None:
        sol = _synth_solution(self.inst)
        sol["u"][0, :] = 1.0
        sol["v"][0, :] = [1.0, 0.0, 0.0, 0.0]
        sol["p_dg"][0, :] = [30.0, 110.0, 110.0, 110.0]
        with self.assertRaises(ValueError) as ctx:
            self._verify(sol)
        self.assertIn("violation", str(ctx.exception))

    def test_rejects_simultaneous_start_and_shutdown(self) -> None:
        sol = _synth_solution(self.inst)
        sol["u"][0, :] = [1.0, 1.0, 0.0, 0.0]
        sol["v"][0, :] = [1.0, 1.0, 0.0, 0.0]
        sol["w"][0, :] = [0.0, 1.0, 1.0, 0.0]
        sol["p_dg"][0, :] = [30.0, 30.0, 0.0, 0.0]
        with self.assertRaises(ValueError) as ctx:
            self._verify(sol)
        self.assertIn("Simultaneous startup and shutdown", str(ctx.exception))

    def test_rejects_non_binary_commitment(self) -> None:
        sol = _synth_solution(self.inst)
        sol["u"][0, 0] = 2.0
        with self.assertRaises(ValueError) as ctx:
            self._verify(sol)
        self.assertIn("Non-binary", str(ctx.exception))


class TestMmgUcHighs(unittest.TestCase):
    def test_m1_solved_and_verified(self) -> None:
        res = _mmg_highs(1, 0)
        self.assertEqual(res["status"], 0)
        self.assertTrue(res["optimal"])
        self.assertTrue(res["has_incumbent"])
        self.assertLessEqual(res["max_constraint_violation"], 1e-4)
        self.assertGreater(res["exact_nonlinear_cost_usd"], 0.0)
        self.assertEqual(res["n_pwl_segments"], runner.MMG_PWL_SEGMENTS)
        self.assertIsNotNone(res["certified_nonlinear_gap_pct"])
        self.assertLessEqual(res["certified_nonlinear_gap_pct"], runner.GATE_TARGET_CERTIFIED_GAP_PCT)
        self.assertLessEqual(res["solve_time_s"], runner.GATE_TIME_LIMIT_S)
        self.assertLessEqual(res["build_time_s"], res["wall_time_s"] + 1e-9)
        self.assertLessEqual(res["solve_time_s"], res["wall_time_s"] + 1e-9)

    def test_m4_solved_and_verified(self) -> None:
        res = _mmg_highs(4, 0)
        self.assertEqual(res["status"], 0)
        self.assertTrue(res["optimal"])
        self.assertLessEqual(res["max_constraint_violation"], 1e-4)
        self.assertLessEqual(res["certified_nonlinear_gap_pct"], runner.GATE_TARGET_CERTIFIED_GAP_PCT)

    def test_measured_pwl_gap_within_analytic_bound(self) -> None:
        res = _mmg_highs(1, 0)
        self.assertGreaterEqual(res["pwl_approximation_gap_usd"], -1e-6)
        self.assertLessEqual(res["pwl_approximation_gap_usd"], res["pwl_error_bound_usd"] + 1e-6)
        self.assertAlmostEqual(
            res["exact_nonlinear_cost_usd"] - res["milp_objective_usd"],
            res["pwl_approximation_gap_usd"],
            delta=1e-9,
        )

    def test_certified_gap_is_not_the_raw_solver_gap(self) -> None:
        res = _mmg_highs(1, 0)
        expected = runner._gate_targets(res)
        self.assertEqual(expected["gap_meets_target"], res["certified_nonlinear_gap_pct"] <= 0.5)
        self.assertIn("solver_mip_gap_pct", res)
        self.assertIn("certified_nonlinear_gap_pct", res)


class TestCpSatSettingsAndSolve(unittest.TestCase):
    def test_configured_settings_are_the_approved_ones(self) -> None:
        """Every solver entry point is driven by the approved constants, never hardcoded values."""
        self.assertEqual(runner.GATE_TIME_LIMIT_S, 60.0)
        self.assertEqual(runner.MMG_TIME_LIMIT_S, 60.0)
        self.assertEqual(runner.SINGLE_MILP_TIME_LIMIT_S, 60.0)
        self.assertEqual(runner.MMG_MIP_REL_GAP, 1e-4)
        self.assertEqual(runner.SINGLE_MIP_REL_GAP, 1e-4)
        self.assertEqual(runner.GATE_TARGET_CERTIFIED_GAP_PCT, 0.50)
        self.assertEqual(uc.MMG_PWL_SEGMENTS, 24)
        self.assertEqual(runner.MMG_PWL_SEGMENTS, 24)
        self.assertEqual(single.SINGLE_PWL_SEGMENTS, 24)
        self.assertEqual(runner.SINGLE_PWL_SEGMENTS, 24)
        self.assertEqual(uc.CPSAT_POWER_UNIT_KW, 0.1)
        self.assertEqual(uc.CPSAT_APPROVED_COST_UNIT_USD, 1e-3)
        self.assertEqual(uc.CPSAT_OBJECTIVE_UNIT_USD, 1e-9)
        self.assertTrue(uc.CPSAT_OBJECTIVE_UNIT_NOTE)
        self.assertFalse(hasattr(uc, "CPSAT_COST_UNIT_USD"))
        self.assertFalse(hasattr(uc, "CPSAT_OBJECTIVE_SCALE"))
        self.assertFalse(hasattr(runner, "GATE_TIMER_ALLOWANCE_S"))
        self.assertFalse(hasattr(runner, "GATE_MAX_SOLVE_TIME_S"))
        solver = uc.build_cpsat_solver(runner.MMG_TIME_LIMIT_S)
        self.assertEqual(solver.parameters.max_time_in_seconds, runner.MMG_TIME_LIMIT_S)
        self.assertEqual(solver.parameters.num_search_workers, 1)

    def test_solver_uses_single_worker_and_fixed_seed(self) -> None:
        solver = uc.build_cpsat_solver(runner.MMG_TIME_LIMIT_S)
        self.assertEqual(solver.parameters.num_search_workers, 1)
        self.assertEqual(uc.CPSAT_NUM_SEARCH_WORKERS, 1)
        self.assertEqual(solver.parameters.random_seed, uc.CPSAT_RANDOM_SEED)
        self.assertEqual(solver.parameters.max_time_in_seconds, runner.MMG_TIME_LIMIT_S)
        self.assertEqual(uc.CPSAT_POWER_UNIT_KW, 0.1)
        self.assertEqual(uc.CPSAT_RELATIVE_GAP_LIMIT, 1e-4)
        self.assertFalse(solver.parameters.interleave_search)

    def test_objective_unit_is_declared_and_justified(self) -> None:
        """The solved cost unit must be declared, and millidollar coefficients shown to be unusable."""
        prices = np.asarray(load_data()["profiles"]["hourly_price_168h_usd_per_kwh"], dtype=np.float64)
        at_actual = uc.cpsat_tariff_quantization(prices, unit_usd=uc.CPSAT_OBJECTIVE_UNIT_USD)
        at_approved = uc.cpsat_tariff_quantization(prices, unit_usd=uc.CPSAT_APPROVED_COST_UNIT_USD)
        self.assertLessEqual(at_actual["max_relative_quantization"], 1e-6)
        self.assertGreaterEqual(at_approved["max_relative_quantization"], 0.05)
        self.assertIn("1e-9", uc.CPSAT_OBJECTIVE_UNIT_NOTE)
        self.assertIn("1e-3", uc.CPSAT_OBJECTIVE_UNIT_NOTE)
        self.assertIn("0.50%", uc.CPSAT_OBJECTIVE_UNIT_NOTE)
        record = _mmg_run_record(1, 24, 0, "ortools_cpsat")
        std = runner._standardize_cpsat_record(
            {
                **record,
                "has_incumbent": True,
                "objective_unit_usd": uc.CPSAT_OBJECTIVE_UNIT_USD,
                "power_unit_kw": uc.CPSAT_POWER_UNIT_KW,
            }
        )
        self.assertEqual(std["objective_unit_usd"], uc.CPSAT_OBJECTIVE_UNIT_USD)
        self.assertEqual(std["objective_unit_usd"], 1e-9)
        self.assertNotEqual(std["objective_unit_usd"], uc.CPSAT_APPROVED_COST_UNIT_USD)
        cfg = _synthetic_receipt()["config"]["mmg"]["cpsat_solver_options"]
        self.assertEqual(cfg["objective_unit_usd"], 1e-9)
        self.assertEqual(cfg["approved_cost_unit_usd"], 1e-3)
        self.assertTrue(cfg["objective_unit_note"].strip())
        self.assertEqual(cfg["num_search_workers"], 1)

    def test_m1_cpsat_record_is_well_formed_and_fail_closed(self) -> None:
        res = _mmg_cpsat(1, 0)
        self.assertEqual(res["n_pwl_segments"], runner.MMG_PWL_SEGMENTS)
        self.assertEqual(res["power_unit_kw"], 0.1)
        self.assertEqual(res["objective_unit_usd"], 1e-9)
        self.assertEqual(res["objective_unit_usd"], uc.CPSAT_OBJECTIVE_UNIT_USD)
        self.assertNotEqual(res["objective_unit_usd"], uc.CPSAT_APPROVED_COST_UNIT_USD)
        self.assertLessEqual(res["solve_time_s"], runner.MMG_TIME_LIMIT_S)
        if res["has_incumbent"]:
            self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))
            self.assertLessEqual(res["max_constraint_violation"], 1e-3)
            self.assertIsNotNone(res["exact_nonlinear_cost_usd"])
            self.assertIsNotNone(res["certified_nonlinear_gap_pct"])
            highs = _mmg_highs(1, 0)
            rel = abs(res["exact_nonlinear_cost_usd"] - highs["exact_nonlinear_cost_usd"]) / max(
                abs(highs["exact_nonlinear_cost_usd"]), 1e-9
            )
            self.assertLessEqual(rel, 0.005, f"M=1 relative cost gap {rel:.6f}")
        else:
            self.assertIn(res["status"], ("UNKNOWN", "INFEASIBLE", "MODEL_INVALID"))
            self.assertIsNone(res["certified_nonlinear_gap_pct"])
            self.assertIsNone(res["exact_nonlinear_cost_usd"])
            self.assertFalse(runner._gate_targets(res)["meets_gate_target"])


class TestGateSemantics(unittest.TestCase):
    def _instance_point(self, *, solver_gaps, solver_times, run_cpsat=False):
        solvers = []
        for solver, gap, solve_s in zip(
            (["scipy_highs_milp", "ortools_cpsat"] if run_cpsat else ["scipy_highs_milp"]),
            solver_gaps,
            solver_times,
        ):
            record = runner._with_gate_targets(
                {
                    "solver": solver,
                    "status": "OPTIMAL" if solver == "ortools_cpsat" else 0,
                    "optimal": True,
                    "has_incumbent": gap is not None,
                    "certified_nonlinear_gap_pct": gap,
                    "solve_time_s": solve_s,
                }
            )
            solvers.append(record)
        item = {
            "seed": 0,
            "instance_meets_target": any(record["meets_gate_target"] for record in solvers),
            "solvers": [
                {
                    "solver": record["solver"],
                    "status": record["status"],
                    "optimal": record["optimal"],
                    "has_incumbent": record["has_incumbent"],
                    "certified_nonlinear_gap_pct": record["certified_nonlinear_gap_pct"],
                    "solver_mip_gap_pct": None,
                    "exact_nonlinear_cost_usd": 1.0 if record["has_incumbent"] else None,
                    "gap_meets_target": record["gap_meets_target"],
                    "latency_meets_target": record["latency_meets_target"],
                    "meets_gate_target": record["meets_gate_target"],
                    "solve_time_s": record["solve_time_s"],
                    "wall_time_s": 1.0,
                }
                for record in solvers
            ],
        }
        return item

    def test_uniform_criterion_flags(self) -> None:
        passing = runner._with_gate_targets(
            {"certified_nonlinear_gap_pct": 0.4999, "solve_time_s": 59.9, "has_incumbent": True}
        )
        self.assertTrue(passing["gap_meets_target"])
        self.assertTrue(passing["latency_meets_target"])
        self.assertTrue(passing["meets_gate_target"])

        exact_budget = runner._with_gate_targets(
            {"certified_nonlinear_gap_pct": 0.10, "solve_time_s": 60.0, "has_incumbent": True}
        )
        self.assertTrue(exact_budget["latency_meets_target"])
        self.assertTrue(exact_budget["meets_gate_target"])

        # No grace period: a full-limit run measured just above 60 s fails the latency criterion
        # even though it certifies the gap, and that failure can trigger escalation.
        just_over_budget = runner._with_gate_targets(
            {"certified_nonlinear_gap_pct": 0.10, "solve_time_s": 60.0001, "has_incumbent": True}
        )
        self.assertTrue(just_over_budget["gap_meets_target"])
        self.assertFalse(just_over_budget["latency_meets_target"])
        self.assertFalse(just_over_budget["meets_gate_target"])

        slow = runner._with_gate_targets(
            {"certified_nonlinear_gap_pct": 0.10, "solve_time_s": 62.5, "has_incumbent": True}
        )
        self.assertTrue(slow["gap_meets_target"])
        self.assertFalse(slow["latency_meets_target"])
        self.assertFalse(slow["meets_gate_target"])

        wide = runner._with_gate_targets(
            {"certified_nonlinear_gap_pct": 0.6, "solve_time_s": 1.0, "has_incumbent": True}
        )
        self.assertFalse(wide["gap_meets_target"])
        self.assertTrue(wide["latency_meets_target"])
        self.assertFalse(wide["meets_gate_target"])

        no_incumbent = runner._with_gate_targets(
            {"certified_nonlinear_gap_pct": None, "solve_time_s": 1.0, "has_incumbent": False}
        )
        self.assertFalse(no_incumbent["gap_meets_target"])
        self.assertFalse(no_incumbent["meets_gate_target"])

    def test_time_limit_run_can_still_pass(self) -> None:
        """A run that certifies the gap inside the budget passes even at its own time limit."""
        record = runner._with_gate_targets(
            {
                "certified_nonlinear_gap_pct": 0.30,
                "solve_time_s": 60.0,
                "has_incumbent": True,
                "status": "TIME_LIMIT",
            }
        )
        self.assertTrue(record["meets_gate_target"])

        # The same run measured beyond the budget (even by 0.0001 s) fails honestly.
        over = runner._with_gate_targets(
            {
                "certified_nonlinear_gap_pct": 0.30,
                "solve_time_s": 60.0001,
                "has_incumbent": True,
                "status": "TIME_LIMIT",
            }
        )
        self.assertFalse(over["meets_gate_target"])

    def test_raw_solver_gap_does_not_decide_the_gate(self) -> None:
        record = runner._with_gate_targets(
            {
                "certified_nonlinear_gap_pct": 0.05,
                "solver_mip_gap_pct": 5.0,
                "solve_time_s": 2.0,
                "has_incumbent": True,
            }
        )
        self.assertTrue(record["meets_gate_target"])

    def test_any_instance_escalates(self) -> None:
        receipt = _synthetic_receipt()
        point = receipt["mmg_uc"]["grid"][0]
        failing = self._instance_point(solver_gaps=[0.8, 0.9], solver_times=[1.0, 1.0], run_cpsat=True)
        point["instance_results"][0] = failing
        for run in receipt["mmg_uc"]["runs"]:
            if run["n_microgrids"] == point["n_microgrids"] and run["seed"] == 0:
                run["certified_nonlinear_gap_pct"] = 0.8
                run["solver_mip_gap_pct"] = 0.8
                runner._with_gate_targets(run)
        point["family_solved_all_seeds"] = False
        point["all_instances_meet_target"] = False

        gate = runner.evaluate_gate(receipt["single_microgrid"], receipt["mmg_uc"])
        self.assertTrue(gate["escalation_triggered"])
        self.assertEqual(gate["outcome"], "bottleneck_requires_exp005_preregistration")
        self.assertEqual(
            gate["mmg_instance_escalations"],
            [{"n_microgrids": point["n_microgrids"], "horizon_hours": point["horizon_hours"], "seed": 0}],
        )
        self.assertEqual(len(gate["strict_unsolved_runs"]), 2)
        self.assertGreaterEqual(gate["worst_case_certified_gap_pct"], 0.8)

    def test_one_solver_meeting_prevents_escalation(self) -> None:
        receipt = _synthetic_receipt()
        point = next(p for p in receipt["mmg_uc"]["grid"] if p["run_cpsat"] and p["horizon_hours"] == 24)
        item = point["instance_results"][0]
        for solver, gap in (("scipy_highs_milp", 0.8), ("ortools_cpsat", 0.2)):
            summary = next(s for s in item["solvers"] if s["solver"] == solver)
            run = next(
                r
                for r in receipt["mmg_uc"]["runs"]
                if r["n_microgrids"] == point["n_microgrids"]
                and r["horizon_hours"] == point["horizon_hours"]
                and r["seed"] == item["seed"]
                and r["solver"] == solver
            )
            run["certified_nonlinear_gap_pct"] = gap
            run["mip_dual_bound_usd"] = float(run["exact_nonlinear_cost_usd"]) * (1.0 - gap / 100.0)
            runner._with_gate_targets(run)
            for field in _MMG_SUMMARY_FIELDS:
                summary[field] = run[field]
        item["instance_meets_target"] = bool(
            any(record["meets_gate_target"] for record in item["solvers"])
        )
        gate = runner.evaluate_gate(receipt["single_microgrid"], receipt["mmg_uc"])
        self.assertFalse(gate["escalation_triggered"])
        self.assertEqual(gate["mmg_instance_escalations"], [])
        self.assertEqual(gate["outcome"], "classically_solved")
        self.assertEqual(item["instance_meets_target"], True)
        self.assertEqual(len(gate["failing_solver_runs"]), 1)
        receipt["gate"] = gate
        runner.verify_receipt_object(receipt)

    def test_single_scenario_failure_escalates(self) -> None:
        receipt = _synthetic_receipt()
        receipt["single_microgrid"]["scenarios"][2]["solvers"][4] = _single_milp_record(
            "engineering_standard", gap_pct=0.75, solve_s=1.0
        )
        receipt["single_microgrid"]["scenarios"][2]["meets_gate_target"] = False
        receipt["single_microgrid"]["single_gate_meets_target"] = False
        gate = runner.evaluate_gate(receipt["single_microgrid"], receipt["mmg_uc"])
        self.assertTrue(gate["escalation_triggered"])
        self.assertFalse(gate["single_all_meet_target"])
        self.assertEqual(gate["single_scenarios_meeting"], len(single.SINGLE_SCENARIOS) - 1)
        failing = gate["single_failing_modes"]
        self.assertEqual(len(failing), 1)
        self.assertEqual(failing[0]["scenario"], single.SINGLE_SCENARIOS[2][0])
        self.assertEqual(failing[0]["mode"], "engineering_standard")
        self.assertEqual(failing[0]["certification_status"], "certified")
        self.assertEqual(failing[0]["certified_nonlinear_gap_pct"], 0.75)
        self.assertEqual(failing[0]["reason"], "certified gap 0.75000% > target")

    def test_single_latency_failure_escalates(self) -> None:
        receipt = _synthetic_receipt()
        receipt["single_microgrid"]["scenarios"][0]["solvers"][3] = _single_milp_record(
            "upstream_parity", gap_pct=0.1, solve_s=63.5
        )
        receipt["single_microgrid"]["scenarios"][0]["meets_gate_target"] = False
        gate = runner.evaluate_gate(receipt["single_microgrid"], receipt["mmg_uc"])
        self.assertTrue(gate["escalation_triggered"])
        self.assertEqual(gate["single_failing_modes"][0]["mode"], "upstream_parity")
        self.assertIn("solve time", gate["single_failing_modes"][0]["reason"])

    def test_worst_case_metrics_recorded(self) -> None:
        receipt = _synthetic_receipt(gap_pct=0.2, solve_s=30.0)
        gate = receipt["gate"]
        self.assertFalse(gate["escalation_triggered"])
        self.assertEqual(gate["worst_case_certified_gap_pct"], 0.2)
        self.assertEqual(gate["worst_case_solve_time_s"], 30.0)
        self.assertEqual(gate["criterion"]["target_certified_gap_pct"], 0.5)
        self.assertEqual(gate["criterion"]["target_solve_time_s"], 60.0)


class TestCoverageValidation(unittest.TestCase):
    def _assert_rejected(self, payload: dict) -> None:
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

    def test_complete_synthetic_receipt_verifies(self) -> None:
        runner.verify_receipt_object(_synthetic_receipt())

    def test_empty_receipt_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["single_microgrid"] = {"scenarios": [], "single_gate_meets_target": True}
        payload["mmg_uc"] = {"grid": [], "runs": []}
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

    def test_empty_single_section_rejected_on_its_own(self) -> None:
        payload = _synthetic_receipt()
        payload["single_microgrid"] = {"scenarios": [], "single_gate_meets_target": True}
        self._assert_rejected(payload)

    def test_empty_mmg_section_rejected_on_its_own(self) -> None:
        payload = _synthetic_receipt()
        payload["mmg_uc"] = {"grid": [], "runs": []}
        self._assert_rejected(payload)

    def test_partial_single_coverage_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["single_microgrid"]["scenarios"] = payload["single_microgrid"]["scenarios"][:-1]
        self._assert_rejected(payload)

    def test_duplicate_single_scenario_rejected(self) -> None:
        payload = _synthetic_receipt()
        scenarios = payload["single_microgrid"]["scenarios"]
        scenarios[1] = copy.deepcopy(scenarios[0])
        self._assert_rejected(payload)

    def test_missing_single_milp_mode_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["single_microgrid"]["scenarios"][0]["solvers"].pop()
        self._assert_rejected(payload)

    def test_extra_single_scenario_rejected(self) -> None:
        payload = _synthetic_receipt()
        scenarios = payload["single_microgrid"]["scenarios"]
        scenarios.append(copy.deepcopy(scenarios[-1]))
        self._assert_rejected(payload)

    def test_partial_mmg_coverage_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["mmg_uc"]["runs"].pop()
        self._assert_rejected(payload)

    def test_duplicate_mmg_run_rejected(self) -> None:
        payload = _synthetic_receipt()
        runs = payload["mmg_uc"]["runs"]
        runs.append(copy.deepcopy(runs[0]))
        self._assert_rejected(payload)

    def test_extra_mmg_run_rejected(self) -> None:
        payload = _synthetic_receipt()
        extra = copy.deepcopy(payload["mmg_uc"]["runs"][0])
        extra["seed"] = 99
        payload["mmg_uc"]["runs"].append(extra)
        self._assert_rejected(payload)

    def test_missing_grid_point_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["mmg_uc"]["grid"] = payload["mmg_uc"]["grid"][:-1]
        self._assert_rejected(payload)

    def test_duplicate_grid_point_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["mmg_uc"]["grid"].append(copy.deepcopy(payload["mmg_uc"]["grid"][0]))
        self._assert_rejected(payload)

    def test_extra_grid_point_rejected(self) -> None:
        payload = _synthetic_receipt()
        extra = copy.deepcopy(payload["mmg_uc"]["grid"][0])
        extra["n_microgrids"] = 3
        payload["mmg_uc"]["grid"].append(extra)
        self._assert_rejected(payload)

    def test_cpsat_presence_enforced(self) -> None:
        payload = _synthetic_receipt()
        payload["mmg_uc"]["runs"] = [run for run in payload["mmg_uc"]["runs"] if run["solver"] != "ortools_cpsat"]
        self._assert_rejected(payload)

        payload = _synthetic_receipt()
        extra = copy.deepcopy(
            [run for run in payload["mmg_uc"]["runs"] if run["solver"] == "ortools_cpsat"][0]
        )
        extra["n_microgrids"] = 16
        payload["mmg_uc"]["runs"].append(extra)
        self._assert_rejected(payload)

    def test_tampered_gate_flags_rejected(self) -> None:
        payload = _synthetic_receipt()
        run = payload["mmg_uc"]["runs"][0]
        run["certified_nonlinear_gap_pct"] = 5.0
        run["meets_gate_target"] = True
        self._assert_rejected(payload)

    def test_forged_summary_solvers_rejected_even_with_classical_gate(self) -> None:
        """Rewriting summary records and the gate cannot hide failing detailed solver runs."""
        payload = _synthetic_receipt()
        point = next(
            p for p in payload["mmg_uc"]["grid"] if not p["run_cpsat"] and p["horizon_hours"] > 24
        )
        item = point["instance_results"][0]
        run = next(
            r
            for r in payload["mmg_uc"]["runs"]
            if r["n_microgrids"] == point["n_microgrids"]
            and r["horizon_hours"] == point["horizon_hours"]
            and r["seed"] == item["seed"]
            and r["solver"] == "scipy_highs_milp"
        )
        # A legitimate failing detailed run, mirrored by its summary, makes the receipt escalate.
        run["certified_nonlinear_gap_pct"] = 0.9
        run["mip_dual_bound_usd"] = float(run["exact_nonlinear_cost_usd"]) * (1.0 - 0.009)
        runner._with_gate_targets(run)
        summary = item["solvers"][0]
        for field in _MMG_SUMMARY_FIELDS:
            summary[field] = run[field]
        item["instance_meets_target"] = False
        point["family_solved_all_seeds"] = False
        point["all_instances_meet_target"] = False
        payload["gate"] = runner.evaluate_gate(payload["single_microgrid"], payload["mmg_uc"])
        self.assertEqual(
            payload["gate"]["outcome"], "bottleneck_requires_exp005_preregistration"
        )
        runner.verify_receipt_object(payload)

        # Forge only the summary and the gate to classically_solved; detailed runs stay failing.
        summary["certified_nonlinear_gap_pct"] = 0.01
        runner._with_gate_targets(summary)
        item["instance_meets_target"] = True
        point["family_solved_all_seeds"] = True
        point["all_instances_meet_target"] = True
        payload["gate"] = runner.evaluate_gate(payload["single_microgrid"], payload["mmg_uc"])
        self.assertEqual(payload["gate"]["outcome"], "classically_solved")
        with self.assertRaises(ValueError) as ctx:
            runner.verify_receipt_object(payload)
        self.assertIn("summary", str(ctx.exception))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forged-summary.json"
            runner.write_new_bytes(path, runner.render_results_json_bytes(payload))
            self.assertEqual(runner.main(["--verify-receipt", str(path)]), 1)

    def test_missing_summary_solver_record_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["mmg_uc"]["grid"][0]["instance_results"][0]["solvers"].pop()
        self._assert_rejected(payload)

    def test_extra_summary_solver_record_rejected(self) -> None:
        payload = _synthetic_receipt()
        solvers = payload["mmg_uc"]["grid"][0]["instance_results"][0]["solvers"]
        solvers.append(copy.deepcopy(solvers[0]))
        self._assert_rejected(payload)

    def test_gate_recompute_mismatch_rejected(self) -> None:
        payload = _synthetic_receipt()
        payload["gate"]["escalation_triggered"] = True
        payload["gate"]["outcome"] = "bottleneck_requires_exp005_preregistration"
        self._assert_rejected(payload)

    def test_missing_operational_or_provenance_fields_rejected(self) -> None:
        payload = _synthetic_receipt()
        del payload["operational"]["total_wall_time_s"]
        self._assert_rejected(payload)

        payload = _synthetic_receipt()
        payload["provenance"]["git_commit"] = "not-a-sha"
        self._assert_rejected(payload)

        payload = _synthetic_receipt()
        payload["provenance"]["generated_at_utc"] = "2027-01-01 00:00:00"
        self._assert_rejected(payload)


class TestFailureRecords(unittest.TestCase):
    def test_solver_exception_becomes_failed_record(self) -> None:
        def _boom(*args, **kwargs):
            raise RuntimeError("simulated solver failure")

        inst = _synth_instance()
        record = runner._run_one_mmg_solver(inst, "scipy_highs_milp", _boom)
        self.assertEqual(record["status"], "SOLVER_ERROR")
        self.assertFalse(record["optimal"])
        self.assertFalse(record["has_incumbent"])
        self.assertIsNone(record["certified_nonlinear_gap_pct"])
        self.assertIsNone(record["exact_nonlinear_cost_usd"])
        self.assertFalse(record["gap_meets_target"])
        self.assertFalse(record["latency_meets_target"])
        self.assertFalse(record["meets_gate_target"])
        self.assertEqual(record["n_microgrids"], inst.n_microgrids)
        self.assertEqual(record["seed"], inst.seed)
        self.assertIn("simulated solver failure", record["error_message"])

    def test_failed_record_satisfies_receipt_fields(self) -> None:
        record = runner._failed_record("ortools_cpsat", phase="mmg_uc", error="boom")
        for field in runner.MMG_RUN_REQUIRED_FIELDS:
            if field in ("n_microgrids", "horizon_hours", "seed"):
                continue
            self.assertIn(field, record, field)
        self.assertIn(record["status"], ("SOLVER_ERROR",))

    def test_sweep_continues_after_failure(self) -> None:
        receipt = _synthetic_receipt()
        point = receipt["mmg_uc"]["grid"][0]
        failed = runner._failed_record(
            "scipy_highs_milp", phase="mmg_uc", error="boom", n_microgrids=1, horizon_hours=24, seed=0
        )
        summary = {field: failed.get(field) for field in _MMG_SUMMARY_FIELDS}
        summary["solver"] = failed["solver"]
        point["instance_results"][0] = {
            "seed": 0,
            "instance_meets_target": bool(
                any(
                    record["meets_gate_target"]
                    for record in point["instance_results"][0]["solvers"]
                    if record["solver"] != "scipy_highs_milp"
                )
            ),
            "solvers": [summary]
            + [r for r in point["instance_results"][0]["solvers"] if r["solver"] != "scipy_highs_milp"],
        }
        for run in receipt["mmg_uc"]["runs"]:
            if run["n_microgrids"] == 1 and run["seed"] == 0 and run["solver"] == "scipy_highs_milp":
                run.update(
                    {
                        "status": "SOLVER_ERROR",
                        "optimal": False,
                        "has_incumbent": False,
                        "certified_nonlinear_gap_pct": None,
                        "certification_status": "no_incumbent",
                        "exact_nonlinear_cost_usd": None,
                        "solver_mip_gap_pct": None,
                        "gap_meets_target": False,
                        "latency_meets_target": False,
                        "meets_gate_target": False,
                        "solve_time_s": None,
                        "wall_time_s": float(failed["wall_time_s"]),
                    }
                )
        point["family_solved_all_seeds"] = bool(
            all(item["instance_meets_target"] for item in point["instance_results"])
        )
        receipt["gate"] = runner.evaluate_gate(receipt["single_microgrid"], receipt["mmg_uc"])
        gate = receipt["gate"]
        # CP-SAT still met the target on that instance, so no escalation is raised, but the
        # failed run is still reported explicitly.
        self.assertFalse(gate["escalation_triggered"])
        self.assertEqual(gate["mmg_instance_escalations"], [])
        self.assertEqual(len(gate["failing_solver_runs"]), 1)
        self.assertEqual(gate["failing_solver_runs"][0]["status"], "SOLVER_ERROR")
        # Untimed failures stay in the diagnostics instead of hiding behind a smooth average.
        self.assertIsNone(gate["failing_solver_runs"][0]["solve_time_s"])
        self.assertIsNotNone(gate["failing_solver_runs"][0]["wall_time_s"])
        self.assertIsNotNone(gate["worst_case_wall_time_s"])
        runner.verify_receipt_object(receipt)


class TestCertifiedGapFailClosed(unittest.TestCase):
    def test_certified_gap_helper_cases(self) -> None:
        gap, status = uc.certified_gap(20.0, 19.9)
        self.assertEqual(status, "certified")
        self.assertAlmostEqual(gap, 0.5, places=9)

        self.assertEqual(uc.certified_gap(None, 19.9), (None, "no_incumbent"))
        self.assertEqual(uc.certified_gap(20.0, None), (None, "missing_bound"))
        self.assertEqual(uc.certified_gap(20.0, float("inf")), (None, "missing_bound"))
        self.assertEqual(uc.certified_gap(20.0, 20.5), (None, "invalid_bound"))
        self.assertEqual(uc.certified_gap(20.0, 20.0 * (1.0 + 1e-6)), (None, "invalid_bound"))
        # A bound that equals the incumbent within numeric tolerance is a zero gap, not invalid.
        gap, status = uc.certified_gap(20.0, 20.0 * (1.0 + 1e-12))
        self.assertEqual(status, "certified")
        self.assertEqual(gap, 0.0)

        # The single-microgrid solver exposes the same semantics.
        self.assertEqual(single.certified_gap(20.0, None), (None, "missing_bound"))
        self.assertEqual(single.certified_gap(20.0, 21.0), (None, "invalid_bound"))

    def test_missing_bound_is_not_substituted(self) -> None:
        record = runner._standardize_single_milp_record(
            {
                "solver": "scipy_highs_milp_upstream_parity",
                "mode": "upstream_parity",
                "status": 0,
                "certified_nonlinear_gap_pct": None,
                "certification_status": "missing_bound",
                "exact_nonlinear_cost_usd": 21.0,
                "milp_objective_usd": 20.9,
                "mip_dual_bound_usd": None,
                "pwl_approximation_gap_usd": 0.1,
                "pwl_error_bound_usd": 0.08,
                "solver_mip_gap_pct": None,
                "max_constraint_violation": 0.0,
                "n_pwl_segments": runner.SINGLE_PWL_SEGMENTS,
                "build_time_s": 0.01,
                "solve_time_s": 0.1,
                "wall_time_s": 0.12,
                "cpu_time_s": 0.1,
            }
        )
        self.assertIsNone(record["mip_dual_bound_usd"])
        self.assertIsNone(record["certified_nonlinear_gap_pct"])
        self.assertEqual(record["certification_status"], "missing_bound")
        self.assertFalse(record["gap_meets_target"])
        self.assertFalse(record["meets_gate_target"])

    def test_receipt_rejects_recomputed_gap_mismatch(self) -> None:
        payload = _synthetic_receipt()
        record = payload["single_microgrid"]["scenarios"][0]["solvers"][3]
        record["certified_nonlinear_gap_pct"] = 0.4  # disagrees with exact cost and dual bound
        runner._with_gate_targets(record)
        payload["single_microgrid"]["scenarios"][0]["meets_gate_target"] = True
        with self.assertRaises(ValueError) as ctx:
            runner.verify_receipt_object(payload)
        self.assertIn("certified gap", str(ctx.exception))

    def test_receipt_rejects_bound_above_incumbent(self) -> None:
        payload = _synthetic_receipt()
        record = payload["mmg_uc"]["runs"][0]
        record["mip_dual_bound_usd"] = float(record["exact_nonlinear_cost_usd"]) * 1.01
        record["certified_nonlinear_gap_pct"] = 0.0
        runner._with_gate_targets(record)
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

    def test_receipt_rejects_missing_incumbent_cost(self) -> None:
        payload = _synthetic_receipt()
        record = payload["mmg_uc"]["runs"][0]
        record["exact_nonlinear_cost_usd"] = None
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

    def test_missing_invalid_above_incumbent_dual_fails_gate_for_single_and_mmg(self) -> None:
        cases = (
            (None, "missing_bound"),
            (float("nan"), "missing_bound"),
            (float("inf"), "missing_bound"),
            (20.0 * 1.01, "invalid_bound"),
        )
        for bound, expected_status in cases:
            gap_s, status_s = single.certified_gap(20.0, bound)
            self.assertIsNone(gap_s)
            self.assertEqual(status_s, expected_status)
            single_record = runner._standardize_single_milp_record(
                {
                    "solver": "scipy_highs_milp_upstream_parity",
                    "mode": "upstream_parity",
                    "status": 0,
                    "certified_nonlinear_gap_pct": gap_s,
                    "certification_status": status_s,
                    "exact_nonlinear_cost_usd": 20.0,
                    "milp_objective_usd": 19.9,
                    "mip_dual_bound_usd": bound,
                    "pwl_approximation_gap_usd": 0.1,
                    "pwl_error_bound_usd": 0.2,
                    "solver_mip_gap_pct": None,
                    "max_constraint_violation": 0.0,
                    "n_pwl_segments": runner.SINGLE_PWL_SEGMENTS,
                    "build_time_s": 0.01,
                    "solve_time_s": 0.1,
                    "wall_time_s": 0.12,
                    "cpu_time_s": 0.1,
                }
            )
            self.assertIsNone(single_record["certified_nonlinear_gap_pct"])
            self.assertEqual(single_record["certification_status"], expected_status)
            self.assertFalse(single_record["gap_meets_target"])
            self.assertTrue(single_record["latency_meets_target"])
            self.assertFalse(single_record["meets_gate_target"])

            gap_m, status_m = uc.certified_gap(20.0, bound)
            self.assertIsNone(gap_m)
            self.assertEqual(status_m, expected_status)
            mmg_record = runner._standardize_highs_record(
                {
                    "solver": "scipy_highs_milp",
                    "n_microgrids": 1,
                    "horizon_hours": 24,
                    "seed": 0,
                    "status": 0,
                    "optimal": True,
                    "has_incumbent": True,
                    "n_pwl_segments": runner.MMG_PWL_SEGMENTS,
                    "milp_objective_usd": 19.9,
                    "mip_dual_bound_usd": bound,
                    "solver_mip_gap_pct": None,
                    "exact_nonlinear_cost_usd": 20.0,
                    "certified_nonlinear_gap_pct": gap_m,
                    "certification_status": status_m,
                    "pwl_approximation_gap_usd": 0.1,
                    "pwl_error_bound_usd": 0.2,
                    "max_constraint_violation": 0.0,
                    "build_time_s": 0.01,
                    "solve_time_s": 0.1,
                    "wall_time_s": 0.12,
                    "cpu_time_s": 0.1,
                }
            )
            self.assertIsNone(mmg_record["certified_nonlinear_gap_pct"])
            self.assertEqual(mmg_record["certification_status"], expected_status)
            self.assertFalse(mmg_record["gap_meets_target"])
            self.assertTrue(mmg_record["latency_meets_target"])
            self.assertFalse(mmg_record["meets_gate_target"])

    def test_tampered_certified_gap_rejected_by_verify_receipt_cli(self) -> None:
        targets = (
            ("single", lambda p: p["single_microgrid"]["scenarios"][0]["solvers"][3]),
            ("mmg", lambda p: p["mmg_uc"]["runs"][0]),
        )
        for label, selector in targets:
            payload = _synthetic_receipt()
            record = selector(payload)
            record["certified_nonlinear_gap_pct"] = 0.4
            runner._with_gate_targets(record)
            payload["gate"] = runner.evaluate_gate(payload["single_microgrid"], payload["mmg_uc"])
            with self.assertRaises(ValueError) as ctx:
                runner.verify_receipt_object(payload)
            self.assertIn("certified gap", str(ctx.exception), label)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"tampered-gap-{label}.json"
                runner.write_new_bytes(path, runner.render_results_json_bytes(payload))
                self.assertEqual(runner.main(["--verify-receipt", str(path)]), 1, label)


class TestGateConsistencyDiagnostics(unittest.TestCase):
    def test_highs_only_instance_escalates_on_highs_miss(self) -> None:
        receipt = _synthetic_receipt()
        point = next(
            p
            for p in receipt["mmg_uc"]["grid"]
            if not p["run_cpsat"] and p["horizon_hours"] > 24
        )
        item = point["instance_results"][0]
        item["solvers"][0].update(
            {
                "certified_nonlinear_gap_pct": 0.9,
                "gap_meets_target": False,
                "latency_meets_target": True,
                "meets_gate_target": False,
            }
        )
        item["instance_meets_target"] = False
        point["family_solved_all_seeds"] = False
        for run in receipt["mmg_uc"]["runs"]:
            if (
                run["n_microgrids"] == point["n_microgrids"]
                and run["horizon_hours"] == point["horizon_hours"]
                and run["seed"] == item["seed"]
                and run["solver"] == "scipy_highs_milp"
            ):
                run["certified_nonlinear_gap_pct"] = 0.9
                run["mip_dual_bound_usd"] = float(run["exact_nonlinear_cost_usd"]) * (1.0 - 0.009)
                runner._with_gate_targets(run)
        gate = runner.evaluate_gate(receipt["single_microgrid"], receipt["mmg_uc"])
        self.assertTrue(gate["escalation_triggered"])
        self.assertEqual(
            gate["mmg_instance_escalations"],
            [
                {
                    "n_microgrids": point["n_microgrids"],
                    "horizon_hours": point["horizon_hours"],
                    "seed": item["seed"],
                }
            ],
        )

    def test_gate_reason_and_counts_are_checked(self) -> None:
        payload = _synthetic_receipt()
        self.assertFalse(payload["gate"]["escalation_triggered"])
        runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["gate"]["reason"] = payload["gate"]["reason"] + " (tampered)"
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        # One covered CP-SAT miss plus one HiGHS-only miss separates all three counts.
        payload = _synthetic_receipt()
        covered_point = next(
            p
            for p in payload["mmg_uc"]["grid"]
            if p["n_microgrids"] == 1 and p["horizon_hours"] == 24
        )
        covered_item = covered_point["instance_results"][0]
        covered_summary = next(
            s for s in covered_item["solvers"] if s["solver"] == "ortools_cpsat"
        )
        covered_summary["certified_nonlinear_gap_pct"] = 0.8
        runner._with_gate_targets(covered_summary)
        covered_run = next(
            r
            for r in payload["mmg_uc"]["runs"]
            if r["n_microgrids"] == 1
            and r["horizon_hours"] == 24
            and r["seed"] == 0
            and r["solver"] == "ortools_cpsat"
        )
        covered_run["certified_nonlinear_gap_pct"] = 0.8
        covered_run["mip_dual_bound_usd"] = float(covered_run["exact_nonlinear_cost_usd"]) * 0.992
        runner._with_gate_targets(covered_run)

        escalated_point = next(
            p
            for p in payload["mmg_uc"]["grid"]
            if p["n_microgrids"] == 8 and p["horizon_hours"] == 72
        )
        escalated_item = escalated_point["instance_results"][0]
        escalated_item["instance_meets_target"] = False
        escalated_point["family_solved_all_seeds"] = False
        escalated_summary = escalated_item["solvers"][0]
        escalated_summary["certified_nonlinear_gap_pct"] = 0.8
        runner._with_gate_targets(escalated_summary)
        escalated_run = next(
            r
            for r in payload["mmg_uc"]["runs"]
            if r["n_microgrids"] == 8
            and r["horizon_hours"] == 72
            and r["seed"] == 0
            and r["solver"] == "scipy_highs_milp"
        )
        escalated_run["certified_nonlinear_gap_pct"] = 0.8
        escalated_run["mip_dual_bound_usd"] = float(escalated_run["exact_nonlinear_cost_usd"]) * 0.992
        runner._with_gate_targets(escalated_run)

        gate = runner.evaluate_gate(payload["single_microgrid"], payload["mmg_uc"])
        self.assertEqual(len(gate["failing_solver_runs"]), 2)
        self.assertEqual(len(gate["strict_unsolved_runs"]), 1)
        self.assertEqual(len(gate["mmg_instance_escalations"]), 1)
        self.assertIn("2 failing solver run(s) recorded", gate["reason"])
        self.assertIn("1 strict-unsolved run(s) recorded", gate["reason"])
        self.assertIn("1 MMG-UC instance(s) miss it", gate["reason"])
        self.assertTrue(gate["escalation_triggered"])
        payload["gate"] = gate
        runner.verify_receipt_object(payload)

        # A reason that reports the strict count as the failing-run count must be rejected.
        payload["gate"]["reason"] = payload["gate"]["reason"].replace(
            "2 failing solver run(s) recorded", "1 failing solver run(s) recorded"
        )
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["gate"]["single_scenarios_meeting"] -= 1
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["gate"]["criterion"]["target_solve_time_s"] = 62.0
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["gate"]["worst_case_wall_time_s"] = 0.001
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

    def test_untimed_failure_is_diagnosed(self) -> None:
        failed = runner._failed_record(
            "scipy_highs_milp",
            phase="mmg_uc",
            error="boom",
            n_microgrids=8,
            horizon_hours=72,
            seed=0,
            n_pwl_segments=runner.MMG_PWL_SEGMENTS,
            pwl_error_bound_usd=0.2,
            wall_time_s=12.5,
        )
        self.assertIsNone(failed["solve_time_s"])
        self.assertEqual(failed["wall_time_s"], 12.5)
        self.assertEqual(failed["certification_status"], "no_incumbent")

        summary = {field: failed.get(field) for field in _MMG_SUMMARY_FIELDS}
        payload = _synthetic_receipt()
        point = next(
            p
            for p in payload["mmg_uc"]["grid"]
            if p["n_microgrids"] == 8 and p["horizon_hours"] == 72
        )
        point["instance_results"][0] = {
            "seed": 0,
            "instance_meets_target": False,
            "solvers": [summary],
        }
        point["family_solved_all_seeds"] = False
        for run in payload["mmg_uc"]["runs"]:
            if (
                run["n_microgrids"] == 8
                and run["horizon_hours"] == 72
                and run["seed"] == 0
                and run["solver"] == "scipy_highs_milp"
            ):
                run.update(failed)
        payload["gate"] = runner.evaluate_gate(payload["single_microgrid"], payload["mmg_uc"])
        gate = payload["gate"]
        self.assertTrue(gate["escalation_triggered"])
        self.assertEqual(gate["mmg_instance_escalations"], [{"n_microgrids": 8, "horizon_hours": 72, "seed": 0}])
        self.assertIsNone(gate["failing_solver_runs"][0]["solve_time_s"])
        self.assertEqual(gate["failing_solver_runs"][0]["wall_time_s"], 12.5)
        self.assertEqual(gate["strict_unsolved_runs"][0]["solve_time_s"], None)
        self.assertEqual(gate["strict_unsolved_runs"][0]["wall_time_s"], 12.5)
        self.assertEqual(gate["worst_case_wall_time_s"], 12.5)
        self.assertEqual(gate["worst_case_solve_time_s"], 1.0)
        runner.verify_receipt_object(payload)


class TestFeasibility(unittest.TestCase):
    """Every pre-committed instance must be physically feasible, not a solver bottleneck."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_data()
        cls.instances = []
        for n_microgrids, horizon_hours, seeds, run_cpsat in uc.MMG_UC_SWEEP_GRID:
            for seed in seeds:
                inst = uc.generate_mmg_uc_instance(cls.data, n_microgrids, horizon_hours, int(seed))
                cls.instances.append((n_microgrids, horizon_hours, int(seed), run_cpsat, inst))

    def test_generator_islanded_power_guard_holds(self) -> None:
        self.assertEqual(len(self.instances), 19)
        for n_microgrids, horizon_hours, seed, _, inst in self.instances:
            self.assertTrue(np.any(inst.fault_mask), f"M={n_microgrids} T={horizon_hours} s={seed}")
            net_at_fault = inst.load_kw[:, inst.fault_mask] - inst.ren_kw[:, inst.fault_mask]
            self.assertTrue(
                np.all(net_at_fault <= inst.dg_max_kw[:, None] + inst.pmax_batt_kw[:, None] + 1e-9),
                f"M={n_microgrids} T={horizon_hours} seed={seed}: islanded net load exceeds "
                "DG + battery power",
            )
            self.assertTrue(np.all(inst.dg_max_kw >= uc.DG_MAX_KW_RANGE[0] - 1e-9))
            self.assertTrue(np.all(inst.dg_max_kw <= uc.DG_MAX_KW_RANGE[1] + 1e-9))
            self.assertTrue(np.all(inst.reserve_req_kw[inst.fault_mask] > 0.0))

    def test_configured_run_count_matches_grid(self) -> None:
        expected_runs = sum(len(seeds) * (2 if flag else 1) for _, _, seeds, flag in uc.MMG_UC_SWEEP_GRID)
        self.assertEqual(expected_runs, 28)
        self.assertEqual(len(self.instances), 19)

    def test_small_instances_have_incumbents(self) -> None:
        for n_microgrids, horizon_hours in ((1, 24), (4, 24), (8, 24)):
            inst = uc.generate_mmg_uc_instance(self.data, n_microgrids, horizon_hours, 0)
            res = uc.solve_mmg_uc_highs(
                inst,
                time_limit_s=runner.MMG_TIME_LIMIT_S,
                mip_rel_gap=runner.MMG_MIP_REL_GAP,
                n_pwl_segments=runner.MMG_PWL_SEGMENTS,
            )
            self.assertTrue(
                res["has_incumbent"],
                f"M={n_microgrids} T={horizon_hours} status={res['status_name']} "
                f"message={res.get('solver_message')}",
            )
            self.assertLessEqual(res["max_constraint_violation"], 1e-4)


class TestRunnerGuards(unittest.TestCase):
    def test_thread_environment_checked(self) -> None:
        env = runner.check_thread_environment()
        for name in runner._THREAD_ENV_VARS:
            self.assertEqual(env[name], "1")
        saved = {name: os.environ.get(name) for name in runner._THREAD_ENV_VARS}
        try:
            os.environ["OMP_NUM_THREADS"] = "8"
            with self.assertRaises(RuntimeError):
                runner.check_thread_environment()
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_validate_output_path_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            existing = tmp_dir / "existing.json"
            existing.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                runner.validate_output_path(existing)

            with self.assertRaises(ValueError) as ctx:
                runner.validate_output_path(tmp_dir / ".." / "escape.json")
            self.assertIn("parent-traversal", str(ctx.exception))

            target_link = tmp_dir / "link.json"
            target_link.symlink_to(existing)
            with self.assertRaises(ValueError) as ctx:
                runner.validate_output_path(target_link)
            self.assertIn("symbolic link", str(ctx.exception))

            parent_link = tmp_dir / "dirlink"
            parent_link.symlink_to(tmp_dir, target_is_directory=True)
            with self.assertRaises(ValueError) as ctx:
                runner.validate_output_path(parent_link / "fresh.json")
            self.assertIn("symbolic link", str(ctx.exception))

            missing_parent = tmp_dir / "missing" / "out.json"
            with self.assertRaises(ValueError) as ctx:
                runner.validate_output_path(missing_parent)
            self.assertIn("does not exist", str(ctx.exception))

            parent_file = tmp_dir / "afile"
            parent_file.write_text("x", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                runner.validate_output_path(parent_file / "out.json")
            self.assertIn("not a directory", str(ctx.exception))

            valid = runner.validate_output_path(tmp_dir / "fresh.json")
            self.assertEqual(valid, tmp_dir / "fresh.json")

    def test_write_new_bytes_creates_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            path = tmp_dir / "out.json"
            runner.write_new_bytes(path, b'{"a": 1}\n')
            self.assertEqual(path.read_bytes(), b'{"a": 1}\n')
            self.assertEqual(sorted(p.name for p in tmp_dir.iterdir()), ["out.json"])
            with self.assertRaises(FileExistsError):
                runner.write_new_bytes(path, b'{"a": 2}\n')
            self.assertEqual(path.read_bytes(), b'{"a": 1}\n')
            self.assertEqual(sorted(p.name for p in tmp_dir.iterdir()), ["out.json"])

    def test_main_output_existing_path_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "existing.json"
            existing.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                runner.main(["--output", str(existing)])
            self.assertEqual(ctx.exception.code, 2)

    def test_strict_json_rejects_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            runner.load_strict_json_text('{"a": NaN}')
        with self.assertRaises(ValueError):
            runner.load_strict_json_text('{"a": Infinity}')
        with self.assertRaises(ValueError):
            runner.load_strict_json_text('{"a": -Infinity}')

    def test_render_canonical_roundtrip(self) -> None:
        payload = {"b": [1, 2.5, None, True], "a": {"nested": "x"}}
        encoded = runner.render_results_json_bytes(payload)
        self.assertTrue(encoded.endswith(b"\n"))
        self.assertNotIn(b"\r\n", encoded)
        self.assertEqual(
            encoded.decode("utf-8"), json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        self.assertEqual(runner.load_strict_json_text(encoded.decode("utf-8")), payload)

    def test_read_bounded_regular_json_rejects_symlink_fifo_and_oversize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            real = tmp_dir / "real.json"
            real.write_text('{"ok": true}\n', encoding="utf-8")
            self.assertEqual(runner.read_bounded_regular_json(real), {"ok": True})

            link = tmp_dir / "link.json"
            link.symlink_to(real)
            with self.assertRaises(ValueError) as ctx:
                runner.read_bounded_regular_json(link)
            self.assertIn("symbolic link", str(ctx.exception))

            fifo = tmp_dir / "pipe.json"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError) as ctx:
                runner.read_bounded_regular_json(fifo)
            self.assertIn("regular file", str(ctx.exception))

            with self.assertRaises(ValueError) as ctx:
                runner.read_bounded_regular_json(real, max_bytes=4)
            self.assertIn("safety limit", str(ctx.exception))

            with self.assertRaises(ValueError):
                runner.read_bounded_regular_json(tmp_dir / ".." / "elsewhere.json")

    def test_synthetic_receipt_verification_cli(self) -> None:
        payload = _synthetic_receipt()
        runner.verify_receipt_object(payload)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            path = tmp_dir / "receipt.json"
            runner.write_new_bytes(path, runner.render_results_json_bytes(payload))
            self.assertEqual(runner.main(["--verify-receipt", str(path)]), 0)

            tampered = copy.deepcopy(payload)
            tampered["gate"]["escalation_triggered"] = True
            tampered["gate"]["outcome"] = "bottleneck_requires_exp005_preregistration"
            tampered_path = tmp_dir / "tampered.json"
            runner.write_new_bytes(tampered_path, runner.render_results_json_bytes(tampered))
            self.assertEqual(runner.main(["--verify-receipt", str(tampered_path)]), 1)

            malformed = tmp_dir / "malformed.json"
            malformed.write_text('{"schema_version": 1, ', encoding="utf-8")
            self.assertEqual(runner.main(["--verify-receipt", str(malformed)]), 2)

            non_finite = tmp_dir / "nan.json"
            non_finite.write_text('{"a": NaN}\n', encoding="utf-8")
            self.assertEqual(runner.main(["--verify-receipt", str(non_finite)]), 2)

            link = tmp_dir / "link.json"
            link.symlink_to(path)
            self.assertEqual(runner.main(["--verify-receipt", str(link)]), 2)

    def test_synthetic_receipt_rejects_tampered_hashes(self) -> None:
        payload = _synthetic_receipt()
        payload["provenance"]["data_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["provenance"]["git_uncommitted_changes"] = True
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["provenance"]["source_sha256"]["microgrid_uc.py"] = "0" * 64
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["config"]["gate"]["target_certified_gap_pct"] = 5.0
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["config"]["mmg"]["cpsat_solver_options"]["num_search_workers"] = 8
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

        payload = _synthetic_receipt()
        payload["config"]["mmg"]["pwl_segments"] = 12
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)


class TestFrozenReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = RESULTS_PATH.read_bytes()
        cls.receipt = runner.load_strict_json_text(cls.raw.decode("utf-8"))
        cls.note = REVIEW_NOTE_PATH.read_text(encoding="utf-8")

    def _mmg_run(self, n_microgrids: int, horizon_hours: int, seed: int, solver: str) -> dict:
        matches = [
            run
            for run in self.receipt["mmg_uc"]["runs"]
            if run["n_microgrids"] == n_microgrids
            and run["horizon_hours"] == horizon_hours
            and run["seed"] == seed
            and run["solver"] == solver
        ]
        self.assertEqual(
            len(matches), 1, f"expected one run for M={n_microgrids} T={horizon_hours} seed={seed} {solver}"
        )
        return matches[0]

    def test_results_hash_canonical_and_verify_cli(self) -> None:
        self.assertEqual(runner.sha256_bytes(self.raw), RESULTS_SHA256)
        self.assertEqual(len(self.raw), RESULTS_BYTES)
        self.assertNotIn(b"\r\n", self.raw)
        self.assertEqual(runner.render_results_json_bytes(self.receipt), self.raw)
        self.assertEqual(runner.main(["--verify-receipt", str(RESULTS_PATH)]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            copied = tmp_dir / "copy.json"
            runner.write_new_bytes(copied, self.raw)
            self.assertEqual(runner.main(["--verify-receipt", str(copied)]), 0)

            # The frozen gate escalates; a receipt that rewrites it as a clean classical solve
            # must be rejected by the recomputation.
            tampered = copy.deepcopy(self.receipt)
            tampered["gate"]["escalation_triggered"] = False
            tampered["gate"]["outcome"] = "classically_solved"
            tampered_path = tmp_dir / "tampered.json"
            runner.write_new_bytes(tampered_path, runner.render_results_json_bytes(tampered))
            self.assertEqual(runner.main(["--verify-receipt", str(tampered_path)]), 1)

            malformed = tmp_dir / "malformed.json"
            malformed.write_text('{"schema_version": 1, ', encoding="utf-8")
            self.assertEqual(runner.main(["--verify-receipt", str(malformed)]), 2)

    def test_receipt_provenance_and_frozen_constants(self) -> None:
        prov = self.receipt["provenance"]
        self.assertEqual(prov["git_commit"], FROZEN_COMMIT)
        self.assertIs(prov["git_uncommitted_changes"], False)
        self.assertEqual(prov["data_sha256"], MICROGRID_DATA_SHA256)
        self.assertEqual(set(prov["source_sha256"]), set(SOURCE_FILES))
        for name in SOURCE_FILES:
            self.assertEqual(
                prov["source_sha256"][name],
                runner.sha256_file(BENCH_DIR / name),
                name,
            )
        for key in ("python_version", "numpy_version", "scipy_version", "ortools_version"):
            self.assertTrue(str(prov.get(key, "")).strip(), key)
        gate_cfg = self.receipt["config"]["gate"]
        self.assertEqual(gate_cfg["target_certified_gap_pct"], runner.GATE_TARGET_CERTIFIED_GAP_PCT)
        self.assertEqual(gate_cfg["target_solve_time_s"], runner.GATE_TIME_LIMIT_S)
        self.assertEqual(self.receipt["operational"]["marginal_cloud_cost_usd"], 0.0)

    def test_receipt_gate_and_tables(self) -> None:
        gate = self.receipt["gate"]
        self.assertIn("escalation_triggered", gate)
        self.assertIn("worst_case_solve_time_s", gate)
        self.assertIn("worst_case_certified_gap_pct", gate)
        self.assertTrue(self.receipt["single_microgrid"]["single_gate_meets_target"])
        self.assertIn(RESULTS_SHA256, self.note)
        self.assertIn(FROZEN_COMMIT, self.note)
        self.assertIn(self.receipt["provenance"]["data_sha256"], self.note)
        self.assertIn(f"{RESULTS_BYTES:,} bytes", self.note)

        # The restored strict criterion escalates: no classically_solved claim is allowed.
        self.assertIs(gate["escalation_triggered"], True)
        self.assertEqual(gate["outcome"], "bottleneck_requires_exp005_preregistration")
        self.assertEqual(gate["single_scenarios_meeting"], 6)
        self.assertEqual(gate["single_scenarios_total"], 6)
        self.assertEqual(gate["mmg_instances_total"], 19)
        self.assertEqual(gate["mmg_instances_meeting"], 12)
        self.assertEqual(gate["coverage"]["mmg_runs"], 28)
        self.assertEqual(gate["coverage"]["mmg_highs_runs"], 19)
        self.assertEqual(gate["coverage"]["mmg_cpsat_runs"], 9)
        self.assertEqual(len(gate["mmg_instance_escalations"]), 7)
        self.assertEqual(len(gate["strict_unsolved_runs"]), 7)
        self.assertEqual(len(gate["failing_solver_runs"]), 12)
        self.assertIn("12 failing solver run(s) recorded", gate["reason"])
        self.assertIn("7 strict-unsolved run(s) recorded", gate["reason"])
        self.assertIn("7 MMG-UC instance(s) miss it", gate["reason"])
        self.assertAlmostEqual(gate["worst_case_solve_time_s"], 60.37637151099625, places=9)
        self.assertAlmostEqual(gate["worst_case_wall_time_s"], 60.934095906006405, places=9)
        self.assertAlmostEqual(gate["worst_case_certified_gap_pct"], 9.23489660421171, places=9)

        single_header = (
            "| Scenario | DP N=50 bug-fixed | DP N=400 bug-fixed | "
            "DP N=50 upstream bug-compat | HiGHS upstream_parity | "
            "HiGHS engineering_standard |"
        )
        self.assertIn(single_header, self.note)
        for scenario in self.receipt["single_microgrid"]["scenarios"]:
            name = scenario["scenario"]
            by_solver = {record["solver"]: record for record in scenario["solvers"]}
            dp50 = by_solver["exact_dp_N50"]["total_cost_usd"]
            dp400 = by_solver["exact_dp_N400"]["total_cost_usd"]
            bug = by_solver["exact_dp_N50_upstream_bug_compat"]["total_cost_usd"]
            up = by_solver["scipy_highs_milp_upstream_parity"]["total_cost_usd"]
            eng = by_solver["scipy_highs_milp_engineering_standard"]["total_cost_usd"]
            self.assertIn(
                f"| {name} | {dp50:.6f} | {dp400:.6f} | {bug:.6f} | {up:.6f} | {eng:.6f} |",
                self.note,
                name,
            )

        parity_header = (
            "| Scenario | Upstream reference cost | DP bug-compat cost abs diff | "
            "Max SOC abs diff | Source XLS |"
        )
        self.assertIn(parity_header, self.note)
        for scenario in self.receipt["single_microgrid"]["scenarios"]:
            parity = scenario.get("upstream_parity")
            if not parity:
                continue
            self.assertIn(
                f"| {scenario['scenario']} | {parity['reference_total_cost_usd']:.6f} | "
                f"{parity['cost_abs_diff']:.3e} | {parity['max_abs_soc_diff']:.3e} | "
                f"{parity['reference_source_xls']} |",
                self.note,
                scenario["scenario"],
            )

        mmg_header = (
            "| M | T | Seed | Solver | Status | Optimal | Raw MIP gap % | Certified gap % | "
            "Exact cost USD | Solve s | Wall s | Meets target |"
        )
        self.assertIn(mmg_header, self.note)
        self.assertIn("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |", self.note)
        runs = sorted(
            self.receipt["mmg_uc"]["runs"],
            key=lambda run: (run["n_microgrids"], run["horizon_hours"], run["seed"], run["solver"]),
        )
        self.assertEqual(len(runs), gate["coverage"]["mmg_runs"])
        for run in runs:
            self.assertIn(_mmg_run_row(run), self.note, f"M={run['n_microgrids']} T={run['horizon_hours']}")

        summary_header = "| Gate item | Value |"
        self.assertIn(summary_header, self.note)
        coverage = gate["coverage"]
        summary_rows = (
            ("Strict criterion", "certified nonlinear gap <= 0.50% AND measured solve time <= 60.0 s, no grace"),
            (
                "Single-microgrid scenarios meeting",
                f"{gate['single_scenarios_meeting']}/{gate['single_scenarios_total']}",
            ),
            (
                "MMG-UC instances meeting under at least one scheduled solver",
                f"{gate['mmg_instances_meeting']}/{gate['mmg_instances_total']}",
            ),
            (
                "MMG-UC solver runs",
                f"{coverage['mmg_runs']} ({coverage['mmg_highs_runs']} HiGHS + "
                f"{coverage['mmg_cpsat_runs']} CP-SAT)",
            ),
            ("Escalated instances (every scheduled solver missed)", str(len(gate["mmg_instance_escalations"]))),
            ("Failing solver runs (including covered)", str(len(gate["failing_solver_runs"]))),
            ("Worst-case solve time", f"{gate['worst_case_solve_time_s']:.3f} s"),
            ("Worst-case wall time", f"{gate['worst_case_wall_time_s']:.3f} s"),
            ("Worst-case certified gap", f"{gate['worst_case_certified_gap_pct']:.5f}%"),
            ("Escalation triggered", "yes" if gate["escalation_triggered"] else "no"),
            ("Gate outcome", gate["outcome"]),
        )
        for item, value in summary_rows:
            self.assertIn(f"| {item} | {value} |", self.note, item)

        run_by_key = {
            (run["n_microgrids"], run["horizon_hours"], run["seed"], run["solver"]): run for run in runs
        }

        def _status_name(record: dict) -> str:
            run = run_by_key[(record["n_microgrids"], record["horizon_hours"], record["seed"], record["solver"])]
            return str(run.get("status_name", run.get("status")))

        escalated_header = (
            "| M | T | Seed | Solver | Status | Certified gap % | Solve s | Wall s | Reason |"
        )
        self.assertIn(escalated_header, self.note)
        escalated = sorted(
            gate["strict_unsolved_runs"],
            key=lambda record: (
                record["n_microgrids"],
                record["horizon_hours"],
                record["seed"],
                record["solver"],
            ),
        )
        escalated_keys = {
            (record["n_microgrids"], record["horizon_hours"], record["seed"], record["solver"])
            for record in escalated
        }
        for record in escalated:
            self.assertIn(
                _mmg_problem_row(record, _status_name(record)) + f"{record['reason']} |",
                self.note,
                f"M={record['n_microgrids']} T={record['horizon_hours']} seed={record['seed']}",
            )

        covered_header = (
            "| M | T | Seed | Solver | Status | Certified gap % | Solve s | Wall s | Covered by | Reason |"
        )
        self.assertIn(covered_header, self.note)
        covered = [
            record
            for record in sorted(
                gate["failing_solver_runs"],
                key=lambda record: (
                    record["n_microgrids"],
                    record["horizon_hours"],
                    record["seed"],
                    record["solver"],
                ),
            )
            if (record["n_microgrids"], record["horizon_hours"], record["seed"], record["solver"])
            not in escalated_keys
        ]
        self.assertEqual(len(covered), 5)
        for record in covered:
            point = next(
                family
                for family in self.receipt["mmg_uc"]["grid"]
                if family["n_microgrids"] == record["n_microgrids"]
                and family["horizon_hours"] == record["horizon_hours"]
            )
            instance = next(
                item for item in point["instance_results"] if item["seed"] == record["seed"]
            )
            covered_by = ", ".join(
                _solver_label(str(solver["solver"]))
                for solver in instance["solvers"]
                if solver.get("meets_gate_target")
            )
            self.assertIn(
                _mmg_problem_row(record, _status_name(record)) + f"{covered_by} | {record['reason']} |",
                self.note,
                f"M={record['n_microgrids']} T={record['horizon_hours']} seed={record['seed']}",
            )

        pwl_header = "| Case | Max measured gap USD | Analytic bound USD | Max gap / bound |"
        self.assertIn(pwl_header, self.note)
        single_pwl = [
            (record["pwl_approximation_gap_usd"], record["pwl_error_bound_usd"])
            for scenario in self.receipt["single_microgrid"]["scenarios"]
            for record in scenario["solvers"]
            if "pwl_approximation_gap_usd" in record
        ]
        mmg_pwl = [
            (run["pwl_approximation_gap_usd"], run["pwl_error_bound_usd"])
            for run in runs
            if run.get("pwl_approximation_gap_usd") is not None
        ]
        self.assertEqual(len(mmg_pwl), 25)
        for label, pairs in (
            ("Single microgrid (12 MILP runs)", single_pwl),
            (f"MMG-UC ({len(mmg_pwl)} certified runs)", mmg_pwl),
        ):
            max_gap = max(gap for gap, _ in pairs)
            max_bound = max(bound for _, bound in pairs)
            max_ratio = max(gap / bound for gap, bound in pairs)
            self.assertIn(
                f"| {label} | {max_gap:.6f} | {max_bound:.6f} | {max_ratio * 100.0:.3f}% |",
                self.note,
                label,
            )

    def test_live_replay_matches_receipt(self) -> None:
        live = _single_results()
        for scenario in self.receipt["single_microgrid"]["scenarios"]:
            name = scenario["scenario"]
            bundle = live[name]
            by_solver = {record["solver"]: record for record in scenario["solvers"]}
            self.assertAlmostEqual(
                by_solver["exact_dp_N50"]["total_cost_usd"],
                bundle["dp50"]["total_cost_usd"],
                delta=1e-6,
                msg=f"{name}/dp50",
            )
            self.assertAlmostEqual(
                by_solver["exact_dp_N400"]["total_cost_usd"],
                bundle["dp400"]["total_cost_usd"],
                delta=1e-6,
                msg=f"{name}/dp400",
            )
            self.assertAlmostEqual(
                by_solver["scipy_highs_milp_upstream_parity"]["total_cost_usd"],
                bundle["parity"]["exact_nonlinear_cost_usd"],
                delta=1e-6,
                msg=f"{name}/upstream_parity",
            )
            self.assertAlmostEqual(
                by_solver["scipy_highs_milp_engineering_standard"]["total_cost_usd"],
                bundle["engineering"]["exact_nonlinear_cost_usd"],
                delta=1e-6,
                msg=f"{name}/engineering_standard",
            )

        # Live replay uses the configured time limit, PWL segment count, gap target and
        # worker settings (never the previously hardcoded 30 s / 8 workers).
        for n_microgrids in (1, 4):
            highs_receipt = self._mmg_run(n_microgrids, 24, 0, "scipy_highs_milp")
            highs_live = _mmg_highs(n_microgrids, 0)
            self.assertEqual(highs_live["n_pwl_segments"], runner.MMG_PWL_SEGMENTS)
            self.assertLessEqual(highs_live["solve_time_s"], runner.GATE_TIME_LIMIT_S)
            self.assertAlmostEqual(
                highs_receipt["exact_nonlinear_cost_usd"],
                highs_live["exact_nonlinear_cost_usd"],
                delta=1e-6,
                msg=f"M={n_microgrids}/highs",
            )

            cpsat_receipt = self._mmg_run(n_microgrids, 24, 0, "ortools_cpsat")
            cpsat_live = _mmg_cpsat(n_microgrids, 0)
            self.assertEqual(uc.CPSAT_NUM_SEARCH_WORKERS, 1)
            # The live call uses the configured 60 s / 1-worker budget. Capture overhead can
            # push a machine-dependent call past 60 s, which is recorded honestly rather than
            # treated as a passing gate result.
            self.assertIsNotNone(cpsat_live["solve_time_s"])
            self.assertGreater(float(cpsat_live["solve_time_s"]), 0.0)
            if cpsat_live["solve_time_s"] > runner.MMG_TIME_LIMIT_S:
                self.assertFalse(runner._gate_targets(cpsat_live)["latency_meets_target"])
            if cpsat_live["has_incumbent"]:
                rel = abs(
                    cpsat_receipt["exact_nonlinear_cost_usd"]
                    - cpsat_live["exact_nonlinear_cost_usd"]
                ) / max(abs(cpsat_live["exact_nonlinear_cost_usd"]), 1e-9)
                self.assertLessEqual(rel, 0.005, f"M={n_microgrids} CP-SAT relative gap {rel:.6f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
