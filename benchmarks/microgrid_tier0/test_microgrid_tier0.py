#!/usr/bin/env python3
"""Pre-receipt and frozen-receipt tests for the MICROGRID-TIER0 benchmark.

Pre-receipt checks cover the frozen data and upstream DP parity against the committed
51-point references, single-microgrid MILP parity/ordering, coupled MMG-UC generation
and verifier rejection, HiGHS/CP-SAT cross-solver agreement, and the runner's
path/integrity guards.

Frozen-receipt checks pin ``results.json`` by SHA-256 and canonical bytes, verify its
provenance, config constants, gate outcome, and rendered review-note tables, exercise
``runner.main(["--verify-receipt", ...])`` against the frozen, tampered, and malformed
inputs, and replay the single-microgrid and M=1/M=4 MMG-UC seed-0 solves to confirm the
recorded costs reproduce.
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
RESULTS_SHA256 = "b1dee1f0de00f5f39ce0e52cd78313b2da8e3bcd6bccfa94eda4a6adfe5242e5"
FROZEN_COMMIT = "dc1462d129389fe5d1aa943f49034114738924ae"
RESULTS_PATH = BENCH_DIR / "results.json"
REVIEW_NOTE_PATH = REPO_ROOT / "reviews" / "2027-01-01-microgrid-tier0-grounding.md"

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
                n_pwl_segments=60,
                time_limit_s=30.0,
            )
            engineering = single.solve_single_milp(
                data,
                fault_hours,
                mode="engineering_standard",
                n_pwl_segments=60,
                time_limit_s=30.0,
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


def _mmg_highs(n_microgrids: int, seed: int) -> dict:
    key = ("highs", n_microgrids, seed)
    if key not in _MMG_CACHE:
        data = load_data()
        inst = uc.generate_mmg_uc_instance(data, n_microgrids, 24, seed)
        _MMG_CACHE[key] = uc.solve_mmg_uc_highs(
            inst, time_limit_s=30.0, mip_rel_gap=1e-4, n_pwl_segments=12
        )
    return _MMG_CACHE[key]


def _mmg_cpsat(n_microgrids: int, seed: int) -> dict:
    key = ("cpsat", n_microgrids, seed)
    if key not in _MMG_CACHE:
        data = load_data()
        inst = uc.generate_mmg_uc_instance(data, n_microgrids, 24, seed)
        _MMG_CACHE[key] = uc.solve_mmg_uc_cpsat(inst, time_limit_s=30.0, n_pwl_segments=12)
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
        feeder_cap_kw=np.full(4, 100.0),
        reserve_req_kw=np.zeros(4),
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
        dg_ramp_kw=np.array([40.0]),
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


def _synthetic_receipt() -> dict:
    single_section = {"scenarios": [], "single_gate_meets_target": True}
    mmg_section = {"grid": [], "runs": []}
    return {
        "schema_version": runner.SCHEMA_VERSION,
        "benchmark_id": runner.BENCHMARK_ID,
        "stage": runner.STAGE,
        "provenance": {
            "data_sha256": runner.MICROGRID_DATA_SHA256,
            "source_sha256": {name: runner.sha256_file(BENCH_DIR / name) for name in SOURCE_FILES},
            "git_uncommitted_changes": False,
        },
        "config": {
            "single": {
                "dp_steps": [int(n) for n in runner.SINGLE_DP_STEPS],
                "pwl_segments": runner.SINGLE_PWL_SEGMENTS,
                "milp_time_limit_s": runner.SINGLE_MILP_TIME_LIMIT_S,
            },
            "mmg": {
                "pwl_segments": runner.MMG_PWL_SEGMENTS,
                "time_limit_s": runner.MMG_TIME_LIMIT_S,
                "mip_rel_gap": runner.MMG_MIP_REL_GAP,
            },
            "gate": {
                "target_mip_rel_gap_pct": runner.GATE_TARGET_MIP_REL_GAP_PCT,
                "time_limit_s": runner.GATE_TIME_LIMIT_S,
            },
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
        self.assertEqual(attribution["upstream_repo"], "YanbinLin94/An-Imitation-Learning-Method-with-Multi-Virtual-Agents-for-Microgrid-Energy-Optimization")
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
            for mode in ("upstream_parity", "engineering_standard"):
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
                self.assertLessEqual(sol["certified_nonlinear_rel_gap"] * 100.0, 0.5)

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

    def test_deterministic_for_same_seed(self) -> None:
        for field in (
            "load_kw",
            "ren_kw",
            "feeder_cap_kw",
            "reserve_req_kw",
            "fault_mask",
            "es_kwh",
            "dg_max_kw",
            "dg_ramp_kw",
        ):
            self.assertTrue(np.array_equal(getattr(self.inst_a, field), getattr(self.inst_b, field)), field)

    def test_different_seed_differs(self) -> None:
        self.assertFalse(np.array_equal(self.inst_a.load_kw, self.inst_seed1.load_kw))
        self.assertFalse(np.array_equal(self.inst_a.dg_max_kw, self.inst_seed1.dg_max_kw))

    def test_shapes_and_invariants(self) -> None:
        inst = self.inst_a
        self.assertEqual(inst.load_kw.shape, (2, 24))
        self.assertEqual(inst.ren_kw.shape, (2, 24))
        self.assertEqual(inst.fault_mask.shape, (24,))
        self.assertEqual(inst.fault_mask.dtype, np.dtype(bool))
        self.assertTrue(np.any(inst.fault_mask))
        self.assertFalse(np.all(inst.fault_mask))
        self.assertFalse(np.any(inst.fault_mask[0:9]))

        peak_agg = float(np.max(np.sum(inst.load_kw, axis=0)))
        expected_cap = np.where(inst.fault_mask, 0.0, round(uc.FEEDER_CAP_LOAD_FRAC * peak_agg, 1))
        self.assertTrue(np.allclose(inst.feeder_cap_kw, expected_cap))
        self.assertTrue(np.all(inst.feeder_cap_kw[inst.fault_mask] == 0.0))

        agg_net_pos = np.maximum(0.0, np.sum(inst.load_kw - inst.ren_kw, axis=0))
        expected_reserve = np.where(
            inst.fault_mask, np.round(uc.SPINNING_RESERVE_FRAC * agg_net_pos, 1), 0.0
        )
        self.assertTrue(np.allclose(inst.reserve_req_kw, expected_reserve))
        self.assertTrue(np.all(inst.reserve_req_kw >= 0.0))
        self.assertGreater(float(np.sum(inst.reserve_req_kw)), 0.0)
        self.assertTrue(np.all(inst.reserve_req_kw[~inst.fault_mask] == 0.0))

        self.assertTrue(np.all(inst.dg_max_kw >= inst.dg_min_kw))
        self.assertTrue(np.all(inst.dg_ramp_kw >= inst.dg_min_kw))
        self.assertTrue(np.all(inst.soc_end_min <= inst.soc_init))
        self.assertTrue(np.allclose(inst.price_sell, uc.FEED_IN_TARIFF_RATIO * inst.price_buy))
        self.assertTrue(np.allclose(inst.load_kw, np.round(inst.load_kw, 1)))
        self.assertTrue(np.allclose(inst.ren_kw, np.round(inst.ren_kw, 1)))
        self.assertEqual(inst.tie_limit_kw, 150.0)
        self.assertEqual(inst.min_up_hours, 3)
        self.assertEqual(inst.min_down_hours, 2)
        self.assertTrue(np.all(inst.dg_ramp_kw >= 35.0))
        self.assertTrue(np.all(inst.dg_ramp_kw <= 50.0))

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, 0, 24, 0)
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, True, 24, 0)
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, 1, 25, 0)
        with self.assertRaises(ValueError):
            uc.generate_mmg_uc_instance(self.data, 1, 20, 0)


class TestMmgUcVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.inst = _synth_instance()

    def _verify(self, sol: dict) -> dict:
        return uc.verify_mmg_uc_solution(self.inst, sol)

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
        object.__setattr__(faulting, "reserve_req_kw", np.array([5.0, 0.0, 0.0, 0.0]))
        object.__setattr__(faulting, "feeder_cap_kw", np.array([0.0, 100.0, 100.0, 100.0]))
        with self.assertRaises(ValueError):
            uc.verify_mmg_uc_solution(faulting, _synth_solution(faulting))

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
        self.assertLessEqual(res["max_constraint_violation"], 1e-4)
        self.assertGreater(res["exact_nonlinear_cost_usd"], 0.0)
        self.assertLessEqual(res["mip_rel_gap_pct"], runner.GATE_TARGET_MIP_REL_GAP_PCT)

    def test_m4_solved_and_verified(self) -> None:
        res = _mmg_highs(4, 0)
        self.assertEqual(res["status"], 0)
        self.assertTrue(res["optimal"])
        self.assertLessEqual(res["max_constraint_violation"], 1e-4)
        self.assertLessEqual(res["certified_nonlinear_gap_pct"], runner.GATE_TARGET_MIP_REL_GAP_PCT)


class TestCpSatCrossSolver(unittest.TestCase):
    def _assert_parity(self, n_microgrids: int) -> None:
        highs = _mmg_highs(n_microgrids, 0)
        cpsat = _mmg_cpsat(n_microgrids, 0)
        self.assertIn(cpsat["status"], ("OPTIMAL", "FEASIBLE"))
        self.assertIsNotNone(cpsat["exact_nonlinear_cost_usd"])
        self.assertLessEqual(cpsat["max_constraint_violation"], 1e-3)
        self.assertLessEqual(cpsat["mip_rel_gap_pct"], runner.GATE_TARGET_MIP_REL_GAP_PCT)
        rel = abs(cpsat["exact_nonlinear_cost_usd"] - highs["exact_nonlinear_cost_usd"]) / max(
            abs(highs["exact_nonlinear_cost_usd"]), 1e-9
        )
        self.assertLessEqual(rel, 0.005, f"M={n_microgrids} relative cost gap {rel:.6f}")

    def test_m1_cpsat_matches_highs(self) -> None:
        self._assert_parity(1)

    def test_m4_cpsat_matches_highs(self) -> None:
        self._assert_parity(4)


class TestRunnerGuards(unittest.TestCase):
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

    def test_synthetic_receipt_verification(self) -> None:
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
        payload["config"]["gate"]["target_mip_rel_gap_pct"] = 5.0
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(payload)

    def test_receipt_verification_mixed_seed_robust_failure_consistency(self) -> None:
        payload = _synthetic_receipt()
        mmg_section = {
            "grid": [
                {
                    "n_microgrids": 8,
                    "horizon_hours": 72,
                    "seeds": [0, 1],
                    "run_cpsat": False,
                    "instance_results": [
                        {
                            "seed": 0,
                            "instance_meets_target": False,
                            "solvers": [
                                {
                                    "solver": "scipy_highs_milp",
                                    "meets_gate_target": False,
                                    "optimal": False,
                                    "mip_rel_gap_pct": 1.0,
                                }
                            ],
                        },
                        {
                            "seed": 1,
                            "instance_meets_target": True,
                            "solvers": [
                                {
                                    "solver": "scipy_highs_milp",
                                    "meets_gate_target": True,
                                    "optimal": True,
                                    "mip_rel_gap_pct": 0.0,
                                }
                            ],
                        },
                    ],
                    "family_solved_all_seeds": False,
                    "robust_failure": False,
                }
            ],
            "runs": [],
        }
        payload["mmg_uc"] = mmg_section
        payload["gate"] = runner.evaluate_gate(payload["single_microgrid"], mmg_section)
        runner.verify_receipt_object(payload)

        tampered = copy.deepcopy(payload)
        tampered["mmg_uc"]["grid"][0]["robust_failure"] = True
        with self.assertRaises(ValueError):
            runner.verify_receipt_object(tampered)

    def test_gate_evaluator_robust_failure(self) -> None:
        single_section = {
            "scenarios": [{"scenario": "fault_none", "meets_gate_target": True}],
            "single_gate_meets_target": True,
        }
        mmg_section = {
            "grid": [
                {
                    "n_microgrids": 8,
                    "horizon_hours": 24,
                    "run_cpsat": True,
                    "robust_failure": True,
                    "family_solved_all_seeds": False,
                    "instance_results": [
                        {
                            "seed": 0,
                            "instance_meets_target": False,
                            "solvers": [
                                {"solver": "scipy_highs_milp", "meets_gate_target": False},
                                {"solver": "ortools_cpsat", "meets_gate_target": False},
                            ],
                        },
                        {
                            "seed": 1,
                            "instance_meets_target": False,
                            "solvers": [
                                {"solver": "scipy_highs_milp", "meets_gate_target": False},
                                {"solver": "ortools_cpsat", "meets_gate_target": False},
                            ],
                        },
                    ],
                }
            ],
            "runs": [],
        }
        gate = runner.evaluate_gate(single_section, mmg_section)
        self.assertTrue(gate["escalation_triggered"])
        self.assertEqual(gate["outcome"], "bottleneck_requires_exp005_preregistration")
        self.assertEqual(
            gate["robust_failure_grid_points"], [{"n_microgrids": 8, "horizon_hours": 24}]
        )
        self.assertEqual(
            gate["strict_unsolved_instances"],
            [
                {"n_microgrids": 8, "horizon_hours": 24, "seed": 0},
                {"n_microgrids": 8, "horizon_hours": 24, "seed": 1},
            ],
        )
        self.assertEqual(
            gate["both_solvers_miss_instances"],
            [
                {"n_microgrids": 8, "horizon_hours": 24, "seed": 0},
                {"n_microgrids": 8, "horizon_hours": 24, "seed": 1},
            ],
        )

    def test_gate_evaluator_mixed_seed_is_not_robust_failure(self) -> None:
        single_section = {
            "scenarios": [{"scenario": "fault_none", "meets_gate_target": True}],
            "single_gate_meets_target": True,
        }
        mmg_section = {
            "grid": [
                {
                    "n_microgrids": 8,
                    "horizon_hours": 72,
                    "run_cpsat": False,
                    "robust_failure": False,
                    "family_solved_all_seeds": False,
                    "instance_results": [
                        {
                            "seed": 0,
                            "instance_meets_target": False,
                            "solvers": [{"solver": "scipy_highs_milp", "meets_gate_target": False}],
                        },
                        {
                            "seed": 1,
                            "instance_meets_target": True,
                            "solvers": [{"solver": "scipy_highs_milp", "meets_gate_target": True}],
                        },
                    ],
                }
            ],
            "runs": [],
        }
        gate = runner.evaluate_gate(single_section, mmg_section)
        self.assertFalse(gate["escalation_triggered"])
        self.assertEqual(gate["outcome"], "classically_solved")
        self.assertEqual(gate["robust_failure_grid_points"], [])
        self.assertEqual(
            gate["strict_unsolved_instances"], [{"n_microgrids": 8, "horizon_hours": 72, "seed": 0}]
        )
        self.assertEqual(gate["both_solvers_miss_instances"], [])

    def test_gate_evaluator_family_solved(self) -> None:
        single_section = {
            "scenarios": [{"scenario": "fault_none", "meets_gate_target": True}],
            "single_gate_meets_target": True,
        }
        mmg_section = {
            "grid": [
                {
                    "n_microgrids": 4,
                    "horizon_hours": 24,
                    "run_cpsat": False,
                    "robust_failure": False,
                    "family_solved_all_seeds": True,
                    "instance_results": [
                        {
                            "seed": 0,
                            "instance_meets_target": True,
                            "solvers": [{"solver": "scipy_highs_milp", "meets_gate_target": True}],
                        }
                    ],
                }
            ],
            "runs": [],
        }
        gate = runner.evaluate_gate(single_section, mmg_section)
        self.assertFalse(gate["escalation_triggered"])
        self.assertEqual(gate["outcome"], "classically_solved")
        self.assertEqual(gate["robust_failure_grid_points"], [])


class TestFrozenReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = RESULTS_PATH.read_bytes()
        cls.receipt = runner.load_strict_json_text(cls.raw.decode("utf-8"))
        cls.note = REVIEW_NOTE_PATH.read_text(encoding="utf-8")

    def _mmg_run(
        self, n_microgrids: int, horizon_hours: int, seed: int, solver: str
    ) -> dict:
        matches = [
            run
            for run in self.receipt["mmg_uc"]["runs"]
            if run["n_microgrids"] == n_microgrids
            and run["horizon_hours"] == horizon_hours
            and run["seed"] == seed
            and run["solver"] == solver
        ]
        self.assertEqual(len(matches), 1, f"expected one run for M={n_microgrids} T={horizon_hours} seed={seed} {solver}")
        return matches[0]

    def test_results_hash_canonical_and_verify_cli(self) -> None:
        self.assertEqual(runner.sha256_bytes(self.raw), RESULTS_SHA256)
        self.assertEqual(len(self.raw), 65364)
        self.assertNotIn(b"\r\n", self.raw)
        self.assertEqual(runner.render_results_json_bytes(self.receipt), self.raw)
        self.assertEqual(runner.main(["--verify-receipt", str(RESULTS_PATH)]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            copied = tmp_dir / "copy.json"
            runner.write_new_bytes(copied, self.raw)
            self.assertEqual(runner.main(["--verify-receipt", str(copied)]), 0)

            tampered = copy.deepcopy(self.receipt)
            tampered["gate"]["escalation_triggered"] = True
            tampered["gate"]["outcome"] = "bottleneck_requires_exp005_preregistration"
            tampered_path = tmp_dir / "tampered.json"
            runner.write_new_bytes(
                tampered_path, runner.render_results_json_bytes(tampered)
            )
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
        self.assertEqual(gate_cfg["target_mip_rel_gap_pct"], runner.GATE_TARGET_MIP_REL_GAP_PCT)
        self.assertEqual(gate_cfg["time_limit_s"], runner.GATE_TIME_LIMIT_S)
        self.assertEqual(self.receipt["operational"]["marginal_cloud_cost_usd"], 0.0)

    def test_receipt_gate_and_tables(self) -> None:
        gate = self.receipt["gate"]
        self.assertFalse(gate["escalation_triggered"])
        self.assertEqual(gate["outcome"], "classically_solved")
        self.assertTrue(gate["single_all_meet_target"])
        self.assertEqual(gate["robust_failure_grid_points"], [])
        self.assertEqual(
            gate["strict_unsolved_instances"],
            [{"n_microgrids": 8, "horizon_hours": 72, "seed": 0}],
        )
        self.assertEqual(gate["both_solvers_miss_instances"], [])
        self.assertTrue(self.receipt["single_microgrid"]["single_gate_meets_target"])

        self.assertIn(RESULTS_SHA256, self.note)
        self.assertIn(FROZEN_COMMIT, self.note)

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
            parity = scenario["upstream_parity"]
            if parity is None:
                continue
            self.assertIn(
                f"| {scenario['scenario']} | {parity['reference_total_cost_usd']:.6f} | "
                f"{parity['cost_abs_diff']:.3e} | {parity['max_abs_soc_diff']:.3e} | "
                f"{parity['reference_source_xls']} |",
                self.note,
                scenario["scenario"],
            )

        mmg_header = (
            "| M | T | Seed | Solver | Status | Optimal | MIP gap % | "
            "Exact cost USD | Wall s | Meets target |"
        )
        self.assertIn(mmg_header, self.note)
        solver_order = {"scipy_highs_milp": 0, "ortools_cpsat": 1}
        runs = sorted(
            self.receipt["mmg_uc"]["runs"],
            key=lambda run: (
                run["n_microgrids"],
                run["horizon_hours"],
                run["seed"],
                solver_order[run["solver"]],
                run["solver"],
            ),
        )
        for run in runs:
            label = "HiGHS" if run["solver"] == "scipy_highs_milp" else "CP-SAT"
            optimal = "yes" if run["optimal"] else "no"
            gap = (
                "n/a"
                if run["mip_rel_gap_pct"] is None
                else f"{run['mip_rel_gap_pct']:.5f}"
            )
            cost = (
                "n/a"
                if run["exact_nonlinear_cost_usd"] is None
                else f"{run['exact_nonlinear_cost_usd']:.6f}"
            )
            meets = "yes" if run["meets_gate_target"] else "no"
            self.assertIn(
                f"| {run['n_microgrids']} | {run['horizon_hours']} | {run['seed']} | "
                f"{label} | {run['status']} | {optimal} | {gap} | {cost} | "
                f"{run['wall_time_s']:.3f} | {meets} |",
                self.note,
                f"M={run['n_microgrids']} T={run['horizon_hours']} seed={run['seed']} {label}",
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
            if scenario["upstream_parity"] is not None:
                self.assertAlmostEqual(
                    by_solver["exact_dp_N50_upstream_bug_compat"]["total_cost_usd"],
                    bundle["dp50_bug"]["total_cost_usd"],
                    delta=1e-6,
                    msg=f"{name}/dp50_bug",
                )

        for n_microgrids in (1, 4):
            highs_receipt = self._mmg_run(n_microgrids, 24, 0, "scipy_highs_milp")
            highs_live = _mmg_highs(n_microgrids, 0)
            self.assertAlmostEqual(
                highs_receipt["exact_nonlinear_cost_usd"],
                highs_live["exact_nonlinear_cost_usd"],
                delta=1e-6,
                msg=f"M={n_microgrids}/highs",
            )

            cpsat_receipt = self._mmg_run(n_microgrids, 24, 0, "ortools_cpsat")
            cpsat_live = _mmg_cpsat(n_microgrids, 0)
            self.assertIn(cpsat_live["status"], ("OPTIMAL", "FEASIBLE"))
            self.assertLessEqual(cpsat_live["max_constraint_violation"], 1e-3)
            self.assertIsNotNone(cpsat_live["exact_nonlinear_cost_usd"])
            rel = abs(
                cpsat_receipt["exact_nonlinear_cost_usd"]
                - cpsat_live["exact_nonlinear_cost_usd"]
            ) / max(abs(cpsat_live["exact_nonlinear_cost_usd"]), 1e-9)
            self.assertLessEqual(rel, 0.005, f"M={n_microgrids} CP-SAT relative gap {rel:.6f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
