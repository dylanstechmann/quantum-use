#!/usr/bin/env python3
"""Unit tests for EXP-001 mathematical equivalence, MILP exactness, and QAOA statevector propagator."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_exp001 as exp  # noqa: E402


def dense_mixer_hamiltonian(n_qubits: int) -> np.ndarray:
    """Explicit 2^n x 2^n Pauli-X sum matrix for independent unitary verification."""
    dim = 1 << n_qubits
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for z in range(dim):
        for q in range(n_qubits):
            mat[z, z ^ (1 << q)] += 1.0
    return mat


class Exp001MathTests(unittest.TestCase):
    def test_deterministic_instance_generation_and_positive_objectives(self):
        d1 = exp.generate_instances(num_instances=20, seed=exp.DEFAULT_SEED)
        d2 = exp.generate_instances(num_instances=20, seed=exp.DEFAULT_SEED)
        self.assertEqual(exp.canonical_json_bytes(d1), exp.canonical_json_bytes(d2))
        self.assertEqual(exp.canonical_json_bytes(d1), exp.INSTANCES_PATH.read_bytes())
        self.assertEqual(20, len(d1["instances"]))

        feas_idx = exp.feasible_state_indices(4, 4)
        self.assertEqual(24, len(feas_idx))
        for inst in d1["instances"]:
            for z in feas_idx:
                bits = exp.bitstring_to_array(int(z), 16)
                self.assertTrue(exp.is_feasible_assignment(bits, 4, 4))
                self.assertGreater(exp.evaluate_constrained_objective(inst, bits), 0.0)

    def test_qubo_matches_constrained_objective_and_certifies_penalty_dominance(self):
        dataset, _ = exp.load_or_generate_instances()
        feas_idx = exp.feasible_state_indices(4, 4)
        feas_mask = np.zeros(1 << 16, dtype=bool)
        feas_mask[feas_idx] = True

        for inst in dataset["instances"]:
            energies, zz_pairs = exp.qubo_diagonal_energies(inst)
            self.assertGreater(zz_pairs, 48)
            feas_energies = []
            for z in feas_idx:
                bits = exp.bitstring_to_array(int(z), 16)
                obj = exp.evaluate_constrained_objective(inst, bits)
                self.assertAlmostEqual(obj, float(energies[int(z)]), places=9)
                feas_energies.append(obj)

            max_feasible = max(feas_energies)
            min_infeasible = float(np.min(energies[~feas_mask]))
            self.assertGreater(
                min_infeasible,
                max_feasible,
                f"Infeasible state beat feasible state on {inst['instance_id']}",
            )

    def test_highs_milp_matches_exact_bruteforce_on_all_20_instances(self):
        dataset, _ = exp.load_or_generate_instances()
        for inst in dataset["instances"]:
            bf = exp.solve_bruteforce_feasible(inst)
            milp_res = exp.solve_milp_highs(inst)
            self.assertTrue(milp_res["feasible"])
            self.assertAlmostEqual(bf["objective"], milp_res["objective"], places=9)
            self.assertAlmostEqual(bf["objective"], milp_res["milp_fun"], places=9)

    def test_bit_strided_qaoa_statevector_matches_dense_matrix_exponential(self):
        # 2x2 assignment -> 4 qubits (16-dimensional Hilbert space) for exact dense expm check.
        small_dataset = exp.generate_instances(num_instances=1, num_robots=2, num_tasks=2, seed=42)
        inst = small_dataset["instances"][0]
        cost_diag, _ = exp.qubo_diagonal_energies(inst)
        scale = float(inst["penalty_weight"])
        gammas = np.array([0.37, 1.19, 0.82])
        betas = np.array([0.41, 0.23, 0.95])

        psi_fast = exp.qaoa_statevector(cost_diag, 4, gammas, betas, gamma_scale=scale)
        self.assertAlmostEqual(1.0, float(np.vdot(psi_fast, psi_fast).real), places=12)

        h_cost = np.diag(cost_diag / scale)
        h_mix = dense_mixer_hamiltonian(4)
        psi_ref = np.full(16, 1.0 / 4.0, dtype=np.complex128)
        for g, b in zip(gammas, betas):
            psi_ref = expm(-1j * b * h_mix) @ (expm(-1j * g * h_cost) @ psi_ref)

        self.assertTrue(np.allclose(psi_fast, psi_ref, atol=1e-12, rtol=1e-12))

    def test_small_end_to_end_benchmark_run_is_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            inst_path = tmp_dir / "instances.json"
            res1_path = tmp_dir / "results1.json"
            res2_path = tmp_dir / "results2.json"

            small_data = exp.generate_instances(num_instances=2, seed=exp.DEFAULT_SEED)
            exp.write_canonical_json(inst_path, small_data)

            r1 = exp.run_benchmark(
                instances_path=inst_path,
                results_path=res1_path,
                depths=(1,),
                num_restarts=2,
                maxiter=20,
                shots=256,
            )
            r2 = exp.run_benchmark(
                instances_path=inst_path,
                results_path=res2_path,
                depths=(1,),
                num_restarts=2,
                maxiter=20,
                shots=256,
            )
            self.assertEqual(r1["instances_sha256"], r2["instances_sha256"])
            self.assertEqual(
                r1["qaoa_summary"]["p1"]["mean_raw_shot_feasible_rate_pct"],
                r2["qaoa_summary"]["p1"]["mean_raw_shot_feasible_rate_pct"],
            )
            self.assertEqual(
                r1["qaoa_summary"]["p1"]["mean_exact_feasible_prob_pct"],
                r2["qaoa_summary"]["p1"]["mean_exact_feasible_prob_pct"],
            )
            saved = json.loads(res1_path.read_bytes())
            self.assertEqual(r1["results_sha256"], exp.sha256_file(res1_path))
            self.assertEqual(saved, {key: value for key, value in r1.items() if key != "results_sha256"})
            self.assertIsNone(saved["preregistered_thresholds_by_depth"])
            self.assertIsNone(saved["all_thresholds_met"])
            self.assertIsInstance(saved["instances"][0]["qaoa"]["p1"]["restarts"][0]["optimizer_converged"], bool)
            assignments_checked = 0
            for instance, row in zip(small_data["instances"], saved["instances"], strict=True):
                for restart in row["qaoa"]["p1"]["restarts"]:
                    state = restart["best_feasible_state_index"]
                    if restart["sampled_feasible_shots"]:
                        bits = exp.bitstring_to_array(state, 16)
                        self.assertTrue(exp.is_feasible_assignment(bits, 4, 4))
                        self.assertAlmostEqual(
                            exp.evaluate_constrained_objective(instance, bits), restart["best_feasible_objective"]
                        )
                        assignments_checked += 1
                    else:
                        self.assertIsNone(state)
            self.assertGreater(assignments_checked, 0)


class Exp001ReviewTests(unittest.TestCase):
    def test_existing_paths_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            instances = folder / "instances.json"
            results = folder / "results.json"
            _, digest = exp.load_or_generate_instances(instances, regenerate=True)
            self.assertEqual(digest, exp.FROZEN_INSTANCES_SHA256)
            exp.write_canonical_json(results, {"preserve": True})
            original_results = results.read_bytes()
            with patch.object(exp, "solve_milp_highs") as solve:
                with self.assertRaises(FileExistsError):
                    exp.run_benchmark(instances_path=instances, results_path=results)
                with self.assertRaisesRegex(ValueError, "different paths"):
                    exp.run_benchmark(instances_path=instances, results_path=instances)
                with self.assertRaises(FileExistsError):
                    exp.load_or_generate_instances(instances, regenerate=True)
                solve.assert_not_called()
            self.assertEqual(exp.sha256_file(instances), digest)
            self.assertEqual(results.read_bytes(), original_results)

    def test_cli_requires_explicit_output(self):
        with redirect_stderr(io.StringIO()) as errors, patch.object(exp, "run_benchmark") as run:
            with self.assertRaises(SystemExit) as exc:
                exp.main([])
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--results", errors.getvalue())
        run.assert_not_called()

    def test_cli_rejects_regenerate_into_frozen_input(self):
        frozen_relative = str(exp.INSTANCES_PATH)
        for argv in (
            ["--regenerate", "--results", "unused.json"],
            ["--regenerate", "--instances", frozen_relative, "--results", "unused.json"],
        ):
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()) as errors, patch.object(exp, "run_benchmark") as run:
                    with self.assertRaises(SystemExit) as exc:
                        exp.main(argv)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("frozen input", errors.getvalue())
                run.assert_not_called()

    def test_cli_reports_existing_output_as_usage_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            instances = folder / "instances.json"
            exp.load_or_generate_instances(instances, regenerate=True)
            results = folder / "results.json"
            results.write_text("{}", encoding="utf-8")
            with redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as exc:
                    exp.main(["--instances", str(instances), "--results", str(results)])
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("Refusing to overwrite", errors.getvalue())
            self.assertEqual("{}", results.read_text(encoding="utf-8"))

    def test_missing_and_unexpected_inputs_are_rejected_before_solving(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, "solve_milp_highs") as solve:
            folder = Path(tmp)
            instances = folder / "instances.json"
            results = folder / "results.json"
            with self.assertRaisesRegex(ValueError, "regular instances JSON file"):
                exp.run_benchmark(instances_path=instances, results_path=results)
            self.assertFalse(instances.exists())

            instances.write_bytes(b" " * (exp.MAX_INSTANCES_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "exceeds"):
                exp.run_benchmark(instances_path=instances, results_path=results)

            data = exp.generate_instances(num_instances=1)
            data["instances"][0]["num_tasks"] = 3
            instances.write_bytes(exp.canonical_json_bytes(data))
            with self.assertRaisesRegex(ValueError, "frozen EXP-001 data or a seeded prefix"):
                exp.run_benchmark(instances_path=instances, results_path=results)
            solve.assert_not_called()
            self.assertFalse(results.exists())

    def test_thresholds_require_one_depth_to_meet_them_all(self):
        passing = {
            "instances_with_feasible_best_restart": 20,
            "mean_best_restart_gap_pct": 0.25,
            "median_instance_5_restart_time_s": 0.09,
            "complete_seed_suites": 5,
            "cross_seed_suite_mean_gap_std_pct": 0.25,
            "mean_raw_shot_feasible_rate_pct": 55.0,
        }
        fast_but_incomplete = dict(passing, mean_best_restart_gap_pct=0.0, complete_seed_suites=4)
        _, all_met = exp.assess_preregistered_thresholds({"p1": fast_but_incomplete, "p2": passing}, 0.01)
        self.assertTrue(all_met)
        scores, all_met = exp.assess_preregistered_thresholds(
            {"p1": fast_but_incomplete, "p2": dict(passing, median_instance_5_restart_time_s=0.11)}, 0.01
        )
        self.assertFalse(all_met)
        self.assertFalse(scores["p1"]["reliability_met"])
        self.assertFalse(scores["p2"]["wall_clock_met"])

    def test_historical_receipt_integrity_and_reliability_coverage(self):
        report = (EXP_DIR.parent / "EXP-001.md").read_text(encoding="utf-8")
        raw = (EXP_DIR / "results.json").read_bytes()
        receipt = json.loads(raw)
        self.assertIn(exp.sha256_bytes(raw), report)
        self.assertIn(receipt["script_sha256"], report)
        self.assertEqual(receipt["instances_sha256"], exp.sha256_file(exp.INSTANCES_PATH))
        entries = receipt["instances"]
        self.assertEqual(len(entries), 20)
        summaries = {key: exp.summarize_depth(entries, key) for key in ("p1", "p2", "p3")}
        for key in ("p1", "p2"):
            self.assertLess(summaries[key]["complete_seed_suites"], exp.DEFAULT_NUM_RESTARTS)
            self.assertIsNone(summaries[key]["cross_seed_suite_mean_gap_std_pct"])
        self.assertEqual(summaries["p3"]["complete_seed_suites"], exp.DEFAULT_NUM_RESTARTS)
        self.assertAlmostEqual(summaries["p3"]["cross_seed_suite_mean_gap_std_pct"], 0.58966822)
        for key, summary in summaries.items():
            restarts = [run for row in entries for run in row["qaoa"][key]["restarts"]]
            self.assertEqual(len(restarts), 100)
            total_feasible = sum(run["sampled_feasible_shots"] for run in restarts)
            self.assertAlmostEqual(
                summary["mean_raw_shot_feasible_rate_pct"], 100 * total_feasible / (len(restarts) * 4096)
            )
        scores, all_met = exp.assess_preregistered_thresholds(
            summaries, receipt["milp_highs_summary"]["median_solve_time_s"]
        )
        self.assertFalse(all_met)
        for score in scores.values():
            self.assertEqual(score, receipt["preregistered_thresholds"])


if __name__ == "__main__":
    unittest.main()
