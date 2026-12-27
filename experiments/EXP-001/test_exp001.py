#!/usr/bin/env python3
"""Unit tests for EXP-001 mathematical equivalence, MILP exactness, and QAOA statevector propagator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(json.dumps(d1, sort_keys=True), json.dumps(d2, sort_keys=True))
        self.assertEqual(20, len(d1["instances"]))

        feas_idx = exp.feasible_state_indices(4, 4)
        self.assertEqual(24, len(feas_idx))
        for inst in d1["instances"]:
            for z in feas_idx:
                bits = exp.bitstring_to_array(int(z), 16)
                self.assertTrue(exp.is_feasible_assignment(bits, 4, 4))
                self.assertGreater(exp.evaluate_constrained_objective(inst, bits), 0.0)

    def test_qubo_matches_constrained_objective_and_certifies_penalty_dominance(self):
        dataset = exp.generate_instances(num_instances=5, seed=exp.DEFAULT_SEED)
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
        dataset = exp.generate_instances(num_instances=20, seed=exp.DEFAULT_SEED)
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


if __name__ == "__main__":
    unittest.main()
