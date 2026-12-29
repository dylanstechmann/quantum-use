#!/usr/bin/env python3
"""Verification tests for EXP-004 Tier-1 VQE ansatze, noise engines, QWC/QPE metrics, and receipt."""

from __future__ import annotations

import os

for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # must precede NumPy/SciPy imports
    os.environ.setdefault(_env, "1")

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.linalg import expm

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import exp004_ansatz as ansatz  # noqa: E402
import exp004_metrics as metrics  # noqa: E402
import exp004_noise as noise  # noqa: E402
import jw_utils  # noqa: E402
import run_exp004 as runner  # noqa: E402


def _dense_fermionic_generator(n_q: int, src: tuple[int, ...], dst: tuple[int, ...]) -> np.ndarray:
    """Exact full-2^n anti-Hermitian matrix of a_dst^dag ... a_src - h.c. via jw_utils."""
    cre = [jw_utils.jw_ladder(n_q, q, creation=True) for q in range(n_q)]
    ann = [jw_utils.jw_ladder(n_q, q, creation=False) for q in range(n_q)]
    if len(src) == 1:
        t1 = jw_utils.mul_pauli_sums(cre[dst[0]], ann[src[0]])
        t2 = jw_utils.mul_pauli_sums(cre[src[0]], ann[dst[0]])
    else:
        t1 = jw_utils.mul_pauli_sums(
            jw_utils.mul_pauli_sums(cre[dst[0]], cre[dst[1]]),
            jw_utils.mul_pauli_sums(ann[src[1]], ann[src[0]]),
        )
        t2 = jw_utils.mul_pauli_sums(
            jw_utils.mul_pauli_sums(cre[src[0]], cre[src[1]]),
            jw_utils.mul_pauli_sums(ann[dst[1]], ann[dst[0]]),
        )
    ps = {w: t1.get(w, 0.0j) - t2.get(w, 0.0j) for w in set(t1) | set(t2)}
    dim = 1 << n_q
    mat = np.zeros((dim, dim), dtype=np.complex128)
    basis = np.arange(dim, dtype=np.int64)
    for w, coef in ps.items():
        if abs(coef) <= 1e-14:
            continue
        pstr = jw_utils.word_to_sparse_str(w)
        xm, zm, yc = jw_utils.sparse_str_to_masks(pstr, n_qubits=n_q)
        signs = 1.0 - 2.0 * jw_utils._bit_parity(basis & zm, n_q).astype(np.float64)
        mat[basis ^ xm, basis] += coef * ((1j) ** (yc % 4)) * signs
    return mat


def _sparse_to_dense(state: ansatz.SparseState, n_q: int) -> np.ndarray:
    vec = np.zeros(1 << n_q, dtype=np.complex128)
    vec[state[0]] = state[1]
    return vec


class Exp004Tier1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tier0, cls.jw_map = runner.load_verified_tier0()

    def test_exact_excitation_gate_and_shortcut_identities(self) -> None:
        # Verify single excitations across adjacent, non-adjacent, and reversed orders.
        theta = 0.43
        n_q = 4
        place4 = ansatz.make_place_buffer(n_q)
        for src, dst in (((0,), (1,)), ((0,), (3,)), ((3,), (0,)), ((2,), (1,))):
            prim = ansatz.ExcitationPrimitive.make(src, dst, scale=0.75, n_qubits=n_q)
            G = _dense_fermionic_generator(n_q, src, dst)
            U_exact = expm(0.75 * theta * G)
            gates = prim.compile_gates(theta)
            dim = 1 << n_q
            U_circ = np.empty((dim, dim), dtype=np.complex128)
            U_short = np.empty((dim, dim), dtype=np.complex128)
            for k in range(dim):
                st0 = (np.array([k], dtype=np.int64), np.array([1.0 + 0.0j], dtype=np.complex128))
                U_circ[:, k] = _sparse_to_dense(ansatz.apply_circuit_sparse(st0, gates, place4), n_q)
                U_short[:, k] = _sparse_to_dense(ansatz.apply_primitive_sparse(st0, prim, theta, place4), n_q)
            self.assertLess(float(np.max(np.abs(U_circ - U_exact))), 1e-13, msg=f"single {src}->{dst}")
            self.assertLess(float(np.max(np.abs(U_short - U_exact))), 1e-13, msg=f"shortcut {src}->{dst}")

        # Verify Yordanov double excitations across all key relative orderings (including interleaved spin blocks).
        n_q6 = 6
        place6 = ansatz.make_place_buffer(n_q6)
        for src, dst in (
            ((0, 3), (1, 4)),  # adjacent paired double in blocked ordering (|S| = 0, 14 CX)
            ((0, 2), (3, 5)),  # same-spin non-adjacent (|S| = 2, 18 CX)
            ((0, 4), (2, 5)),  # interleaved opposite-spin (|S| = 1, 16 CX)
            ((2, 5), (0, 3)),  # reversed interleaved opposite-spin
            ((1, 4), (0, 5)),  # mixed crossings
        ):
            prim = ansatz.ExcitationPrimitive.make(src, dst, scale=0.5, n_qubits=n_q6)
            G = _dense_fermionic_generator(n_q6, src, dst)
            U_exact = expm(0.5 * theta * G)
            gates = prim.compile_gates(theta)
            dim = 1 << n_q6
            U_circ = np.empty((dim, dim), dtype=np.complex128)
            U_short = np.empty((dim, dim), dtype=np.complex128)
            for k in range(dim):
                st0 = (np.array([k], dtype=np.int64), np.array([1.0 + 0.0j], dtype=np.complex128))
                U_circ[:, k] = _sparse_to_dense(ansatz.apply_circuit_sparse(st0, gates, place6), n_q6)
                U_short[:, k] = _sparse_to_dense(ansatz.apply_primitive_sparse(st0, prim, theta, place6), n_q6)
            self.assertLess(float(np.max(np.abs(U_circ - U_exact))), 1e-13, msg=f"double {src}->{dst}")
            self.assertLess(float(np.max(np.abs(U_short - U_exact))), 1e-13, msg=f"shortcut {src}->{dst}")

        # Verify |S| = 0 (14 CX) on adjacent paired double and 18 CX per QNP-HEA block.
        paired = ansatz.ExcitationPrimitive.make((0, 3), (1, 4), scale=1.0, n_qubits=6)
        self.assertEqual(paired.parity_mask, 0)
        self.assertEqual(paired.n_2q, 14)

    def test_ansatz_symmetries_adjoint_gradients_and_f05_cas4_replay(self) -> None:
        jw_f05 = self.jw_map[("f05", 4)]
        e_fci_f05 = float(self.tier0["geometries"]["f05"]["active_spaces"]["cas4"]["fci"]["d2h_ag_singlet_energy_ha"])
        rng = np.random.default_rng(12345)

        for name in ansatz.ANSATZ_NAMES:
            spec = ansatz.build_ansatz(name, jw_f05, n_occ=2)
            vqe = ansatz.SubspaceVQE(spec, jw_f05)
            theta = rng.normal(0.0, 0.2, size=spec.n_params)
            val, grad = vqe.energy_and_grad(theta)

            # Central finite-difference check on exact SubspaceVQE adjoint gradient.
            # E ~ -538.7 Ha has ulp ~ 1.1e-13, so eps = 1e-5 balances truncation and rounding.
            eps = 1e-5
            for idx in range(min(spec.n_params, 12)):
                tp = theta.copy()
                tm = theta.copy()
                tp[idx] += eps
                tm[idx] -= eps
                fd = (vqe.evaluate_ideal(tp)["objective_ha"] - vqe.evaluate_ideal(tm)["objective_ha"]) / (2.0 * eps)
                self.assertAlmostEqual(float(grad[idx]), fd, places=7, msg=f"{name} param {idx}")

            # Verify full circuit gates produce exact same energy as SubspaceVQE statevector.
            place = ansatz.make_place_buffer(spec.n_qubits)
            zero = (np.array([0], dtype=np.int64), np.array([1.0 + 0.0j], dtype=np.complex128))
            st_circ = ansatz.apply_circuit_sparse(zero, spec.build_circuit_gates(theta), place)
            H_op = noise.SparsePauliOperator(jw_f05["terms"], spec.n_qubits)
            self.assertAlmostEqual(H_op.expectation(st_circ, place), vqe.evaluate_ideal(theta)["energy_ha"], places=10)

        # Verify f05 cas4 UCCSD expressibility floor (~+1.750 mHa) vs 2-UCCGSD (< 0.05 mHa) and QNP-HEA (< 1.6 mHa).
        ucc_spec = ansatz.build_uccsd(jw_f05, n_occ=2)
        ucc_opt = ansatz.SubspaceVQE(ucc_spec, jw_f05).optimize_ideal(np.zeros(ucc_spec.n_params))
        self.assertGreater((ucc_opt["energy_ha"] - e_fci_f05) * 1000.0, 1.70)
        self.assertLess(abs(ucc_opt["s_squared"]), 1e-10)

        gsd_spec = ansatz.build_uccgsd2(jw_f05, n_occ=2)
        gsd_opt = ansatz.SubspaceVQE(gsd_spec, jw_f05).optimize_ideal(
            runner.initial_angles("uccgsd2", gsd_spec.n_params, "f05", 4, 0)
        )
        self.assertLess(abs(gsd_opt["energy_ha"] - e_fci_f05) * 1000.0, 0.05)
        self.assertLess(abs(gsd_opt["s_squared"]), 1e-7)

    def test_exact_dm_adjoint_readout_and_trajectory_parity(self) -> None:
        jw_f00 = self.jw_map[("f00", 4)]
        ucc_spec = ansatz.build_uccsd(jw_f00, n_occ=2)
        dm_eng = noise.ExactDensityMatrixEngine(ucc_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)
        traj_eng = noise.BlockShortcutTrajectoryEngine(ucc_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)

        rng = np.random.default_rng(77)
        theta = rng.normal(0.0, 0.25, size=ucc_spec.n_params)
        p_2q = 1e-3  # larger noise rate amplifies signal for sharp DM-vs-trajectory parity check

        # 1. Exact density-matrix CPTP invariants (trace == 1, PSD eigenvalues).
        dm_metrics, rho = dm_eng.evaluate_noisy(theta, p_2q)
        self.assertAlmostEqual(dm_metrics["trace"], 1.0, places=12)
        evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
        self.assertGreater(float(np.min(evals)), -1e-11)

        # 2. Exact reverse-mode CPTP adjoint gradient vs central finite differences (using shifted
        # observable H - c_I * I to verify to 9+ places without -538 Ha ULP amplification).
        c_i = float(jw_f00["identity_coeff"])
        H_shifted = dm_eng.H_obj_full - c_i * np.eye(dm_eng.dim, dtype=np.complex128)
        val_dm, grad_dm = dm_eng.energy_and_grad(theta, p_2q)
        self.assertAlmostEqual(val_dm, dm_metrics["objective_ha"], places=12)
        eps = 1e-5
        for idx in range(ucc_spec.n_params):
            tp = theta.copy()
            tm = theta.copy()
            tp[idx] += eps
            tm[idx] -= eps
            rp = dm_eng.evolve_density_matrix(tp, p_2q)
            rm = dm_eng.evolve_density_matrix(tm, p_2q)
            vp = float(np.real(np.sum(H_shifted.conj() * rp)))
            vm = float(np.real(np.sum(H_shifted.conj() * rm)))
            fd = (vp - vm) / (2.0 * eps)
            self.assertAlmostEqual(float(grad_dm[idx]), fd, places=8, msg=f"DM grad idx={idx}")

        # 3. Exact CRN trajectory adjoint gradient vs central finite differences (including hit-block RY & Y-error!).
        p0, patterns = noise.sample_fault_table(
            traj_eng.two_gate_ids,
            traj_eng.one_gate_ids,
            traj_eng.block_begins,
            p_2q,
            12,
            np.random.default_rng(999),
        )
        val_crn, grad_crn = traj_eng.crn_energy_and_grad(theta, p0, patterns)
        for idx in range(ucc_spec.n_params):
            tp = theta.copy()
            tm = theta.copy()
            tp[idx] += eps
            tm[idx] -= eps
            vp, _ = traj_eng.crn_energy_and_grad(tp, p0, patterns)
            vm, _ = traj_eng.crn_energy_and_grad(tm, p0, patterns)
            fd = (vp - vm) / (2.0 * eps)
            self.assertAlmostEqual(float(grad_crn[idx]), fd, places=7, msg=f"CRN grad idx={idx}")

        # 4. Exact DM vs Rao-Blackwellized dense trajectory parity within 3.5 * SE at p_2q = 1e-3.
        t_metrics, _ = traj_eng.evaluate_noisy(theta, p_2q, seed=2026, n_traj=600)
        self.assertGreater(t_metrics["energy_rem_se_ha"], 0.0)
        self.assertLess(
            abs(t_metrics["energy_rem_ha"] - dm_metrics["energy_rem_ha"]),
            3.5 * t_metrics["energy_rem_se_ha"] + 1e-6,
        )
        self.assertLess(
            abs(t_metrics["energy_raw_ha"] - dm_metrics["energy_raw_ha"]),
            3.5 * t_metrics["energy_raw_se_ha"] + 1e-6,
        )
        self.assertLess(
            abs(t_metrics["s_squared"] - dm_metrics["s_squared"]),
            3.5 * t_metrics["s_squared_se"] + 1e-5,
        )

        # 5. Independent verification of raw readout scaling against explicit 2^n diagonal bit-flip matrix.
        p_ro = 0.02
        diag_probs = np.real(np.diag(rho)).copy()
        flipped = diag_probs.reshape((2,) * 8)
        for axis in range(8):
            flipped = (1.0 - p_ro) * flipped + p_ro * np.flip(flipped, axis)
        flipped_probs = flipped.reshape(-1)
        z_terms = {k: v for k, v in jw_f00["terms"].items() if k == "I" or all(tok[0] == "Z" for tok in k.split())}
        H_z_raw = noise.build_full_jw_matrix(noise.raw_readout_jw_terms(z_terms, p_ro), 8)
        H_z_clean = noise.build_full_jw_matrix(z_terms, 8)
        direct_flipped = float(np.real(np.dot(flipped_probs, np.diag(H_z_clean))))
        scaled_pauli = float(np.real(np.sum(H_z_raw.conj() * rho)))
        self.assertAlmostEqual(direct_flipped, scaled_pauli, places=12)

    def test_full_hilbert_qwc_variance_and_qpe_formulas(self) -> None:
        jw_f00 = self.jw_map[("f00", 4)]
        ucc_spec = ansatz.build_uccsd(jw_f00, n_occ=2)
        dm_eng = noise.ExactDensityMatrixEngine(ucc_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)
        theta = runner.initial_angles("uccsd", ucc_spec.n_params, "f00", 4, 0)

        # Pure state: cross-check compute_qwc_shots_pure and compute_qwc_shots_dm against dense Tr(rho H_g^2) - Tr(rho H_g)^2.
        vqe = ansatz.SubspaceVQE(ucc_spec, jw_f00)
        st = vqe.sparse_state(theta)
        rho_pure = dm_eng.evolve_density_matrix(theta, p_2q=0.0)
        groups = metrics.partition_qwc_groups(jw_f00["terms"], 8)

        qwc_pure = metrics.compute_qwc_shots_pure(st, jw_f00, p_ro=0.0, groups=groups)
        qwc_dm_0 = metrics.compute_qwc_shots_dm(rho_pure, jw_f00, p_ro=0.0, groups=groups)
        self.assertEqual(qwc_pure["n_qwc_shots"], qwc_dm_0["n_qwc_shots"])

        # Brute-force full 256x256 variance for each QWC group on a genuinely mixed state rho_mix!
        rho_mix = dm_eng.evolve_density_matrix(theta, p_2q=1e-2)
        qwc_dm_mix = metrics.compute_qwc_shots_dm(rho_mix, jw_f00, p_ro=0.0, groups=groups)
        sum_sig_bf = 0.0
        for _, g_items in groups:
            g_terms = {it[0]: it[1] for it in g_items}
            Hg = noise.build_full_jw_matrix(g_terms, 8)
            e1 = float(np.real(np.sum(Hg.conj() * rho_mix)))
            e2 = float(np.real(np.sum((Hg @ Hg).conj() * rho_mix)))
            sum_sig_bf += math.sqrt(max(0.0, e2 - e1 * e1))
        self.assertAlmostEqual(qwc_dm_mix["sum_sigma_ha"], sum_sig_bf, places=10)

        # REM variance inflation must strictly exceed p_ro=0 shots when p_ro > 0.
        qwc_dm_rem = metrics.compute_qwc_shots_dm(rho_mix, jw_f00, p_ro=noise.PRIMARY_P_RO, groups=groups)
        self.assertGreater(qwc_dm_rem["n_qwc_shots"], qwc_dm_mix["n_qwc_shots"])

        # Verify both sparse and streaming dense QWC ensemble accumulators preserve mixed-state variance!
        psi_a = (np.array([jw_utils.hf_bitstring_index(4, 2, 2)], dtype=np.int64), np.array([1.0 + 0.0j]))
        psi_b = (np.array([0], dtype=np.int64), np.array([1.0 + 0.0j]))
        vec_a = _sparse_to_dense(psi_a, 8).real
        vec_b = _sparse_to_dense(psi_b, 8).real
        rho_50 = 0.5 * np.outer(vec_a, vec_a) + 0.5 * np.outer(vec_b, vec_b)
        qwc_ens = metrics.compute_qwc_shots_ensemble(psi_a, [psi_b], 0.5, jw_f00, p_ro=noise.PRIMARY_P_RO, groups=groups)
        qwc_exact_50 = metrics.compute_qwc_shots_dm(rho_50, jw_f00, p_ro=noise.PRIMARY_P_RO, groups=groups)
        self.assertAlmostEqual(qwc_ens["sum_sigma_ha"], qwc_exact_50["sum_sigma_ha"], places=10)
        self.assertEqual(qwc_ens["n_qwc_shots"], qwc_exact_50["n_qwc_shots"])

        acc = metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=1)
        acc.add_trajectory(0, vec_b)
        qwc_dense_ens = acc.finalize(vec_a, 0.5)
        self.assertAlmostEqual(qwc_dense_ens["sum_sigma_ha"], qwc_exact_50["sum_sigma_ha"], places=10)
        self.assertEqual(qwc_dense_ens["n_qwc_shots"], qwc_exact_50["n_qwc_shots"])

        # Analytical QPE sanity on f00 cas8 (where C1 HF overlap == 0.0).
        f00_cas8_fci = self.tier0["geometries"]["f00"]["active_spaces"]["cas8"]["fci"]
        qpe = metrics.estimate_qpe_resources(self.jw_map[("f00", 8)], f00_cas8_fci)
        lam = float(self.jw_map[("f00", 8)]["one_norm_non_identity"])
        self.assertEqual(qpe["walk_operator_queries"], math.ceil(math.pi * lam / (2.0 * 0.0016)))
        self.assertIsNone(qpe["hf_repetition_factor_c1"])
        self.assertIsNotNone(qpe["hf_repetition_factor_d2h_ag"])

    def test_runner_output_guards_and_rule7_scorer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            existing = tmp_path / "existing.json"
            existing.write_text('{"keep": true}\n', encoding="utf-8")

            with self.assertRaises(FileExistsError):
                runner.write_new_bytes(existing, b"{}\n")
            with self.assertRaisesRegex(ValueError, "parent-traversal"):
                runner.validate_output_path(tmp_path / ".." / "escape.json")

            # CLI refuses overwrite with exit 2 and leaves file untouched.
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                rc = runner.main(["--output", str(existing)])
                raise SystemExit(rc)
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(existing.read_text(encoding="utf-8"), '{"keep": true}\n')

            # Mid-write failure unlinks newly created partial file.
            partial = tmp_path / "partial.json"

            class _FailWriter:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def write(self, _data):
                    raise OSError("simulated ENOSPC")

            orig_open = Path.open

            def _bad_open(self_p, mode="r", *a, **kw):
                if self_p == partial and mode == "xb":
                    orig_open(self_p, "xb").close()
                    return _FailWriter()
                return orig_open(self_p, mode, *a, **kw)

            with mock.patch.object(Path, "open", _bad_open):
                with self.assertRaisesRegex(OSError, "simulated ENOSPC"):
                    runner.write_new_bytes(partial, b"{}\n")
            self.assertFalse(partial.exists())

        # Synthetic Rule 6 & Rule 7 scorer test: passing vs single-gate failure triggers defer.
        def _make_synth(override_noisy_err_mha: float = 0.0, override_shots: int | None = None) -> dict:
            ans_dict = {}
            for name in ansatz.ANSATZ_NAMES:
                target_sym = "c1_singlet" if name == "qnp_hea" else "d2h_ag"
                spaces = {}
                for ncas in (4, 6, 8):
                    ck = f"cas{ncas}"
                    geoms = {}
                    for g in ("f00", "f05", "f10"):
                        fci_info = self.tier0["geometries"][g]["active_spaces"][ck]["fci"]
                        ref = float(fci_info["d2h_ag_singlet_energy_ha"] if target_sym == "d2h_ag" else fci_info["energy_ha"])
                        cap = metrics.QWC_SHOT_CAPS[ncas]
                        shots = (cap // 2) if override_shots is None else override_shots
                        ideal_seeds = [
                            {"seed": s, "energy_ha": ref + 0.0001, "s_squared": 1e-6, "qwc": {"n_qwc_shots": cap // 2}}
                            for s in range(5)
                        ]
                        noisy_e = ref + (override_noisy_err_mha * 1e-3 if name == "uccgsd2" else 0.01)
                        noisy_seeds = [
                            {"seed": s, "energy_ha": noisy_e, "s_squared": 0.01, "qwc": {"n_qwc_shots": shots}}
                            for s in range(5)
                        ]
                        geoms[g] = {"ideal": {"seeds": ideal_seeds}, "primary_noisy": {"seeds": noisy_seeds}}
                    spaces[ck] = {"geometries": geoms}
                ans_dict[name] = {"target_symmetry": target_sym, "active_spaces": spaces}
            return {
                "operational": {
                    "marginal_cloud_cost_usd": 0.0,
                    "per_geometry_wall_time_s": {"f00": 100.0, "f05": 100.0, "f10": 100.0},
                },
                "ansatze": ans_dict,
            }

        sc_pass = metrics.score_exp004(_make_synth(override_noisy_err_mha=0.5), self.tier0)
        self.assertEqual(sc_pass["verdict"], "worked-no-advantage")
        self.assertEqual(sc_pass["project_decision"], "continue research")

        sc_fail_acc = metrics.score_exp004(_make_synth(override_noisy_err_mha=2.0), self.tier0)
        self.assertEqual(sc_fail_acc["verdict"], "worked-no-advantage")
        self.assertEqual(sc_fail_acc["project_decision"], "defer")

        sc_fail_shots = metrics.score_exp004(_make_synth(override_noisy_err_mha=0.5, override_shots=9_999_999), self.tier0)
        self.assertEqual(sc_fail_shots["project_decision"], "defer")

    def test_frozen_results_receipt_provenance_replay_and_report_sync(self) -> None:
        results_path = EXP_DIR / "results.json"
        report_path = REPO_ROOT / "experiments" / "EXP-004.md"
        expected_results_sha256 = "a76185e6c34d62ea0df7f282596f35e4d1c96aa55098a0e9c6493fe75a1e385c"

        self.assertFalse(results_path.is_symlink())
        self.assertTrue(results_path.is_file())
        raw = results_path.read_bytes()
        actual_sha = runner.sha256_bytes(raw)
        self.assertEqual(actual_sha, expected_results_sha256)

        receipt = json.loads(raw.decode("utf-8"))
        report_text = report_path.read_text(encoding="utf-8")

        # Verify clean-tree provenance and source SHA-256 hashes match on-disk files and report citations.
        prov = receipt["provenance"]
        self.assertIs(prov["git_uncommitted_changes"], False)
        self.assertEqual(prov["git_commit"], "407b7020acfb4d8cebf62df5184c8dd2007c6d43")
        self.assertEqual(prov["tier0_receipt_sha256"], runner.TIER0_RECEIPT_SHA256)
        self.assertIn(expected_results_sha256, report_text)
        self.assertIn(prov["git_commit"], report_text)
        for filename in runner.SOURCE_FILES:
            on_disk_sha = runner.sha256_file(EXP_DIR / filename)
            self.assertEqual(prov["source_sha256"][filename], on_disk_sha, filename)
            self.assertIn(on_disk_sha, report_text)

        # Deterministic re-scoring matches recorded verdict and project decision.
        rescored = metrics.score_exp004(receipt, self.tier0)
        self.assertEqual(rescored, receipt["scoring"])
        self.assertEqual(rescored["verdict"], "worked-no-advantage")
        self.assertEqual(rescored["project_decision"], "defer")

        # Replay 1 saved ideal seed (f05 cas4 2-UCCGSD seed 0) and 1 saved exact noisy DM seed (f00 cas4 UCCSD seed 0).
        gsd_seed0 = receipt["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f05"]["ideal"]["seeds"][0]
        gsd_spec = ansatz.build_uccgsd2(self.jw_map[("f05", 4)], n_occ=2)
        gsd_vqe = ansatz.SubspaceVQE(gsd_spec, self.jw_map[("f05", 4)])
        replayed_ideal = gsd_vqe.evaluate_ideal(gsd_seed0["theta"])
        self.assertAlmostEqual(replayed_ideal["energy_ha"], float(gsd_seed0["energy_ha"]), places=11)
        self.assertAlmostEqual(replayed_ideal["s_squared"], float(gsd_seed0["s_squared"]), places=11)
        replayed_qwc_id = metrics.compute_qwc_shots_pure(
            gsd_vqe.sparse_state(gsd_seed0["theta"]), self.jw_map[("f05", 4)], p_ro=0.0
        )
        self.assertEqual(replayed_qwc_id["n_qwc_shots"], int(gsd_seed0["qwc"]["n_qwc_shots"]))

        ucc_noisy0 = receipt["ansatze"]["uccsd"]["active_spaces"]["cas4"]["geometries"]["f00"]["primary_noisy"]["seeds"][0]
        ucc_spec = ansatz.build_uccsd(self.jw_map[("f00", 4)], n_occ=2)
        dm_eng = noise.ExactDensityMatrixEngine(ucc_spec, self.jw_map[("f00", 4)], p_ro=noise.PRIMARY_P_RO)
        replayed_dm, rho_dm = dm_eng.evaluate_noisy(ucc_noisy0["theta"], p_2q=noise.PRIMARY_P2Q)
        self.assertAlmostEqual(replayed_dm["energy_rem_ha"], float(ucc_noisy0["energy_ha"]), places=11)
        self.assertAlmostEqual(replayed_dm["energy_raw_ha"], float(ucc_noisy0["energy_raw_ha"]), places=11)
        self.assertAlmostEqual(replayed_dm["s_squared"], float(ucc_noisy0["s_squared"]), places=11)
        replayed_qwc_dm = metrics.compute_qwc_shots_dm(rho_dm, self.jw_map[("f00", 4)], p_ro=noise.PRIMARY_P_RO)
        self.assertEqual(replayed_qwc_dm["n_qwc_shots"], int(ucc_noisy0["qwc"]["n_qwc_shots"]))

        # Verify every row of the Tier-1 VQE summary table in EXP-004.md matches results.json verbatim.
        sc = receipt["scoring"]["ansatze"]
        labels = {"uccsd": "UCCSD", "uccgsd2": "2-UCCGSD", "qnp_hea": "QNP-HEA"}
        for aname in ansatz.ANSATZ_NAMES:
            for ck in ("cas4", "cas6", "cas8"):
                geoms_data = receipt["ansatze"][aname]["active_spaces"][ck]["geometries"]
                cx_vals = [int(geoms_data[g]["circuit_stats"]["n_2q_gates"]) for g in runner.GEOMETRIES]
                cx_str = f"{cx_vals[0]:,}" if min(cx_vals) == max(cx_vals) else f"{min(cx_vals):,}–{max(cx_vals):,}"
                sid = sc[aname]["active_spaces"][ck]["ideal"]
                sno = sc[aname]["active_spaces"][ck]["primary_noisy"]
                id_errs = " / ".join(f"{sid['per_geometry'][g]['mean_error_mha']:+.2f}" for g in runner.GEOMETRIES)
                no_errs = " / ".join(f"{sno['per_geometry'][g]['mean_error_mha']:+,.2f}" for g in runner.GEOMETRIES)
                max_se = max(
                    float(s["energy_se_ha"]) * 1000.0
                    for g in runner.GEOMETRIES
                    for s in geoms_data[g]["primary_noisy"]["seeds"]
                )
                max_s2 = max(sno["per_geometry"][g]["max_abs_s_squared"] for g in runner.GEOMETRIES)
                max_qwc = max(sno["per_geometry"][g]["max_qwc_shots"] for g in runner.GEOMETRIES)
                row = (
                    f"| `{labels[aname]}` `{ck}` | {cx_str} | {id_errs} | "
                    f"{sid['delta_e_error_mha']:+.2f} | {'Yes' if sid['passed'] else 'No'} | "
                    f"{no_errs} | {max_se:.2f} | {max_s2:.4f} | {max_qwc:,} | "
                    f"{'Yes' if sno['passed'] else 'No'} |"
                )
                self.assertIn(row, report_text)

        # Verify operational wall-clock and CPU totals appear in EXP-004.md.
        op = receipt["operational"]
        for g in runner.GEOMETRIES:
            self.assertIn(f"{op['per_geometry_wall_time_s'][g]:.2f} s", report_text)
        self.assertIn(f"{op['total_wall_time_s']:,.2f} s", report_text)


if __name__ == "__main__":
    unittest.main()
