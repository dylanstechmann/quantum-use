#!/usr/bin/env python3
"""Verification tests for EXP-004 Tier-1 VQE ansatze, noise engines, QWC/QPE metrics, and receipt."""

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

import concurrent.futures
import copy
import errno
import io
import json
import math
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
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
        signs = ansatz.pauli_z_signs(basis, zm, n_q)
        mat[basis ^ xm, basis] += coef * ((1j) ** (yc % 4)) * signs
    return mat


def _explicit_kraus_step(rho: np.ndarray, gate: ansatz.Gate, p_2q: float, n_q: int) -> np.ndarray:
    """Independent reference Kraus-sum (sum_k K_k rho K_k^dag) gate + depolarizing step for small n_q."""
    dim = 1 << n_q
    eye2 = np.eye(2, dtype=np.complex128)
    paulis_1q = (
        eye2,
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    )

    def _embed_1q(op2: np.ndarray, q: int) -> np.ndarray:
        mats = [op2 if idx == q else eye2 for idx in range(n_q - 1, -1, -1)]
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    if gate[0] == "cx":
        c, t = int(gate[1]), int(gate[2])
        U = np.zeros((dim, dim), dtype=np.complex128)
        for z in range(dim):
            z2 = z ^ (((z >> c) & 1) << t)
            U[z2, z] = 1.0
        rho_u = U @ rho @ U.conj().T
        if p_2q <= 0.0:
            return rho_u
        acc = (1.0 - p_2q) * rho_u
        for a in range(4):
            for b in range(4):
                if a == 0 and b == 0:
                    continue
                P = _embed_1q(paulis_1q[a], c) @ _embed_1q(paulis_1q[b], t)
                acc = acc + (p_2q / 15.0) * (P @ rho_u @ P.conj().T)
        return acc

    q = int(gate[1])
    if gate[0] == "x":
        op = paulis_1q[1]
    elif gate[0] == "h":
        op = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    elif gate[0] == "ry":
        half = 0.5 * float(gate[2])
        op = np.array([[math.cos(half), -math.sin(half)], [math.sin(half), math.cos(half)]], dtype=np.complex128)
    else:
        raise ValueError(f"Unsupported gate: {gate!r}")
    U = _embed_1q(op, q)
    rho_u = U @ rho @ U.conj().T
    p_1q = p_2q * noise.ONE_QUBIT_ERROR_RATIO
    if p_1q <= 0.0:
        return rho_u
    acc = (1.0 - p_1q) * rho_u
    for a in (1, 2, 3):
        P = _embed_1q(paulis_1q[a], q)
        acc = acc + (p_1q / 3.0) * (P @ rho_u @ P.conj().T)
    return acc


def _spin_flip_perm(n_orb: int) -> np.ndarray:
    """Return permutation indices implementing alpha <-> beta spin-flip F on 2^(2*n_orb) basis."""
    dim = 1 << (2 * n_orb)
    basis = np.arange(dim, dtype=np.int64)
    mask = (1 << n_orb) - 1
    alpha = basis & mask
    beta = (basis >> n_orb) & mask
    return (beta | (alpha << n_orb)).astype(np.int64)


class Exp004Tier1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tier0, cls.jw_map = runner.load_verified_tier0()

    def test_exact_excitation_gate_and_shortcut_identities(self) -> None:
        # Verify production dense kernels (apply_circuit_dense, apply_primitive_dense) directly vs expm.
        theta = 0.43
        n_q = 4
        dim4 = 1 << n_q
        for src, dst in (((0,), (1,)), ((0,), (3,)), ((3,), (0,)), ((2,), (1,))):
            prim = ansatz.ExcitationPrimitive.make(src, dst, scale=0.75, n_qubits=n_q)
            G = _dense_fermionic_generator(n_q, src, dst)
            U_exact = expm(0.75 * theta * G).real
            gates = prim.compile_gates(theta)
            ia, ib, sgn = noise.primitive_dense_table(prim)
            U_circ = np.empty((dim4, dim4), dtype=np.float64)
            U_short = np.empty((dim4, dim4), dtype=np.float64)
            for k in range(dim4):
                e_k = np.zeros(dim4, dtype=np.float64)
                e_k[k] = 1.0
                U_circ[:, k] = noise.apply_circuit_dense(e_k, gates, n_q)
                v_short = e_k.copy()
                noise.apply_primitive_dense(v_short, ia, ib, sgn, prim.scale * theta)
                U_short[:, k] = v_short
            self.assertLess(float(np.max(np.abs(U_circ - U_exact))), 1e-13, msg=f"single {src}->{dst}")
            self.assertLess(float(np.max(np.abs(U_short - U_exact))), 1e-13, msg=f"shortcut {src}->{dst}")

        # Verify Yordanov double excitations across all key relative orderings via production dense kernels.
        n_q6 = 6
        dim6 = 1 << n_q6
        for src, dst in (
            ((0, 3), (1, 4)),  # adjacent paired double in blocked ordering (|S| = 0, 14 CX)
            ((0, 2), (3, 5)),  # same-spin non-adjacent (|S| = 2, 18 CX)
            ((0, 4), (2, 5)),  # interleaved opposite-spin (|S| = 1, 16 CX)
            ((2, 5), (0, 3)),  # reversed interleaved opposite-spin
            ((1, 4), (0, 5)),  # mixed crossings
        ):
            prim = ansatz.ExcitationPrimitive.make(src, dst, scale=0.5, n_qubits=n_q6)
            G = _dense_fermionic_generator(n_q6, src, dst)
            U_exact = expm(0.5 * theta * G).real
            gates = prim.compile_gates(theta)
            ia, ib, sgn = noise.primitive_dense_table(prim)
            U_circ = np.empty((dim6, dim6), dtype=np.float64)
            U_short = np.empty((dim6, dim6), dtype=np.float64)
            for k in range(dim6):
                e_k = np.zeros(dim6, dtype=np.float64)
                e_k[k] = 1.0
                U_circ[:, k] = noise.apply_circuit_dense(e_k, gates, n_q6)
                v_short = e_k.copy()
                noise.apply_primitive_dense(v_short, ia, ib, sgn, prim.scale * theta)
                U_short[:, k] = v_short
            self.assertLess(float(np.max(np.abs(U_circ - U_exact))), 1e-13, msg=f"double {src}->{dst}")
            self.assertLess(float(np.max(np.abs(U_short - U_exact))), 1e-13, msg=f"shortcut {src}->{dst}")

        # Verify |S| = 0 (14 CX) on adjacent paired double and exact 2-primitive commuting disjoint doubles.
        paired = ansatz.ExcitationPrimitive.make((0, 3), (1, 4), scale=1.0, n_qubits=6)
        self.assertEqual(paired.parity_mask, 0)
        self.assertEqual(paired.n_2q, 14)

        # Verify hf_bitstring_index rejects booleans and out-of-range orbital/occupation counts.
        with self.assertRaises(TypeError):
            ansatz.hf_bitstring_index(True, 1, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ansatz.hf_bitstring_index(4, False, 2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ansatz.hf_bitstring_index(0, 0, 0)
        with self.assertRaises(ValueError):
            ansatz.hf_bitstring_index(32, 1, 1)
        with self.assertRaises(ValueError):
            ansatz.hf_bitstring_index(4, 5, 2)

        # Verify NO ParamGroup in build_uccsd or build_uccgsd2 evaluates to identity (regression for p==s, q==r).
        for geom in runner.GEOMETRIES:
            for ncas in runner.ACTIVE_SPACES:
                jw = self.jw_map[(geom, ncas)]
                for aname in ("uccsd", "uccgsd2"):
                    sp = ansatz.build_ansatz(aname, jw, n_occ=ncas // 2)
                    for grp in sp.param_groups:
                        self.assertGreater(len(grp.primitives), 0)
                        if grp.label.startswith(("Dab", "L0_GDab_", "L1_GDab_")):
                            parts = [int(tok) for tok in grp.label.split("_")[-4:]]
                            p0, q0, r0, s0 = parts
                            self.assertFalse(p0 == s0 and q0 == r0, f"Identity spin-exchange group {grp.label}")
                            expected_prims = 2 if len({p0, q0, r0, s0}) == 4 else 3
                            self.assertEqual(len(grp.primitives), expected_prims, grp.label)
                # Explicit non-identity check on cas4 across all 256 basis states.
                if ncas == 4:
                    rng_v = np.random.default_rng(17).normal(size=256)
                    rng_v /= np.linalg.norm(rng_v)
                    for aname in ("uccsd", "uccgsd2"):
                        sp = ansatz.build_ansatz(aname, jw, n_occ=2)
                        for grp in sp.param_groups:
                            v = rng_v.copy()
                            for prim in grp.primitives:
                                ia, ib, sgn = noise.primitive_dense_table(prim)
                                noise.apply_primitive_dense(v, ia, ib, sgn, prim.scale * 0.37)
                            self.assertGreater(
                                float(np.linalg.norm(v - rng_v)), 1e-3, f"No-op ParamGroup {grp.label}"
                            )

    def test_ansatz_symmetries_adjoint_gradients_and_f05_cas4_replay(self) -> None:
        jw_f05 = self.jw_map[("f05", 4)]
        e_fci_f05 = float(self.tier0["geometries"]["f05"]["active_spaces"]["cas4"]["fci"]["d2h_ag_singlet_energy_ha"])
        rng = np.random.default_rng(12345)
        eps = 1e-5
        flip4 = _spin_flip_perm(4)

        for name in ansatz.ANSATZ_NAMES:
            spec = ansatz.build_ansatz(name, jw_f05, n_occ=2)
            vqe = ansatz.SubspaceVQE(spec, jw_f05)
            theta = rng.normal(0.0, 0.2, size=spec.n_params)
            val, grad = vqe.energy_and_grad(theta)
            val_sh, grad_sh = vqe.shifted_energy_and_grad(theta)
            ev = vqe.evaluate_ideal(theta)
            self.assertAlmostEqual(val, ev["objective_ha"], places=12)
            self.assertAlmostEqual(val_sh + vqe.identity_coeff, val, places=12)
            self.assertLess(float(np.max(np.abs(grad - grad_sh))), 1e-14)

            # Check shifted finite-difference gradients across Layer 0, GDaa, and Layer 1 without -538 Ha cancellation.
            check_idx = sorted(set(list(range(min(spec.n_params, 6))) + list(range(spec.n_params - min(spec.n_params, 6), spec.n_params))))
            for idx in check_idx:
                tp = theta.copy()
                tm = theta.copy()
                tp[idx] += eps
                tm[idx] -= eps
                fd = (vqe.shifted_energy_and_grad(tp)[0] - vqe.shifted_energy_and_grad(tm)[0]) / (2.0 * eps)
                self.assertAlmostEqual(float(grad[idx]), fd, places=7, msg=f"{name} param {idx}")

            # Verify production dense full-circuit execution matches SubspaceVQE to 1e-10.
            zero = np.zeros(1 << spec.n_qubits, dtype=np.float64)
            zero[0] = 1.0
            psi_circ = noise.apply_circuit_dense(zero, spec.build_circuit_gates(theta), spec.n_qubits)
            H_csr = noise.build_full_jw_csr(jw_f05["terms"], spec.n_qubits)
            self.assertAlmostEqual(float(np.dot(psi_circ, H_csr @ psi_circ)), ev["energy_ha"], places=10)
            self.assertLess(float(np.max(np.abs(psi_circ - vqe.full_statevector(theta)))), 1e-12)
            # On cas4 (4 distinct irreps), all opposite-spin doubles are disjoint so spin-flip symmetry is exact.
            if name in ("uccsd", "uccgsd2"):
                self.assertLess(float(np.linalg.norm(psi_circ - psi_circ[flip4])), 1e-12)

        # Verify S singles, GS generalized singles, GDaa, and Layer 1 on f10 cas6 (has repeated irreps).
        jw_f10_c6 = self.jw_map[("f10", 6)]
        H_c6_csr = noise.build_full_jw_csr(jw_f10_c6["terms"], 12)
        for aname in ("uccsd", "uccgsd2"):
            sp6 = ansatz.build_ansatz(aname, jw_f10_c6, n_occ=3)
            vqe6 = ansatz.SubspaceVQE(sp6, jw_f10_c6)
            prefixes = {grp.label.split("_")[0] for grp in sp6.param_groups}
            if aname == "uccsd":
                self.assertIn("S", prefixes)
            else:
                self.assertTrue(any(grp.label.startswith("L0_GS_") for grp in sp6.param_groups))
                self.assertTrue(any(grp.label.startswith("L1_GDaa_") for grp in sp6.param_groups))
            th6 = rng.normal(0.0, 0.12, size=sp6.n_params)
            val6, grad6 = vqe6.energy_and_grad(th6)
            self.assertAlmostEqual(val6, vqe6.evaluate_ideal(th6)["objective_ha"], places=12)
            # Sample one index from each distinct prefix group (including S, GS, GDaa, Layer 1).
            by_prefix: dict[str, int] = {}
            for idx, grp in enumerate(sp6.param_groups):
                key = "_".join(grp.label.split("_")[:2]) if grp.label.startswith("L") else grp.label.split("_")[0]
                by_prefix.setdefault(key, idx)
            for idx in by_prefix.values():
                tp = th6.copy()
                tm = th6.copy()
                tp[idx] += eps
                tm[idx] -= eps
                fd = (vqe6.shifted_energy_and_grad(tp)[0] - vqe6.shifted_energy_and_grad(tm)[0]) / (2.0 * eps)
                self.assertAlmostEqual(float(grad6[idx]), fd, places=7, msg=f"f10 cas6 {aname} idx={idx}")
            # Full-space circuit matches SubspaceVQE (proving D2h invariance on S/GS/GDab/GDaa).
            z12 = np.zeros(1 << 12, dtype=np.float64)
            z12[0] = 1.0
            psi12 = noise.apply_circuit_dense(z12, sp6.build_circuit_gates(th6), 12)
            self.assertAlmostEqual(float(np.dot(psi12, H_c6_csr @ psi12)), vqe6.evaluate_ideal(th6)["energy_ha"], places=10)

        # Synthetic all-Ag 4-orbital check exercising UCCSD S singles and both Ds semi-diagonal double shapes.
        jw_all_ag = dict(jw_f05)
        jw_all_ag["active_orbsym_pyscf"] = [0, 0, 0, 0]
        sp_ag = ansatz.build_uccsd(jw_all_ag, n_occ=2)
        ag_labels = {g.label for g in sp_ag.param_groups}
        self.assertIn("S_0_2", ag_labels)
        self.assertIn("Ds_0_2_3", ag_labels)  # i == j, va < vb
        self.assertIn("Ds_0_1_2", ag_labels)  # i < j, va == vb
        vqe_ag = ansatz.SubspaceVQE(sp_ag, jw_all_ag)
        th_ag = rng.normal(0.0, 0.15, size=sp_ag.n_params)
        _, g_ag = vqe_ag.energy_and_grad(th_ag)
        for idx, grp in enumerate(sp_ag.param_groups):
            if grp.label.startswith(("S_", "Ds_")):
                tp = th_ag.copy()
                tm = th_ag.copy()
                tp[idx] += eps
                tm[idx] -= eps
                fd = (vqe_ag.shifted_energy_and_grad(tp)[0] - vqe_ag.shifted_energy_and_grad(tm)[0]) / (2.0 * eps)
                self.assertAlmostEqual(float(g_ag[idx]), fd, places=7, msg=f"all-Ag {grp.label}")
        z8 = np.zeros(1 << 8, dtype=np.float64)
        z8[0] = 1.0
        psi_ag_circ = noise.apply_circuit_dense(z8, sp_ag.build_circuit_gates(th_ag), 8)
        self.assertLess(float(np.max(np.abs(psi_ag_circ - vqe_ag.full_statevector(th_ag)))), 1e-12)

        # Verify 2nd-order Strang splitting O(theta^3) (~8x shrinkage on theta -> theta/2) spin-flip symmetry
        # on a 3-primitive non-disjoint opposite-spin double group (Ds_0_2_3).
        ds_grp = next(g for g in sp_ag.param_groups if g.label == "Ds_0_2_3")
        self.assertEqual(len(ds_grp.primitives), 3)
        sym_v = rng.normal(size=256)
        sym_v = 0.5 * (sym_v + sym_v[flip4])
        sym_v /= np.linalg.norm(sym_v)

        def _strang_asym(th_val: float) -> float:
            v_cur = sym_v.copy()
            for prim in ds_grp.primitives:
                ia_p, ib_p, sgn_p = noise.primitive_dense_table(prim)
                noise.apply_primitive_dense(v_cur, ia_p, ib_p, sgn_p, prim.scale * th_val)
            return float(np.linalg.norm(v_cur - v_cur[flip4]))

        asym_hi = _strang_asym(0.20)
        asym_lo = _strang_asym(0.10)
        self.assertGreater(asym_hi, 1e-5)
        self.assertAlmostEqual(asym_hi / asym_lo, 8.0, delta=0.5)

        # Verify f05 cas4 UCCSD floor (~+1.750 mHa, bounded above and below), 2-UCCGSD (< 0.05 mHa), and QNP-HEA (< 1.6 mHa).
        ucc_spec = ansatz.build_uccsd(jw_f05, n_occ=2)
        ucc_opt = ansatz.SubspaceVQE(ucc_spec, jw_f05).optimize_ideal(np.zeros(ucc_spec.n_params))
        ucc_err = (ucc_opt["energy_ha"] - e_fci_f05) * 1000.0
        self.assertGreater(ucc_err, 1.70)
        self.assertLess(ucc_err, 1.80)
        self.assertLess(abs(ucc_opt["s_squared"]), 1e-10)

        gsd_spec = ansatz.build_uccgsd2(jw_f05, n_occ=2)
        gsd_opt = ansatz.SubspaceVQE(gsd_spec, jw_f05).optimize_ideal(
            runner.initial_angles("uccgsd2", gsd_spec.n_params, "f05", 4, 0)
        )
        self.assertLess(abs(gsd_opt["energy_ha"] - e_fci_f05) * 1000.0, 0.05)
        self.assertLess(abs(gsd_opt["s_squared"]), 1e-7)

        hea_spec = ansatz.build_qnp_hea(jw_f05, n_occ=2)
        hea_opt = ansatz.SubspaceVQE(hea_spec, jw_f05).optimize_ideal(
            runner.initial_angles("qnp_hea", hea_spec.n_params, "f05", 4, 0)
        )
        self.assertLess(abs(hea_opt["energy_ha"] - e_fci_f05) * 1000.0, 1.6)
        self.assertLess(abs(hea_opt["s_squared"]), 1e-3)

    def test_exact_dm_adjoint_readout_and_trajectory_parity(self) -> None:
        # 1. Independent 3-qubit explicit Kraus-sum (P rho P) verification of 1Q and 2Q depolarizing channels.
        n_q3 = 3
        p_2q_k = 0.15  # p_1q = 0.015 (large enough that any 1Q/2Q channel bug fails by > 1e-3)
        test_gates: tuple[ansatz.Gate, ...] = (
            ("x", 0),
            ("h", 1),
            ("ry", 2, 0.63),
            ("cx", 0, 2),  # c < t
            ("ry", 1, -0.41),
            ("cx", 2, 1),  # c > t
            ("h", 0),
        )
        rho_fast = np.zeros((1 << n_q3, 1 << n_q3), dtype=np.float64)
        rho_fast[0, 0] = 1.0
        rho_ref = np.zeros((1 << n_q3, 1 << n_q3), dtype=np.complex128)
        rho_ref[0, 0] = 1.0
        for gate in test_gates:
            noise._apply_noisy_gate_dm(rho_fast, gate, p_2q_k, n_q3)
            rho_ref = _explicit_kraus_step(rho_ref, gate, p_2q_k, n_q3)
        self.assertLess(float(np.max(np.abs(rho_ref.imag))), 1e-13)
        self.assertLess(float(np.max(np.abs(rho_fast - rho_ref.real))), 1e-12)

        # 2. Exact DM CPTP invariants, finite-difference gradients (UCCSD + spin-penalized QNP-HEA + segment ckpt).
        jw_f00 = self.jw_map[("f00", 4)]
        ucc_spec = ansatz.build_uccsd(jw_f00, n_occ=2)
        dm_eng = noise.ExactDensityMatrixEngine(ucc_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)
        traj_eng = noise.BlockShortcutTrajectoryEngine(ucc_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)

        rng = np.random.default_rng(77)
        theta = rng.normal(0.0, 0.25, size=ucc_spec.n_params)
        p_2q = 1e-3
        eps = 1e-5

        dm_metrics, rho = dm_eng.evaluate_noisy(theta, p_2q)
        self.assertAlmostEqual(dm_metrics["trace"], 1.0, places=12)
        evals = np.linalg.eigvalsh(0.5 * (rho + rho.T))
        self.assertGreater(float(np.min(evals)), -1e-11)

        c_i = float(jw_f00["identity_coeff"])
        H_shifted = dm_eng.H_obj_full - c_i * np.eye(dm_eng.dim, dtype=np.float64)
        val_dm, grad_dm = dm_eng.energy_and_grad(theta, p_2q)
        val_dm_sh, grad_dm_sh = dm_eng.shifted_energy_and_grad(theta, p_2q)
        self.assertAlmostEqual(val_dm, dm_metrics["objective_ha"], places=12)
        self.assertAlmostEqual(val_dm_sh + dm_eng.identity_coeff, val_dm, places=12)
        self.assertLess(float(np.max(np.abs(grad_dm - grad_dm_sh))), 1e-14)
        # Verify deterministic CSR operator parity vs ExactDensityMatrixEngine dense matrices + validation guards.
        ops_c4 = noise.build_trajectory_operators(jw_f00, 4, p_ro=noise.PRIMARY_P_RO)
        eye8 = np.eye(dm_eng.dim, dtype=np.float64)
        self.assertLess(float(np.max(np.abs(ops_c4.h_shifted_csr.toarray() + ops_c4.h_const * eye8 - dm_eng.H_full))), 1e-12)
        self.assertLess(
            float(np.max(np.abs(ops_c4.h_raw_shifted_csr.toarray() + ops_c4.h_raw_const * eye8 - dm_eng.H_raw_full))),
            1e-12,
        )
        self.assertLess(
            float(np.max(np.abs(ops_c4.s2_shifted_csr.toarray() + ops_c4.s2_const * eye8 - dm_eng.S2_full))), 1e-12
        )
        with self.assertRaisesRegex(ValueError, "p_ro mismatch"):
            noise.BlockShortcutTrajectoryEngine(ucc_spec, jw_f00, p_ro=0.05, operators=ops_c4)
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            noise.BlockShortcutTrajectoryEngine(
                ansatz.build_uccsd(self.jw_map[("f00", 6)], 3),
                self.jw_map[("f00", 6)],
                p_ro=noise.PRIMARY_P_RO,
                operators=ops_c4,
            )

        # Also verify O(sqrt(n_params)) segment-checkpointing branch produces identical gradient.
        with mock.patch.object(noise, "_DM_CKPT_BUDGET_BYTES", 1):
            val_seg, grad_seg = dm_eng.energy_and_grad(theta, p_2q)
        self.assertAlmostEqual(val_seg, val_dm, places=13)
        self.assertLess(float(np.max(np.abs(grad_seg - grad_dm))), 1e-13)

        for idx in range(ucc_spec.n_params):
            tp = theta.copy()
            tm = theta.copy()
            tp[idx] += eps
            tm[idx] -= eps
            rp = dm_eng.evolve_density_matrix(tp, p_2q)
            rm = dm_eng.evolve_density_matrix(tm, p_2q)
            fd = (float(np.sum(H_shifted * rp)) - float(np.sum(H_shifted * rm))) / (2.0 * eps)
            self.assertAlmostEqual(float(grad_dm[idx]), fd, places=8, msg=f"DM grad idx={idx}")

        # 3. Shallow spin-penalized QNP-HEA (use_spin_penalty=True): verify DM grad, CRN grad on explicit
        # first_block==0, 1Q Y-fault directly on RY, and multi-fault same-block/cross-block patterns, plus p_2q=0.
        hea1_spec = ansatz.build_qnp_hea(jw_f00, n_occ=2, n_layers=1)
        dm_hea = noise.ExactDensityMatrixEngine(hea1_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)
        traj_hea = noise.BlockShortcutTrajectoryEngine(hea1_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)
        th_hea = rng.normal(0.0, 0.2, size=hea1_spec.n_params)

        # Verify evaluate_noisy at p_2q=0.0 matches exact DM at p_2q=0.0 (to ~1e-11 Ha on -538 Ha).
        m_dm0, _ = dm_hea.evaluate_noisy(th_hea, 0.0)
        m_tr0, _ = traj_hea.evaluate_noisy(th_hea, 0.0, seed=1, n_traj=10)
        self.assertAlmostEqual(m_tr0["energy_rem_ha"], m_dm0["energy_rem_ha"], places=11)
        self.assertAlmostEqual(m_tr0["s_squared"], m_dm0["s_squared"], places=11)
        self.assertAlmostEqual(m_tr0["objective_ha"], m_dm0["objective_ha"], places=11)
        self.assertEqual(m_tr0["energy_rem_se_ha"], 0.0)

        # Verify DM gradient with spin penalty (H + 2 S^2) on QNP-HEA.
        dm_hea_metrics, _ = dm_hea.evaluate_noisy(th_hea, p_2q)
        val_dm_h, grad_dm_h = dm_hea.energy_and_grad(th_hea, p_2q)
        self.assertAlmostEqual(val_dm_h, dm_hea_metrics["objective_ha"], places=12)
        H_hea_shifted = dm_hea.H_obj_full - c_i * np.eye(dm_hea.dim, dtype=np.float64)
        for idx in (0, 1, 2, hea1_spec.n_params - 1):
            tp = th_hea.copy()
            tm = th_hea.copy()
            tp[idx] += eps
            tm[idx] -= eps
            rp = dm_hea.evolve_density_matrix(tp, p_2q)
            rm = dm_hea.evolve_density_matrix(tm, p_2q)
            fd = (float(np.sum(H_hea_shifted * rp)) - float(np.sum(H_hea_shifted * rm))) / (2.0 * eps)
            self.assertAlmostEqual(float(grad_dm_h[idx]), fd, places=8, msg=f"QNP-HEA DM grad idx={idx}")

        # Construct explicit FaultPatterns exercising first_block==0, 1Q Y-fault directly on RY,
        # two patterns sharing a later first_block >= 2, same-block multi-fault with code=10 (YY, y_count=2),
        # and cross-block multi-faults.
        ry_gate_global = None
        for blk in traj_hea.blocks[1:]:
            for off, gspec in enumerate(blk.gate_specs):
                if gspec[0] == "ry":
                    ry_gate_global = blk.begin_gate + off
                    break
            if ry_gate_global is not None:
                break
        self.assertIsNotNone(ry_gate_global)
        assert ry_gate_global is not None
        late_cx = traj_hea.two_gate_ids[-1]
        mid_cx = traj_hea.two_gate_ids[len(traj_hea.two_gate_ids) // 2]
        late_blk_idx = None
        late_blk_ry = None
        late_blk_cx = None
        for b_idx, blk in enumerate(traj_hea.blocks):
            if b_idx < 2 or blk.end_gate > late_cx:
                continue
            rys = [blk.begin_gate + off for off, gs in enumerate(blk.gate_specs) if gs[0] == "ry"]
            cxs = [blk.begin_gate + off for off, gs in enumerate(blk.gate_specs) if gs[0] == "cx"]
            if rys and cxs:
                late_blk_idx = b_idx
                late_blk_ry = rys[0]
                late_blk_cx = cxs[0]
                break
        self.assertIsNotNone(late_blk_idx)
        assert late_blk_idx is not None and late_blk_ry is not None and late_blk_cx is not None

        crafted_patterns = [
            noise.FaultPattern(errors={0: 2}, first_block=0),  # 1Q Y on hf_prep_gates (first_block == 0)
            noise.FaultPattern(errors={ry_gate_global: 2}, first_block=1),  # 1Q Y directly on RY gate
            noise.FaultPattern(errors={ry_gate_global: 3, mid_cx: 6, late_cx: 11}, first_block=1),  # cross-block
            noise.FaultPattern(errors={late_blk_ry: 2, late_blk_cx: 10}, first_block=late_blk_idx),  # same-block + YY
            noise.FaultPattern(errors={late_blk_cx: 10, late_cx: 6}, first_block=late_blk_idx),  # shared first_block>=2
        ]
        # Verify _evolve_fault_trajectory matches explicit gate-by-gate full circuit evolution on all 5 patterns.
        saved_id, _ = traj_hea._forward_ideal_checkpoints(th_hea, {p.first_block for p in crafted_patterns})
        full_gates = hea1_spec.build_circuit_gates(th_hea)
        for pat in crafted_patterns:
            fast_vec = traj_hea._evolve_fault_trajectory(th_hea, saved_id, pat)
            ref_vec = np.zeros(1 << hea1_spec.n_qubits, dtype=np.float64)
            ref_vec[0] = 1.0
            for g_num, gate in enumerate(full_gates):
                noise.apply_gate_dense(ref_vec, gate, hea1_spec.n_qubits, adjoint=False)
                if g_num in pat.errors:
                    qbs = (int(gate[1]), int(gate[2])) if gate[0] == "cx" else (int(gate[1]),)
                    noise.apply_real_pauli_dense(ref_vec, qbs, pat.errors[g_num], hea1_spec.n_qubits, adjoint=False)
            self.assertLess(float(np.max(np.abs(fast_vec - ref_vec))), 1e-13)

        # Verify CRN value and shifted adjoint gradient on all 5 crafted patterns.
        val_crn, grad_crn = traj_hea.crn_energy_and_grad(th_hea, 0.7, crafted_patterns)
        val_crn_sh, grad_crn_sh = traj_hea.crn_shifted_energy_and_grad(th_hea, 0.7, crafted_patterns)
        self.assertAlmostEqual(val_crn_sh + traj_hea._obj_const, val_crn, places=12)
        self.assertLess(float(np.max(np.abs(grad_crn - grad_crn_sh))), 1e-14)
        _, ideal_v = traj_hea._forward_ideal_checkpoints(th_hea, set())
        e_id, _, s2_id = traj_hea._expect_all(ideal_v)
        direct_crn = 0.7 * (e_id + 2.0 * s2_id)
        for pat in crafted_patterns:
            v_p = traj_hea._evolve_fault_trajectory(th_hea, saved_id, pat)
            e_p, _, s2_p = traj_hea._expect_all(v_p)
            direct_crn += (0.3 / len(crafted_patterns)) * (e_p + 2.0 * s2_p)
        self.assertAlmostEqual(val_crn, direct_crn, places=12)
        for idx in range(hea1_spec.n_params):
            tp = th_hea.copy()
            tm = th_hea.copy()
            tp[idx] += eps
            tm[idx] -= eps
            vp, _ = traj_hea.crn_shifted_energy_and_grad(tp, 0.7, crafted_patterns)
            vm, _ = traj_hea.crn_shifted_energy_and_grad(tm, 0.7, crafted_patterns)
            fd = (vp - vm) / (2.0 * eps)
            self.assertAlmostEqual(float(grad_crn[idx]), fd, places=7, msg=f"QNP-HEA crafted CRN grad idx={idx}")

        # End-to-end optimizer checks verifying descent steps and qwc_callback eval-only firing.
        opt_dm = dm_hea.optimize_noisy(th_hea, p_2q=1e-3, maxiter=2)
        self.assertIsInstance(opt_dm["converged"], bool)
        self.assertGreaterEqual(int(opt_dm["nit"]), 1)
        self.assertLess(opt_dm["metrics"]["objective_ha"], dm_hea_metrics["objective_ha"])
        self.assertAlmostEqual(opt_dm["metrics"]["trace"], 1.0, places=11)
        self.assertTrue(math.isfinite(opt_dm["metrics"]["objective_ha"]))

        # Verify CRN shifted FD gradient across ALL 7 UCCSD parameters (exercising parity_mask != 0
        # array-sgn blocks and multi-primitive ParamGroups in _primitive_deriv_and_reverse_dense),
        # then verify CRN optimizer descends and fires qwc_callback ONLY during eval (8 times).
        rng_crn_check = np.random.default_rng(11)
        p0_chk, pats_chk = noise.sample_fault_table(
            traj_eng.two_gate_ids, traj_eng.one_gate_ids, traj_eng.block_begins, 1e-3, 4, rng_crn_check
        )
        init_crn_obj, init_crn_grad = traj_eng.crn_energy_and_grad(theta, p0_chk, pats_chk)
        for idx in range(ucc_spec.n_params):
            tp = theta.copy()
            tm = theta.copy()
            tp[idx] += eps
            tm[idx] -= eps
            vp, _ = traj_eng.crn_shifted_energy_and_grad(tp, p0_chk, pats_chk)
            vm, _ = traj_eng.crn_shifted_energy_and_grad(tm, p0_chk, pats_chk)
            fd = (vp - vm) / (2.0 * eps)
            self.assertAlmostEqual(float(init_crn_grad[idx]), fd, places=7, msg=f"UCCSD array-sgn CRN grad idx={idx}")
        qwc_crn_acc = metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=8)
        opt_crn = traj_eng.optimize_noisy_crn(
            theta,
            p_2q=1e-3,
            crn_seed=11,
            eval_seed=22,
            n_opt_traj=4,
            n_eval_traj=8,
            maxiter=5,
            qwc_callback=qwc_crn_acc.add_trajectory,
        )
        self.assertIsInstance(opt_crn["converged"], bool)
        self.assertGreaterEqual(int(opt_crn["nit"]), 1)
        self.assertLess(opt_crn["crn_objective_ha"], init_crn_obj)
        self.assertTrue(math.isfinite(opt_crn["metrics"]["objective_ha"]))
        self.assertGreater(opt_crn["metrics"]["energy_rem_se_ha"], 0.0)
        self.assertEqual(qwc_crn_acc.total_count, 8)
        qwc_crn_res = qwc_crn_acc.finalize(opt_crn["ideal_vec"], opt_crn["metrics"]["p_zero_error"])
        self.assertGreater(qwc_crn_res["n_qwc_shots"], 0)

        # Defensive validation guards on build_trajectory_operators, sample_fault_table, evaluate_noisy, CRN.
        with self.assertRaisesRegex(ValueError, "does not match 2 \\* n_orb"):
            noise.build_trajectory_operators(jw_f00, n_orb=3)
        with self.assertRaisesRegex(ValueError, "positive int"):
            noise.build_trajectory_operators(jw_f00, n_orb=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "patterns must be non-empty"):
            traj_hea.crn_shifted_energy_and_grad(th_hea, 0.5, [])
        with self.assertRaisesRegex(ValueError, "positive int"):
            noise.sample_fault_table(
                traj_eng.two_gate_ids, traj_eng.one_gate_ids, traj_eng.block_begins, 1e-3, 0, np.random.default_rng(1)
            )
        with self.assertRaisesRegex(ValueError, "positive int"):
            traj_eng.evaluate_noisy(theta, p_2q=1e-3, seed=1, n_traj=0)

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
        diag_probs = np.diag(rho).copy()
        flipped = diag_probs.reshape((2,) * 8)
        for axis in range(8):
            flipped = (1.0 - p_ro) * flipped + p_ro * np.flip(flipped, axis)
        flipped_probs = flipped.reshape(-1)
        z_terms = {k: v for k, v in jw_f00["terms"].items() if k == "I" or all(tok[0] == "Z" for tok in k.split())}
        H_z_raw = noise.build_full_jw_matrix(noise.raw_readout_jw_terms(z_terms, p_ro), 8)
        H_z_clean = noise.build_full_jw_matrix(z_terms, 8)
        self.assertAlmostEqual(
            float(np.dot(flipped_probs, np.diag(H_z_clean))),
            float(np.sum(H_z_raw * rho)),
            places=12,
        )

    def test_full_hilbert_qwc_variance_and_qpe_formulas(self) -> None:
        jw_f00 = self.jw_map[("f00", 4)]
        ucc_spec = ansatz.build_uccsd(jw_f00, n_occ=2)
        dm_eng = noise.ExactDensityMatrixEngine(ucc_spec, jw_f00, p_ro=noise.PRIMARY_P_RO)
        theta = runner.initial_angles("uccsd", ucc_spec.n_params, "f00", 4, 0)

        # 1. Verify partition_qwc_groups invariants (exact partition of non-identity terms + pairwise QWC).
        groups = metrics.partition_qwc_groups(jw_f00["terms"], 8)
        expected_non_id = {k for k, v in jw_f00["terms"].items() if k != "I" and abs(float(v)) > 0.0}
        seen_terms: list[str] = []
        for g_ops, g_items in groups:
            for pstr, _, ops, _, _, _ in g_items:
                seen_terms.append(pstr)
                for q, op in ops.items():
                    self.assertEqual(g_ops[q], op)
        self.assertEqual(len(seen_terms), len(expected_non_id))
        self.assertEqual(set(seen_terms), expected_non_id)

        # 2. Pure dense statevector vs exact DM (p_2q = 0).
        vqe = ansatz.SubspaceVQE(ucc_spec, jw_f00)
        full_vec = vqe.full_statevector(theta)
        rho_pure = dm_eng.evolve_density_matrix(theta, p_2q=0.0)
        qwc_pure = metrics.compute_qwc_shots_pure(full_vec, jw_f00, p_ro=0.0, groups=groups)
        qwc_dm_0 = metrics.compute_qwc_shots_dm(rho_pure, jw_f00, p_ro=0.0, groups=groups)
        self.assertAlmostEqual(qwc_pure["sum_sigma_ha"], qwc_dm_0["sum_sigma_ha"], places=11)
        self.assertEqual(qwc_pure["n_qwc_shots"], qwc_dm_0["n_qwc_shots"])

        # 3. Brute-force full 256x256 variance on mixed state rho_mix (p_ro = 0).
        rho_mix = dm_eng.evolve_density_matrix(theta, p_2q=1e-2)
        qwc_dm_mix = metrics.compute_qwc_shots_dm(rho_mix, jw_f00, p_ro=0.0, groups=groups)
        sum_sig_bf = 0.0
        for _, g_items in groups:
            Hg = noise.build_full_jw_matrix({it[0]: it[1] for it in g_items}, 8)
            e1 = float(np.sum(Hg * rho_mix))
            e2 = float(np.sum((Hg @ Hg) * rho_mix))
            sum_sig_bf += math.sqrt(max(0.0, e2 - e1 * e1))
        self.assertAlmostEqual(qwc_dm_mix["sum_sigma_ha"], sum_sig_bf, places=10)

        # 4. Independent exact distribution-based verification of REM variance formula at p_ro = 0.05
        # on an all-Z QWC group including weight-3 terms sharing 2 qubits (verifying overlap >= 2 & wt >= 3):
        # Var_{p_noisy}[sum_a c_a (1 - 2 p_ro)^(-|supp(a)|) P_a(z)].
        p_ro_big = 0.05
        z_only_terms = {k: v for k, v in jw_f00["terms"].items() if k != "I" and all(t[0] == "Z" for t in k.split())}
        z_only_terms["Z0 Z1 Z2"] = 0.15
        z_only_terms["Z0 Z1 Z3"] = -0.12
        jw_z = dict(jw_f00)
        jw_z["terms"] = z_only_terms
        jw_z["one_norm_non_identity"] = sum(abs(v) for v in z_only_terms.values())
        qwc_z_rem = metrics.compute_qwc_shots_dm(rho_mix, jw_z, p_ro=p_ro_big)
        self.assertEqual(qwc_z_rem["num_qwc_groups"], 1)

        p_noisy = np.diag(rho_mix).reshape((2,) * 8).copy()
        for axis in range(8):
            p_noisy = (1.0 - p_ro_big) * p_noisy + p_ro_big * np.flip(p_noisy, axis)
        p_noisy = p_noisy.reshape(-1)
        basis = np.arange(256, dtype=np.int64)
        eta = 1.0 - 2.0 * p_ro_big
        rem_vals = np.zeros(256, dtype=np.float64)
        for pstr, c in z_only_terms.items():
            _, zm, _ = jw_utils.sparse_str_to_masks(pstr, n_qubits=8)
            wt = len(pstr.split())
            rem_vals += float(c) * (eta ** (-wt)) * ansatz.pauli_z_signs(basis, zm, 8)
        mean_rem = float(np.dot(p_noisy, rem_vals))
        var_rem = float(np.dot(p_noisy, (rem_vals - mean_rem) ** 2))
        self.assertAlmostEqual(qwc_z_rem["sum_sigma_ha"], math.sqrt(var_rem), places=10)

        # 5. Mixed sparse + dense n_traj=10 test for DenseQWCEnsembleAccumulator (exercises non-zero xm!=0 X/Y,
        # yc % 4 == 2 sign, BOTH sparse nz<=dim//2 and dense nz>dim//2 branches, unequal 4-fold chunks [3, 3, 2, 2],
        # and n_qwc_shots_se > 0), plus n_traj < 8, p_zero_error=1.0, and shape/count validation guards.
        rng_d = np.random.default_rng(20261229)
        ideal_d = rng_d.normal(size=256)
        ideal_d /= np.linalg.norm(ideal_d)
        traj_vecs = []
        for idx_t in range(10):
            if idx_t < 5:
                # Sparse vector (<= 64 non-zeros) preserving non-zero X/Y overlaps across basis pairs.
                v = np.zeros(256, dtype=np.float64)
                nz_idx = rng_d.choice(256, size=48, replace=False)
                v[nz_idx] = rng_d.normal(size=48)
            else:
                v = rng_d.normal(size=256)
            v /= np.linalg.norm(v)
            traj_vecs.append(v)
        p0_mix = 0.35
        rho_ens = p0_mix * np.outer(ideal_d, ideal_d)
        for v in traj_vecs:
            rho_ens += ((1.0 - p0_mix) / 10.0) * np.outer(v, v)

        acc = metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=10)
        for v in traj_vecs:
            acc.add_trajectory(v)
        qwc_ens = acc.finalize(ideal_d, p0_mix)
        qwc_exact_ens = metrics.compute_qwc_shots_dm(rho_ens, jw_f00, p_ro=noise.PRIMARY_P_RO)
        self.assertAlmostEqual(qwc_ens["sum_sigma_ha"], qwc_exact_ens["sum_sigma_ha"], places=10)
        self.assertEqual(qwc_ens["n_qwc_shots"], qwc_exact_ens["n_qwc_shots"])
        self.assertEqual(acc.fold_counts, [3, 3, 2, 2])
        # Independently check 4-fold stdev formula for n_qwc_shots_se.
        slices = ((0, 3), (3, 6), (6, 8), (8, 10))
        expected_fold_shots = []
        for s0, s1 in slices:
            rho_f = p0_mix * np.outer(ideal_d, ideal_d)
            for v in traj_vecs[s0:s1]:
                rho_f += ((1.0 - p0_mix) / float(s1 - s0)) * np.outer(v, v)
            expected_fold_shots.append(
                float(metrics.compute_qwc_shots_dm(rho_f, jw_f00, p_ro=noise.PRIMARY_P_RO)["n_qwc_shots"])
            )
        expected_se = statistics.stdev(expected_fold_shots) / 2.0
        self.assertGreater(expected_se, 0.0)
        self.assertAlmostEqual(qwc_ens["n_qwc_shots_se"], expected_se, places=6)

        # Single-fold n_traj=4 (< 8) yields n_qwc_shots_se == 0.0 and exact DM parity.
        acc4 = metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=4)
        rho_ens4 = p0_mix * np.outer(ideal_d, ideal_d)
        for v in traj_vecs[:4]:
            acc4.add_trajectory(v)
            rho_ens4 += ((1.0 - p0_mix) / 4.0) * np.outer(v, v)
        qwc_ens4 = acc4.finalize(ideal_d, p0_mix)
        qwc_exact4 = metrics.compute_qwc_shots_dm(rho_ens4, jw_f00, p_ro=noise.PRIMARY_P_RO)
        self.assertEqual(qwc_ens4["n_qwc_shots"], qwc_exact4["n_qwc_shots"])
        self.assertEqual(qwc_ens4["n_qwc_shots_se"], 0.0)

        # p_zero_error=1.0 with 0 trajectories matches compute_qwc_shots_pure and yields SE 0.0.
        acc_p1 = metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=4)
        qwc_p1 = acc_p1.finalize(ideal_d, 1.0)
        qwc_pure_ro = metrics.compute_qwc_shots_pure(ideal_d, jw_f00, p_ro=noise.PRIMARY_P_RO)
        self.assertEqual(qwc_p1["n_qwc_shots"], qwc_pure_ro["n_qwc_shots"])
        self.assertEqual(qwc_p1["n_qwc_shots_se"], 0.0)

        # Shape-mismatch, over-count, and under-count validation guards.
        acc_err = metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=2)
        with self.assertRaisesRegex(ValueError, "1D trajectory vector"):
            acc_err.add_trajectory(np.zeros(16, dtype=np.float64))
        acc_err.add_trajectory(traj_vecs[0])
        with self.assertRaisesRegex(ValueError, "expected 2 \\(> 0\\) trajectories"):
            acc_err.finalize(ideal_d, 0.5)
        acc_err.add_trajectory(traj_vecs[1])
        with self.assertRaisesRegex(ValueError, "more trajectories"):
            acc_err.add_trajectory(traj_vecs[2])
        with self.assertRaisesRegex(ValueError, "1D ideal statevector"):
            acc_err.finalize(np.zeros(16, dtype=np.float64), 0.5)
        with self.assertRaisesRegex(ValueError, "non-negative int"):
            metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=-1)
        acc_zero = metrics.DenseQWCEnsembleAccumulator(jw_f00, p_ro=noise.PRIMARY_P_RO, n_traj=0)
        with self.assertRaisesRegex(ValueError, "expected 0 \\(> 0\\) trajectories"):
            acc_zero.finalize(ideal_d, 0.5)

        # 6. Analytical QPE sanity on f00 cas8 (where C1 HF overlap == 0.0).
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
            with self.assertRaisesRegex(ValueError, "not a directory"):
                runner.validate_output_path(existing / "child.json")
            with self.assertRaisesRegex(ValueError, "does not exist"):
                runner.validate_output_path(tmp_path / "nonexistent_dir" / "out.json")

            # Symlink guards: reject target symlink (incl. dangling) and direct parent symlink,
            # while ALLOWING a symlinked grandparent ancestor (macOS /var -> private/var parity).
            if os.name == "posix":
                dangling = tmp_path / "dangling.json"
                dangling.symlink_to(tmp_path / "missing_target.json")
                with self.assertRaisesRegex(ValueError, "symbolic link"):
                    runner.validate_output_path(dangling)

                real_dir = tmp_path / "real_dir"
                real_dir.mkdir()
                link_dir = tmp_path / "link_dir"
                link_dir.symlink_to(real_dir)
                with self.assertRaisesRegex(ValueError, "parent directory must not be a symbolic link"):
                    runner.validate_output_path(link_dir / "out.json")

                sub_inside_link = real_dir / "sub"
                sub_inside_link.mkdir()
                grandparent_out = link_dir / "sub" / "mac_style.json"
                runner.write_new_bytes(grandparent_out, b'{"ok": true}\n')
                self.assertEqual(grandparent_out.read_text(encoding="utf-8"), '{"ok": true}\n')

            # CLI refuses overwrite and mutually exclusive flags with exit 2.
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                runner.main(["--output", str(existing)])
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(existing.read_text(encoding="utf-8"), '{"keep": true}\n')

            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx_mx:
                runner.main(["--output", str(tmp_path / "a.json"), "--score-only", str(existing)])
            self.assertEqual(ctx_mx.exception.code, 2)

            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx_w:
                runner.main(["--score-only", str(existing), "--workers", "2"])
            self.assertEqual(ctx_w.exception.code, 2)

            # --score-only rejects malformed schema, NaN, bool schema_version, symlinks, FIFOs,
            # max_bytes overflow, parent traversal, RecursionError, and OverflowError with exit 2.
            with redirect_stderr(io.StringIO()):
                rc_bad = runner.main(["--score-only", str(existing)])
            self.assertEqual(rc_bad, 2)

            nan_file = tmp_path / "nan.json"
            nan_file.write_text('{"schema_version": 1, "x": NaN}\n', encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                rc_nan = runner.main(["--score-only", str(nan_file)])
            self.assertEqual(rc_nan, 2)

            bool_schema = tmp_path / "bool_schema.json"
            bool_schema.write_text('{"schema_version": true}\n', encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                rc_bool = runner.main(["--score-only", str(bool_schema)])
            self.assertEqual(rc_bool, 2)

            deep_file = tmp_path / "deep.json"
            deep_file.write_text('{"a":' * 1500 + "1" + "}" * 1500 + "\n", encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                rc_deep = runner.main(["--score-only", str(deep_file)])
            self.assertEqual(rc_deep, 2)

            with self.assertRaisesRegex(ValueError, "parent-traversal"):
                runner.read_bounded_regular_json(tmp_path / ".." / "existing.json")
            with self.assertRaisesRegex(ValueError, "byte safety limit"):
                runner.read_bounded_regular_json(existing, max_bytes=4)
            with self.assertRaises(ValueError):
                runner.render_results_json_bytes({"bad": float("nan")})

            if os.name == "posix":
                in_link = tmp_path / "in_link.json"
                in_link.symlink_to(existing)
                with redirect_stderr(io.StringIO()):
                    rc_link = runner.main(["--score-only", str(in_link)])
                self.assertEqual(rc_link, 2)

                fifo_path = tmp_path / "named_pipe.json"
                os.mkfifo(fifo_path)
                with redirect_stderr(io.StringIO()):
                    rc_fifo = runner.main(["--score-only", str(fifo_path)])
                self.assertEqual(rc_fifo, 2)

                # _resolve_git_executable must ignore relative/CWD PATH entries (Windows/POSIX hijacking guard).
                fake_bin = tmp_path / "relbin"
                fake_bin.mkdir()
                fake_git = fake_bin / "git"
                fake_git.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                fake_git.chmod(stat.S_IRWXU)
                orig_cwd = os.getcwd()
                try:
                    os.chdir(tmp_path)
                    with mock.patch.dict(os.environ, {"PATH": f".{os.pathsep}relbin{os.pathsep}"}):
                        self.assertIsNone(runner._resolve_git_executable())
                finally:
                    os.chdir(orig_cwd)

            # Mid-write failure leaves neither partial target nor stray temp files.
            partial = tmp_path / "partial.json"
            with mock.patch("os.fsync", side_effect=OSError("simulated ENOSPC")):
                with self.assertRaisesRegex(OSError, "simulated ENOSPC"):
                    runner.write_new_bytes(partial, b"{}\n")
            self.assertFalse(partial.exists())
            self.assertEqual([p.name for p in tmp_path.glob(".partial.json.*.tmp")], [])

            # Non-hard-link filesystem fallback (os.link -> EOPNOTSUPP): both success and mid-write cleanup,
            # plus TOCTOU FileExistsError cleaning up its temporary dotfile.
            no_link_ok = tmp_path / "no_link_ok.json"
            with mock.patch("os.link", side_effect=OSError(errno.EOPNOTSUPP, "no hard links")):
                runner.write_new_bytes(no_link_ok, b'{"fallback": 1}\n')
            self.assertEqual(no_link_ok.read_text(encoding="utf-8"), '{"fallback": 1}\n')
            self.assertEqual([p.name for p in tmp_path.glob(".no_link_ok.json.*.tmp")], [])

            no_link_fail = tmp_path / "no_link_fail.json"
            fsync_calls = [0]
            orig_fsync = os.fsync

            def _fail_second_fsync(fd: int) -> None:
                fsync_calls[0] += 1
                if fsync_calls[0] >= 2:
                    raise OSError("simulated fallback fsync failure")
                orig_fsync(fd)

            with (
                mock.patch("os.link", side_effect=OSError(errno.EOPNOTSUPP, "no hard links")),
                mock.patch("os.fsync", side_effect=_fail_second_fsync),
            ):
                with self.assertRaisesRegex(OSError, "simulated fallback fsync failure"):
                    runner.write_new_bytes(no_link_fail, b'{"fallback": 2}\n')
            self.assertFalse(no_link_fail.exists())
            self.assertEqual([p.name for p in tmp_path.glob(".no_link_fail.json.*.tmp")], [])

            toctou_target = tmp_path / "toctou.json"
            with mock.patch("os.link", side_effect=FileExistsError("race")):
                with self.assertRaises(FileExistsError):
                    runner.write_new_bytes(toctou_target, b"{}\n")
            self.assertEqual([p.name for p in tmp_path.glob(".toctou.json.*.tmp")], [])

            # CLI --workers 0 rejection (exit 2) and --output success path (stubbed run_all -> exit 0).
            fresh_out = tmp_path / "cli_out.json"
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx_w0:
                runner.main(["--output", str(fresh_out), "--workers", "0"])
            self.assertEqual(ctx_w0.exception.code, 2)
            self.assertFalse(fresh_out.exists())

            stub_payload = {
                "schema_version": 1,
                "operational": {"total_wall_time_s": 0.12},
                "scoring": {"verdict": "worked-no-advantage", "project_decision": "defer"},
                "theta": [0.1, 0.2],
            }
            out_cli = io.StringIO()
            with mock.patch.object(runner, "run_all", return_value=stub_payload), redirect_stdout(out_cli):
                rc_out = runner.main(["--output", str(fresh_out), "--workers", "1"])
            self.assertEqual(rc_out, 0)
            self.assertEqual(fresh_out.read_bytes(), runner.render_results_json_bytes(stub_payload))
            self.assertIn("SHA-256:", out_cli.getvalue())

        # _get_worker_trajectory_ops cache hit, same-geometry coexistence, geometry eviction, and p_ro/terms miss.
        try:
            runner._WORKER_CSR_CACHE.clear()
            with mock.patch.object(
                noise, "build_trajectory_operators", wraps=noise.build_trajectory_operators
            ) as build_spy:
                ops_a = runner._get_worker_trajectory_ops("f00", 4, self.jw_map[("f00", 4)], p_ro=noise.PRIMARY_P_RO)
                ops_a2 = runner._get_worker_trajectory_ops("f00", 4, self.jw_map[("f00", 4)], p_ro=noise.PRIMARY_P_RO)
                self.assertIs(ops_a, ops_a2)
                self.assertEqual(build_spy.call_count, 1)

                # Same geometry, different active space coexists.
                runner._get_worker_trajectory_ops("f00", 6, self.jw_map[("f00", 6)], p_ro=noise.PRIMARY_P_RO)
                self.assertEqual(len(runner._WORKER_CSR_CACHE), 2)
                self.assertEqual(build_spy.call_count, 2)

                # Different p_ro for same (geom, ncas) evicts stale (f00, 4) entry rather than accumulating.
                runner._get_worker_trajectory_ops("f00", 4, self.jw_map[("f00", 4)], p_ro=0.02)
                self.assertEqual(len(runner._WORKER_CSR_CACHE), 2)
                self.assertEqual(build_spy.call_count, 3)

                # Perturbed terms for same (geom, ncas) misses cache even if one_norm_non_identity is unchanged.
                jw_pert = copy.deepcopy(self.jw_map[("f00", 4)])
                first_k = next(k for k in jw_pert["terms"] if k != "I")
                jw_pert["terms"][first_k] = -float(jw_pert["terms"][first_k])
                runner._get_worker_trajectory_ops("f00", 4, jw_pert, p_ro=0.02)
                self.assertEqual(len(runner._WORKER_CSR_CACHE), 2)
                self.assertEqual(build_spy.call_count, 4)

                # Switching geometry evicts all prior-geometry entries.
                runner._get_worker_trajectory_ops("f05", 4, self.jw_map[("f05", 4)], p_ro=noise.PRIMARY_P_RO)
                self.assertEqual(len(runner._WORKER_CSR_CACHE), 1)
                self.assertEqual(build_spy.call_count, 5)
        finally:
            runner._WORKER_CSR_CACHE.clear()

        # Tier-0 hash mismatch rejection and git-missing / timeout provenance degradation.
        with mock.patch.object(runner, "TIER0_RECEIPT_SHA256", "0" * 64):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                runner.load_verified_tier0()

        orig_subproc_run = subprocess.run

        def _timeout_git(cmd, *a, **kw):
            if cmd and "git" in str(cmd[0]).lower():
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=15)
            return orig_subproc_run(cmd, *a, **kw)

        with redirect_stderr(io.StringIO()), mock.patch.object(subprocess, "run", side_effect=_timeout_git):
            prov_t = runner.collect_provenance(workers=1)
        self.assertIsNone(prov_t["git_commit"])
        self.assertIsNone(prov_t["git_uncommitted_changes"])

        with redirect_stderr(io.StringIO()), mock.patch.object(runner, "_resolve_git_executable", return_value=None):
            prov_nogit = runner.collect_provenance(workers=1)
        self.assertIsNone(prov_nogit["git_commit"])
        self.assertIsNone(prov_nogit["git_uncommitted_changes"])

        # Comprehensive Rule 6/7 scorer tests covering every individual gate and fail-closed validation.
        def _make_synth(
            passing_ansatz: str = "uccgsd2",
            *,
            ideal_err_mha: float = 0.1,
            noisy_err_mha: float = 0.5,
            f00_delta_shift_mha: float = 0.0,
            noisy_s2: float = 0.01,
            noisy_shots: int | None = None,
            seed4_extra_err_mha: float = 0.0,
            seed_spread_mha: float = 0.0,
            cas8_extra_err_mha: float = 0.0,
            cost_usd: float = 0.0,
            wall_s: float = 100.0,
        ) -> dict:
            ans_dict = {}
            for name in ansatz.ANSATZ_NAMES:
                target_sym = "c1_singlet" if name == "qnp_hea" else "d2h_ag"
                spaces = {}
                for ncas in (4, 6, 8):
                    ck = f"cas{ncas}"
                    geoms = {}
                    for g in ("f00", "f05", "f10"):
                        fci_info = self.tier0["geometries"][g]["active_spaces"][ck]["fci"]
                        ref = float(
                            fci_info["d2h_ag_singlet_energy_ha"] if target_sym == "d2h_ag" else fci_info["energy_ha"]
                        )
                        cap = metrics.QWC_SHOT_CAPS[ncas]
                        is_pass = name == passing_ansatz
                        g_shift = f00_delta_shift_mha if (is_pass and g == "f00") else 0.0
                        c8_shift = cas8_extra_err_mha if (is_pass and ncas == 8) else 0.0
                        ideal_seeds = [
                            {
                                "seed": s,
                                "energy_ha": ref + (ideal_err_mha if is_pass else 10.0) * 1e-3,
                                "s_squared": 1e-6,
                                "converged": True,
                                "qwc": {"n_qwc_shots": cap // 2},
                            }
                            for s in range(5)
                        ]
                        noisy_seeds = []
                        for s in range(5):
                            spread = (s - 2) * seed_spread_mha if is_pass else 0.0
                            s4 = seed4_extra_err_mha if (is_pass and s == 4) else 0.0
                            err_mha = (noisy_err_mha + g_shift + c8_shift + spread + s4) if is_pass else 10.0
                            sh = (cap // 2) if (noisy_shots is None or not is_pass) else noisy_shots
                            noisy_seeds.append(
                                {
                                    "seed": s,
                                    "energy_ha": ref + err_mha * 1e-3,
                                    "energy_se_ha": 0.0,
                                    "s_squared": noisy_s2 if is_pass else 0.1,
                                    "converged": True,
                                    "qwc": {"n_qwc_shots": sh},
                                }
                            )
                        geoms[g] = {"ideal": {"seeds": ideal_seeds}, "primary_noisy": {"seeds": noisy_seeds}}
                    spaces[ck] = {"geometries": geoms}
                ans_dict[name] = {"target_symmetry": target_sym, "active_spaces": spaces}
            return {
                "operational": {
                    "marginal_cloud_cost_usd": cost_usd,
                    "per_geometry_wall_time_s": {"f00": wall_s, "f05": wall_s, "f10": wall_s},
                },
                "ansatze": ans_dict,
            }

        # Passing d2h_ag ansatz AND passing c1_singlet ansatz (verifying f00 cas8 C1 target != D2h Ag).
        sc_pass = metrics.score_exp004(_make_synth("uccgsd2"), self.tier0)
        self.assertEqual(sc_pass["verdict"], "worked-no-advantage")
        self.assertEqual(sc_pass["project_decision"], "continue research")

        sc_qnp = metrics.score_exp004(_make_synth("qnp_hea"), self.tier0)
        self.assertEqual(sc_qnp["project_decision"], "continue research")
        self.assertTrue(sc_qnp["ansatze"]["qnp_hea"]["passed_all_primary_gates"])

        # Suite-level wall_time > 600 flags operational_gates.wall_time_bound_pass=False without failing Rule 7 ansatz.
        sc_slow = metrics.score_exp004(_make_synth("uccgsd2", wall_s=750.0), self.tier0)
        self.assertFalse(sc_slow["operational_gates"]["wall_time_bound_pass"])
        self.assertEqual(sc_slow["project_decision"], "continue research")

        # Isolated single-gate failures must each trigger defer.
        for label, kwargs in (
            ("noisy_acc", {"noisy_err_mha": 2.0}),
            ("ideal_only", {"ideal_err_mha": 2.0}),
            ("cas8_only", {"cas8_extra_err_mha": 1.5}),
            ("delta_e_only", {"noisy_err_mha": -0.9, "f00_delta_shift_mha": 1.8}),  # f00=+0.9, f10=-0.9 -> dE=+1.8
            ("spin_purity", {"noisy_s2": 0.06}),
            ("seed_std", {"noisy_err_mha": 0.0, "seed_spread_mha": 0.4}),  # all <=0.8 mHa, std=0.63 > 0.5
            ("4_of_5_seeds", {"noisy_err_mha": 0.8, "seed4_extra_err_mha": 0.9}),  # mean=0.98, std=0.40, seed4=1.7
            ("qwc_shots", {"noisy_shots": 9_999_999}),
            ("cost_gt_0", {"cost_usd": 0.01}),
        ):
            sc_f = metrics.score_exp004(_make_synth("uccgsd2", **kwargs), self.tier0)
            self.assertEqual(sc_f["project_decision"], "defer", f"Isolated failure {label} did not trigger defer")

        # Single-seed QWC failure (4 seeds at cap//2, seed 4 at cap+1 -> mean < cap) and single-seed negative S^2.
        s_one_qwc = _make_synth("uccgsd2")
        s_one_qwc["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["primary_noisy"]["seeds"][4][
            "qwc"
        ]["n_qwc_shots"] = (metrics.QWC_SHOT_CAPS[4] + 1)
        sc_one_qwc = metrics.score_exp004(s_one_qwc, self.tier0)
        self.assertEqual(sc_one_qwc["project_decision"], "defer")
        self.assertFalse(sc_one_qwc["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["primary_noisy"]["gates"]["qwc_shots_5_of_5"])

        s_neg_spin = _make_synth("uccgsd2")
        s_neg_spin["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["primary_noisy"]["seeds"][4][
            "s_squared"
        ] = -0.06
        sc_neg_spin = metrics.score_exp004(s_neg_spin, self.tier0)
        self.assertEqual(sc_neg_spin["project_decision"], "defer")
        self.assertFalse(sc_neg_spin["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["primary_noisy"]["gates"]["spin_purity"])

        # Fail-closed rejection of tampered / untrusted receipt inputs.
        bad_sym = _make_synth("uccgsd2")
        bad_sym["ansatze"]["uccgsd2"]["target_symmetry"] = "c1_singlet"
        with self.assertRaisesRegex(ValueError, "target_symmetry mismatch"):
            metrics.score_exp004(bad_sym, self.tier0)

        bad_nan = _make_synth("uccgsd2")
        bad_nan["operational"]["per_geometry_wall_time_s"]["f10"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            metrics.score_exp004(bad_nan, self.tier0)

        bad_cost = _make_synth("uccgsd2")
        bad_cost["operational"]["marginal_cloud_cost_usd"] = -1.0
        with self.assertRaisesRegex(ValueError, "must be >="):
            metrics.score_exp004(bad_cost, self.tier0)

        bad_bool_shots = _make_synth("uccgsd2")
        bad_bool_shots["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["ideal"]["seeds"][0]["qwc"]["n_qwc_shots"] = False
        with self.assertRaisesRegex(ValueError, "Expected integer"):
            metrics.score_exp004(bad_bool_shots, self.tier0)

        bad_dup_seed = _make_synth("uccgsd2")
        bad_dup_seed["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["ideal"]["seeds"][4]["seed"] = 0
        with self.assertRaisesRegex(ValueError, "distinct seed IDs"):
            metrics.score_exp004(bad_dup_seed, self.tier0)

        bad_geom = _make_synth("uccgsd2")
        del bad_geom["operational"]["per_geometry_wall_time_s"]["f10"]
        with self.assertRaisesRegex(ValueError, "exact keys"):
            metrics.score_exp004(bad_geom, self.tier0)

        bad_conv = _make_synth("uccgsd2")
        bad_conv["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["ideal"]["seeds"][0]["converged"] = 1
        with self.assertRaisesRegex(ValueError, "boolean converged"):
            metrics.score_exp004(bad_conv, self.tier0)

        bad_missing_se = _make_synth("uccgsd2")
        del bad_missing_se["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["primary_noisy"]["seeds"][0]["energy_se_ha"]
        with self.assertRaisesRegex(ValueError, "Missing energy_se_ha"):
            metrics.score_exp004(bad_missing_se, self.tier0)

        # Full-envelope --score-only CLI checks: valid exit 0, mutated config/envelope exit 2,
        # 400-digit integer OverflowError exit 2, and tampered scoring exit 1 even under BrokenPipeError.
        def _make_full_receipt() -> dict:
            base = _make_synth("uccgsd2")
            rec = {
                "schema_version": 1,
                "experiment_id": "EXP-004",
                "stage": "tier1_vqe_qpe",
                "provenance": {"tier0_receipt_sha256": runner.TIER0_RECEIPT_SHA256},
                "config": {
                    "spin_penalty": ansatz.SPIN_PENALTY,
                    "noise_model": {
                        "one_qubit_error_ratio": noise.ONE_QUBIT_ERROR_RATIO,
                        "primary_p_2q": noise.PRIMARY_P2Q,
                        "primary_p_ro": noise.PRIMARY_P_RO,
                    },
                },
                "operational": base["operational"],
                "ansatze": base["ansatze"],
            }
            rec["scoring"] = metrics.score_exp004(rec, self.tier0)
            return rec

        with tempfile.TemporaryDirectory() as tmp2:
            tmp2_path = Path(tmp2)
            valid_rec = _make_full_receipt()
            valid_path = tmp2_path / "valid.json"
            valid_path.write_bytes(runner.render_results_json_bytes(valid_rec))
            out_ok = io.StringIO()
            err_ok = io.StringIO()
            with redirect_stdout(out_ok), redirect_stderr(err_ok):
                self.assertEqual(runner.main(["--score-only", str(valid_path)]), 0)
            self.assertEqual(runner.load_strict_json_text(out_ok.getvalue()), valid_rec["scoring"])
            self.assertIn("embedded_scoring_match=True", err_ok.getvalue())

            # Mutated envelope/config fields and 400-digit int OverflowError must all fail closed with exit 2.
            mutations: list[tuple[str, object]] = [
                ("stage", lambda r: r.__setitem__("stage", "tier0")),
                ("experiment_id", lambda r: r.__setitem__("experiment_id", "EXP-999")),
                ("tier0_hash", lambda r: r["provenance"].__setitem__("tier0_receipt_sha256", "0" * 64)),
                ("spin_penalty", lambda r: r["config"].__setitem__("spin_penalty", 1.0)),
                ("primary_p_2q", lambda r: r["config"]["noise_model"].__setitem__("primary_p_2q", 5e-3)),
                ("primary_p_ro", lambda r: r["config"]["noise_model"].__setitem__("primary_p_ro", 5e-3)),
                ("ratio", lambda r: r["config"]["noise_model"].__setitem__("one_qubit_error_ratio", 0.5)),
                (
                    "overflow_shots",
                    lambda r: r["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["ideal"]["seeds"][
                        0
                    ]["qwc"].__setitem__("n_qwc_shots", 10**400),
                ),
                (
                    "overflow_energy",
                    lambda r: r["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f00"]["ideal"]["seeds"][
                        0
                    ].__setitem__("energy_ha", 10**400),
                ),
            ]
            for m_label, mutator in mutations:
                mut_rec = copy.deepcopy(valid_rec)
                mutator(mut_rec)  # type: ignore[operator]
                mpath = tmp2_path / f"mut_{m_label}.json"
                mpath.write_text(json.dumps(mut_rec, allow_nan=False), encoding="utf-8")
                err_mut = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err_mut):
                    self.assertEqual(runner.main(["--score-only", str(mpath)]), 2, f"Mutation {m_label} not exit 2")
                self.assertIn("[EXP-004 --score-only] ERROR (", err_mut.getvalue())

            # Omitted "scoring" key exits 0 (embedded_scoring_match=None); explicit "scoring": null
            # and JSON bool-vs-int type corruption (cost_pass: 1) must both fail with exit 1.
            no_score_rec = copy.deepcopy(valid_rec)
            del no_score_rec["scoring"]
            ns_path = tmp2_path / "no_scoring.json"
            ns_path.write_text(json.dumps(no_score_rec, allow_nan=False), encoding="utf-8")
            err_ns = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_ns):
                self.assertEqual(runner.main(["--score-only", str(ns_path)]), 0)
            self.assertIn("embedded_scoring_match=None", err_ns.getvalue())

            null_score_rec = copy.deepcopy(valid_rec)
            null_score_rec["scoring"] = None
            null_path = tmp2_path / "null_scoring.json"
            null_path.write_text(json.dumps(null_score_rec, allow_nan=False), encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(["--score-only", str(null_path)]), 1)

            type_corrupt_rec = copy.deepcopy(valid_rec)
            type_corrupt_rec["scoring"]["operational_gates"]["cost_pass"] = 1
            tc_path = tmp2_path / "type_corrupt.json"
            tc_path.write_text(json.dumps(type_corrupt_rec, allow_nan=False), encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(["--score-only", str(tc_path)]), 1)

            # Tampered embedded scoring must return exit 1 even if stdout raises BrokenPipeError.
            tampered_rec = copy.deepcopy(valid_rec)
            tampered_rec["scoring"]["project_decision"] = "defer"
            tpath = tmp2_path / "tampered.json"
            tpath.write_text(json.dumps(tampered_rec, allow_nan=False), encoding="utf-8")

            class _BrokenPipeOut:
                def write(self, _s: str) -> int:
                    raise BrokenPipeError("simulated broken pipe")

                def flush(self) -> None:
                    pass

            with redirect_stdout(_BrokenPipeOut()), redirect_stderr(io.StringIO()):  # type: ignore[arg-type]
                self.assertEqual(runner.main(["--score-only", str(tpath)]), 1)

    def test_stubbed_run_all_orchestration_and_cpu_accounting(self) -> None:
        """Fast end-to-end orchestration test for workers=1 vs workers=2, CPU accounting, cache cleanup, and best_seed."""
        sweep_thetas_seen: list[tuple[str, int, str, list[float]]] = []

        def _fake_ideal(task: tuple[str, int, str, int, dict]) -> dict:
            geom, ncas, aname, seed, _jw = task
            # Seed 0 has LOWER raw energy_ha but HIGHER objective_ha (spin penalty) than seed 1;
            # best_seed for noise_sweep must be chosen by objective_ha (seed 1 -> theta=[1.0]).
            fci_info = self.tier0["geometries"][geom]["active_spaces"][f"cas{ncas}"]["fci"]
            ref = float(fci_info["energy_ha"] if aname == "qnp_hea" else fci_info["d2h_ag_singlet_energy_ha"])
            if seed == 0:
                e_ha, obj_ha = ref - 0.005, ref + 0.020
            elif seed == 1:
                e_ha, obj_ha = ref + 0.0005, ref + 0.0005
            else:
                e_ha, obj_ha = ref + 0.002 * seed, ref + 0.002 * seed
            return {
                "kind": "ideal",
                "geom": geom,
                "ncas": ncas,
                "ansatz": aname,
                "seed": seed,
                "energy_ha": e_ha,
                "s_squared": 0.0,
                "objective_ha": obj_ha,
                "nit": 1,
                "nfev": 2,
                "status": 0,
                "grad_inf_norm": 1e-8,
                "converged": True,
                "message": "CONVERGENCE",
                "opt_wall_time_s": 0.001,
                "opt_cpu_time_s": 10.0,
                "wall_time_s": 0.001,
                "cpu_time_s": 10.0,
                "theta": [float(seed)],
                "qwc": {"n_qwc_shots": 1000},
            }

        def _fake_noisy(task: tuple[str, int, str, int, dict]) -> dict:
            geom, ncas, aname, seed, _jw = task
            fci_info = self.tier0["geometries"][geom]["active_spaces"][f"cas{ncas}"]["fci"]
            ref = float(fci_info["energy_ha"] if aname == "qnp_hea" else fci_info["d2h_ag_singlet_energy_ha"])
            return {
                "kind": "noisy",
                "geom": geom,
                "ncas": ncas,
                "ansatz": aname,
                "seed": seed,
                "engine": "exact_density_matrix" if ncas == 4 else "rao_blackwell_trajectories",
                "energy_ha": ref + 0.01,
                "energy_se_ha": 0.0 if ncas == 4 else 1e-4,
                "energy_raw_ha": ref + 0.02,
                "energy_raw_se_ha": 0.0,
                "readout_bias_mha": 10.0,
                "s_squared": 0.01,
                "s_squared_se": 0.0,
                "objective_ha": ref + 0.01,
                "nit": 1,
                "nfev": 2,
                "status": 0,
                "converged": True,
                "message": "CONVERGENCE",
                "opt_wall_time_s": 0.001,
                "opt_cpu_time_s": 10.0,
                "wall_time_s": 0.001,
                "cpu_time_s": 10.0,
                "theta": [float(seed)],
                "qwc": {"n_qwc_shots": 1000},
            }

        def _fake_sweep(task: tuple[str, int, str, int, float, list[float], dict]) -> dict:
            geom, ncas, aname, idx_p, p_2q, best_theta, _jw = task
            sweep_thetas_seen.append((geom, ncas, aname, list(best_theta)))
            return {
                "kind": "sweep",
                "geom": geom,
                "ncas": ncas,
                "ansatz": aname,
                "idx_p": idx_p,
                "point": {
                    "p_2q": float(p_2q),
                    "p_1q": float(p_2q * noise.ONE_QUBIT_ERROR_RATIO),
                    "p_ro": float(noise.PRIMARY_P_RO),
                    "energy_rem_p_ro_1e3_ha": -500.0,
                    "energy_raw_p_ro_1e3_ha": -499.9,
                    "readout_bias_mha": 100.0,
                },
                "wall_time_s": 0.001,
                "cpu_time_s": 10.0,
            }

        created_pools: list[object] = []

        class _FakeSyncPool:
            def __init__(self, max_workers: int, mp_context: object = None) -> None:
                self.max_workers = max_workers
                self.shutdown_called = False
                self.shutdown_kwargs: dict[str, object] = {}
                self._processes: dict[int, object] | None = {}
                created_pools.append(self)

            def submit(self, fn, *args, **kwargs):
                fut: concurrent.futures.Future = concurrent.futures.Future()
                try:
                    fut.set_result(fn(*args, **kwargs))
                except BaseException as exc:
                    fut.set_exception(exc)
                return fut

            def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
                self.shutdown_called = True
                self.shutdown_kwargs = {"wait": wait, "cancel_futures": cancel_futures}
                self._processes = None

        # Total tasks across 3 geometries = 3 * 9 * (5 + 5 + 4) = 378 -> 3780.0 s stubbed task CPU.
        # Yield futures in reversed order to verify noise_sweep and seed sorting under out-of-order completion.
        with (
            mock.patch.object(runner, "_run_ideal_seed_task", side_effect=_fake_ideal),
            mock.patch.object(runner, "_run_noisy_seed_task", side_effect=_fake_noisy),
            mock.patch.object(runner, "_run_noise_sweep_point_task", side_effect=_fake_sweep),
            mock.patch.object(runner, "ProcessPoolExecutor", _FakeSyncPool),
            mock.patch.object(runner, "as_completed", side_effect=lambda futs: reversed(list(futs))),
            redirect_stderr(io.StringIO()),
        ):
            # Pre-seed worker CSR cache to verify workers=1 finally: clears it cleanly.
            runner._WORKER_CSR_CACHE[("dummy", 4, 0.001, "0")] = object()  # type: ignore[assignment]
            res_w1 = runner.run_all(workers=1, output_label="<stub-w1>")
            self.assertEqual(len(runner._WORKER_CSR_CACHE), 0)

            sweep_thetas_seen.clear()
            prev_sig = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
            res_w2 = runner.run_all(workers=2, output_label="<stub-w2>")
            if hasattr(signal, "SIGTERM"):
                self.assertEqual(signal.getsignal(signal.SIGTERM), prev_sig)

        self.assertEqual(len(created_pools), 1)
        self.assertTrue(getattr(created_pools[0], "shutdown_called"))

        # Verify CPU accounting: workers=1 MUST NOT double-count stubbed task cpu_time_s (3780 s),
        # whereas workers=2 adds parent_cpu + sum(per_geom_worker_cpu_time_s) == parent_cpu + 3780 s.
        self.assertAlmostEqual(sum(res_w1["operational"]["per_geometry_worker_cpu_time_s"].values()), 3780.0, places=6)
        self.assertLess(res_w1["operational"]["total_cpu_time_s"], 100.0)
        self.assertAlmostEqual(sum(res_w2["operational"]["per_geometry_worker_cpu_time_s"].values()), 3780.0, places=6)
        self.assertGreaterEqual(res_w2["operational"]["total_cpu_time_s"], 3780.0)
        self.assertLess(res_w2["operational"]["total_cpu_time_s"], 3900.0)

        # Verify dynamic noise_sweep dispatch ran all 27 * 4 = 108 points using seed 1 (min objective_ha)
        # and sorted noise_sweep strictly in NOISE_SWEEP_P2Q order despite reversed future completion.
        self.assertEqual(len(sweep_thetas_seen), 108)
        self.assertTrue(all(th == [1.0] for _, _, _, th in sweep_thetas_seen))
        expected_p2q = list(noise.NOISE_SWEEP_P2Q)
        for res in (res_w1, res_w2):
            for aname in ansatz.ANSATZ_NAMES:
                for ck in ("cas4", "cas6", "cas8"):
                    for g in runner.GEOMETRIES:
                        entry = res["ansatze"][aname]["active_spaces"][ck]["geometries"][g]
                        self.assertEqual([s["seed"] for s in entry["ideal"]["seeds"]], [0, 1, 2, 3, 4])
                        self.assertEqual([s["seed"] for s in entry["primary_noisy"]["seeds"]], [0, 1, 2, 3, 4])
                        self.assertEqual([pt["p_2q"] for pt in entry["noise_sweep"]], expected_p2q)

        # Verify workers=2 failure path invokes _terminate_pool_workers, cancels futures on shutdown,
        # and restores the previous SIGTERM handler.
        created_pools.clear()

        def _boom(_task: tuple) -> dict:
            raise RuntimeError("simulated worker boom")

        prev_sig_fail = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
        with (
            mock.patch.object(runner, "_run_ideal_seed_task", side_effect=_fake_ideal),
            mock.patch.object(runner, "_run_noisy_seed_task", side_effect=_boom),
            mock.patch.object(runner, "ProcessPoolExecutor", _FakeSyncPool),
            mock.patch.object(runner, "_terminate_pool_workers", wraps=runner._terminate_pool_workers) as term_spy,
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated worker boom"):
                runner.run_all(workers=2, output_label="<stub-fail>")
        self.assertEqual(term_spy.call_count, 1)
        self.assertEqual(len(created_pools), 1)
        self.assertTrue(getattr(created_pools[0], "shutdown_called"))
        self.assertEqual(getattr(created_pools[0], "shutdown_kwargs"), {"wait": True, "cancel_futures": True})
        if hasattr(signal, "SIGTERM"):
            self.assertEqual(signal.getsignal(signal.SIGTERM), prev_sig_fail)

        # Verify live POSIX SIGTERM delivery raises SystemExit(128 + SIGTERM), runs BaseException teardown,
        # and restores the previous SIGTERM handler.
        if os.name == "posix" and hasattr(signal, "SIGTERM"):
            created_pools.clear()
            prev_sig_term = signal.getsignal(signal.SIGTERM)
            handler_installed = [False]

            def _raise_sigterm_on_wait(_futs):
                handler_installed[0] = signal.getsignal(signal.SIGTERM) != prev_sig_term
                signal.raise_signal(signal.SIGTERM)
                return iter(())

            with (
                mock.patch.object(runner, "_run_ideal_seed_task", side_effect=_fake_ideal),
                mock.patch.object(runner, "_run_noisy_seed_task", side_effect=_fake_noisy),
                mock.patch.object(runner, "ProcessPoolExecutor", _FakeSyncPool),
                mock.patch.object(runner, "as_completed", side_effect=_raise_sigterm_on_wait),
                mock.patch.object(runner, "_terminate_pool_workers", wraps=runner._terminate_pool_workers) as term_sig,
                redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as ctx_sig:
                    runner.run_all(workers=2, output_label="<stub-sigterm>")
            self.assertTrue(handler_installed[0])
            self.assertEqual(ctx_sig.exception.code, 128 + signal.SIGTERM)
            self.assertEqual(term_sig.call_count, 1)
            self.assertEqual(len(created_pools), 1)
            self.assertTrue(getattr(created_pools[0], "shutdown_called"))
            self.assertEqual(getattr(created_pools[0], "shutdown_kwargs"), {"wait": True, "cancel_futures": True})
            self.assertEqual(signal.getsignal(signal.SIGTERM), prev_sig_term)

        # Direct unit tests for _terminate_pool_workers: _processes=None (no AttributeError) and stubborn worker -> kill().
        class _NullProcPool:
            _processes = None

        runner._terminate_pool_workers(_NullProcPool(), grace_s=0.01)  # type: ignore[arg-type]

        class _StubbornProc:
            def __init__(self) -> None:
                self.alive = True
                self.terminated = False
                self.killed = False

            def is_alive(self) -> bool:
                return self.alive

            def terminate(self) -> None:
                self.terminated = True

            def kill(self) -> None:
                self.killed = True
                self.alive = False

        class _StubbornPool:
            def __init__(self, proc: _StubbornProc) -> None:
                self._processes = {1: proc}

        stub_proc = _StubbornProc()
        runner._terminate_pool_workers(_StubbornPool(stub_proc), grace_s=0.02)  # type: ignore[arg-type]
        self.assertTrue(stub_proc.terminated)
        self.assertTrue(stub_proc.killed)

    def test_frozen_results_receipt_provenance_replay_and_report_sync(self) -> None:
        results_path = EXP_DIR / "results.json"
        report_path = REPO_ROOT / "experiments" / "EXP-004.md"
        expected_results_sha256 = "9da70c77d35c4b38ffcf54f2e98b1302c945fbe8e79c65198bfaa9f6af4f1170"

        self.assertFalse(results_path.is_symlink())
        self.assertTrue(results_path.is_file())
        raw = results_path.read_bytes()
        self.assertEqual(runner.sha256_bytes(raw), expected_results_sha256)

        receipt = runner.load_strict_json_text(raw.decode("utf-8"))
        # Verify canonical serializer reproduces the exact committed results.json bytes.
        self.assertEqual(runner.render_results_json_bytes(receipt), raw)
        report_text = report_path.read_text(encoding="utf-8")

        # 1. Verify clean-tree provenance, load/CPU metadata, and all 6 SOURCE_FILES hashes.
        prov = receipt["provenance"]
        self.assertEqual(receipt["stage"], "tier1_vqe_qpe")
        self.assertIs(prov["git_uncommitted_changes"], False)
        self.assertEqual(prov["git_commit"], "a4566a924c12c28d039fd0ff26f57823506fe0ac")
        self.assertEqual(prov["tier0_receipt_sha256"], runner.TIER0_RECEIPT_SHA256)
        self.assertIsInstance(prov["cpu_count"], int)
        self.assertIn(expected_results_sha256, report_text)
        self.assertIn(prov["git_commit"], report_text)
        for filename in runner.SOURCE_FILES:
            on_disk_sha = runner.sha256_file(EXP_DIR / filename)
            self.assertEqual(prov["source_sha256"][filename], on_disk_sha, filename)
            self.assertIn(on_disk_sha, report_text)

        # 2. Deterministic re-scoring AND live --score-only CLI verification (plus tampered-scoring exit 1).
        rescored = metrics.score_exp004(receipt, self.tier0)
        self.assertEqual(rescored, receipt["scoring"])
        self.assertEqual(rescored["verdict"], "worked-no-advantage")
        self.assertEqual(rescored["project_decision"], "defer")
        self.assertTrue(rescored["operational_gates"]["wall_time_bound_pass"])

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = runner.main(["--score-only", str(results_path)])
        self.assertEqual(rc, 0)
        self.assertEqual(runner.load_strict_json_text(out_buf.getvalue()), receipt["scoring"])
        self.assertIn("embedded_scoring_match=True", err_buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            tampered = dict(receipt)
            tampered["scoring"] = {**receipt["scoring"], "project_decision": "continue research"}
            tpath = Path(tmp) / "tampered.json"
            tpath.write_text(json.dumps(tampered, allow_nan=False), encoding="utf-8")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_t = runner.main(["--score-only", str(tpath)])
            self.assertEqual(rc_t, 1)

        # 3. Verify all 27 circuit_stats and all 9 qpe_resources entries deterministically.
        for aname in ansatz.ANSATZ_NAMES:
            for ncas in runner.ACTIVE_SPACES:
                ck = f"cas{ncas}"
                for g in runner.GEOMETRIES:
                    sp = ansatz.build_ansatz(aname, self.jw_map[(g, ncas)], ncas // 2)
                    rec_cs = receipt["ansatze"][aname]["active_spaces"][ck]["geometries"][g]["circuit_stats"]
                    self.assertEqual(
                        rec_cs,
                        {
                            "n_qubits": sp.n_qubits,
                            "n_params": sp.n_params,
                            "n_1q_gates": sp.n_1q_gates,
                            "n_2q_gates": sp.n_2q_gates,
                            "cx_depth": sp.cx_depth,
                        },
                    )
        for ncas in runner.ACTIVE_SPACES:
            ck = f"cas{ncas}"
            for g in runner.GEOMETRIES:
                fci_info = self.tier0["geometries"][g]["active_spaces"][ck]["fci"]
                expected_qpe = metrics.estimate_qpe_resources(self.jw_map[(g, ncas)], fci_info)
                self.assertEqual(receipt["qpe_resources"][ck][g], expected_qpe)

        # 4. Replay ideal tasks/evals (8q, 12q Strang 2-UCCGSD, 16q C1 singlet QNP-HEA), exact DM & CRN
        # _run_noisy_seed_task wiring (f10 cas4 + f10 cas6), and DM/trajectory noise sweeps across 8q/12q/16q.
        ucc_id_seed0 = receipt["ansatze"]["uccsd"]["active_spaces"]["cas4"]["geometries"]["f05"]["ideal"]["seeds"][0]
        rep_id_task = runner._run_ideal_seed_task(("f05", 4, "uccsd", 0, self.jw_map[("f05", 4)]))
        self.assertAlmostEqual(rep_id_task["energy_ha"], float(ucc_id_seed0["energy_ha"]), places=11)
        self.assertAlmostEqual(rep_id_task["s_squared"], float(ucc_id_seed0["s_squared"]), places=11)
        self.assertEqual(rep_id_task["converged"], ucc_id_seed0["converged"])
        self.assertEqual(rep_id_task["qwc"]["n_qwc_shots"], int(ucc_id_seed0["qwc"]["n_qwc_shots"]))

        gsd_seed0 = receipt["ansatze"]["uccgsd2"]["active_spaces"]["cas4"]["geometries"]["f05"]["ideal"]["seeds"][0]
        gsd_vqe = ansatz.SubspaceVQE(ansatz.build_uccgsd2(self.jw_map[("f05", 4)], 2), self.jw_map[("f05", 4)])
        rep_id = gsd_vqe.evaluate_ideal(gsd_seed0["theta"])
        self.assertAlmostEqual(rep_id["energy_ha"], float(gsd_seed0["energy_ha"]), places=11)
        self.assertAlmostEqual(rep_id["s_squared"], float(gsd_seed0["s_squared"]), places=11)
        rep_qwc_id = metrics.compute_qwc_shots_pure(
            gsd_vqe.full_statevector(gsd_seed0["theta"]), self.jw_map[("f05", 4)], p_ro=0.0
        )
        self.assertEqual(rep_qwc_id["n_qwc_shots"], int(gsd_seed0["qwc"]["n_qwc_shots"]))

        # Replay 12-qubit f10 cas6 2-UCCGSD ideal seed 0 (exercises 16 3-primitive Strang GDab groups).
        c6_gsd_s0 = receipt["ansatze"]["uccgsd2"]["active_spaces"]["cas6"]["geometries"]["f10"]["ideal"]["seeds"][0]
        c6_jw = self.jw_map[("f10", 6)]
        c6_gsd_vqe = ansatz.SubspaceVQE(ansatz.build_uccgsd2(c6_jw, 3), c6_jw)
        rep_c6_gsd = c6_gsd_vqe.evaluate_ideal(c6_gsd_s0["theta"])
        self.assertAlmostEqual(rep_c6_gsd["energy_ha"], float(c6_gsd_s0["energy_ha"]), places=11)
        self.assertAlmostEqual(rep_c6_gsd["s_squared"], float(c6_gsd_s0["s_squared"]), places=11)

        # Replay 16-qubit (dim=65536, 4,900-det non-Ag C1 singlet) f00 cas8 QNP-HEA ideal seed 0 + QWC shots.
        c8_qnp_s0 = receipt["ansatze"]["qnp_hea"]["active_spaces"]["cas8"]["geometries"]["f00"]["ideal"]["seeds"][0]
        c8_f00_jw = self.jw_map[("f00", 8)]
        c8_qnp_vqe = ansatz.SubspaceVQE(ansatz.build_qnp_hea(c8_f00_jw, 4), c8_f00_jw)
        rep_c8_qnp = c8_qnp_vqe.evaluate_ideal(c8_qnp_s0["theta"])
        self.assertAlmostEqual(rep_c8_qnp["energy_ha"], float(c8_qnp_s0["energy_ha"]), places=11)
        self.assertAlmostEqual(rep_c8_qnp["s_squared"], float(c8_qnp_s0["s_squared"]), places=11)
        rep_c8_qwc = metrics.compute_qwc_shots_pure(
            c8_qnp_vqe.full_statevector(c8_qnp_s0["theta"]), c8_f00_jw, p_ro=0.0
        )
        self.assertEqual(rep_c8_qwc["n_qwc_shots"], int(c8_qnp_s0["qwc"]["n_qwc_shots"]))

        # Replay exact DM evaluations on f00 cas4 (UCCSD & QNP-HEA).
        for aname_dm in ("uccsd", "qnp_hea"):
            dm_seed0 = receipt["ansatze"][aname_dm]["active_spaces"]["cas4"]["geometries"]["f00"]["primary_noisy"]["seeds"][0]
            dm_eng = noise.ExactDensityMatrixEngine(
                ansatz.build_ansatz(aname_dm, self.jw_map[("f00", 4)], 2), self.jw_map[("f00", 4)], p_ro=noise.PRIMARY_P_RO
            )
            rep_dm, rho_dm = dm_eng.evaluate_noisy(dm_seed0["theta"], p_2q=noise.PRIMARY_P2Q)
            self.assertAlmostEqual(rep_dm["energy_rem_ha"], float(dm_seed0["energy_ha"]), places=11)
            self.assertAlmostEqual(rep_dm["energy_raw_ha"], float(dm_seed0["energy_raw_ha"]), places=11)
            self.assertAlmostEqual(rep_dm["s_squared"], float(dm_seed0["s_squared"]), places=11)
            self.assertAlmostEqual(rep_dm["objective_ha"], float(dm_seed0["objective_ha"]), places=11)
            rep_qwc_dm = metrics.compute_qwc_shots_dm(rho_dm, self.jw_map[("f00", 4)], p_ro=noise.PRIMARY_P_RO)
            self.assertEqual(rep_qwc_dm["n_qwc_shots"], int(dm_seed0["qwc"]["n_qwc_shots"]))

        # End-to-end _run_noisy_seed_task replays for BOTH DM (f10 cas4 UCCSD) and CRN+CSR+QWC (f10 cas6 UCCSD).
        f10_c4_noisy0 = receipt["ansatze"]["uccsd"]["active_spaces"]["cas4"]["geometries"]["f10"]["primary_noisy"]["seeds"][0]
        rep_dm_task = runner._run_noisy_seed_task(("f10", 4, "uccsd", 0, self.jw_map[("f10", 4)]))
        self.assertEqual(rep_dm_task["engine"], "exact_density_matrix")
        self.assertEqual(rep_dm_task["converged"], f10_c4_noisy0["converged"])
        self.assertAlmostEqual(rep_dm_task["energy_ha"], float(f10_c4_noisy0["energy_ha"]), places=11)
        self.assertAlmostEqual(rep_dm_task["energy_raw_ha"], float(f10_c4_noisy0["energy_raw_ha"]), places=11)
        self.assertAlmostEqual(rep_dm_task["s_squared"], float(f10_c4_noisy0["s_squared"]), places=11)
        self.assertEqual(rep_dm_task["qwc"]["n_qwc_shots"], int(f10_c4_noisy0["qwc"]["n_qwc_shots"]))

        c6_seed0 = receipt["ansatze"]["uccsd"]["active_spaces"]["cas6"]["geometries"]["f10"]["primary_noisy"]["seeds"][0]
        try:
            rep_c6_task = runner._run_noisy_seed_task(("f10", 6, "uccsd", 0, c6_jw))
        finally:
            runner._WORKER_CSR_CACHE.clear()
        self.assertEqual(rep_c6_task["engine"], "rao_blackwell_trajectories")
        self.assertEqual(rep_c6_task["converged"], c6_seed0["converged"])
        self.assertAlmostEqual(rep_c6_task["energy_ha"], float(c6_seed0["energy_ha"]), places=11)
        self.assertAlmostEqual(rep_c6_task["energy_se_ha"], float(c6_seed0["energy_se_ha"]), places=11)
        self.assertAlmostEqual(rep_c6_task["energy_raw_ha"], float(c6_seed0["energy_raw_ha"]), places=11)
        self.assertAlmostEqual(rep_c6_task["s_squared"], float(c6_seed0["s_squared"]), places=11)
        self.assertEqual(rep_c6_task["qwc"]["n_qwc_shots"], int(c6_seed0["qwc"]["n_qwc_shots"]))
        self.assertAlmostEqual(rep_c6_task["qwc"]["n_qwc_shots_se"], float(c6_seed0["qwc"]["n_qwc_shots_se"]), places=6)

        # Replay DM (f00 cas4) and trajectory (f10 cas6 & 16-qubit f10 cas8) noise-sweep points.
        f00_ucc_geoms = receipt["ansatze"]["uccsd"]["active_spaces"]["cas4"]["geometries"]["f00"]
        best_id = min(f00_ucc_geoms["ideal"]["seeds"], key=lambda s: float(s["objective_ha"]))
        sw_item = runner._run_noise_sweep_point_task(
            ("f00", 4, "uccsd", 1, 1e-4, best_id["theta"], self.jw_map[("f00", 4)])
        )
        rec_sw = f00_ucc_geoms["noise_sweep"][1]
        self.assertAlmostEqual(sw_item["point"]["energy_rem_p_ro_1e3_ha"], float(rec_sw["energy_rem_p_ro_1e3_ha"]), places=11)
        self.assertAlmostEqual(sw_item["point"]["energy_raw_p_ro_1e3_ha"], float(rec_sw["energy_raw_p_ro_1e3_ha"]), places=11)

        f10_c6_geoms = receipt["ansatze"]["uccsd"]["active_spaces"]["cas6"]["geometries"]["f10"]
        best_id_c6 = min(f10_c6_geoms["ideal"]["seeds"], key=lambda s: float(s["objective_ha"]))
        f10_c8_geoms = receipt["ansatze"]["uccsd"]["active_spaces"]["cas8"]["geometries"]["f10"]
        best_id_c8 = min(f10_c8_geoms["ideal"]["seeds"], key=lambda s: float(s["objective_ha"]))
        try:
            sw_c6_item = runner._run_noise_sweep_point_task(
                ("f10", 6, "uccsd", 1, 1e-4, best_id_c6["theta"], c6_jw)
            )
            sw_c8_item = runner._run_noise_sweep_point_task(
                ("f10", 8, "uccsd", 1, 1e-4, best_id_c8["theta"], self.jw_map[("f10", 8)])
            )
        finally:
            runner._WORKER_CSR_CACHE.clear()
        rec_sw_c6 = f10_c6_geoms["noise_sweep"][1]
        self.assertAlmostEqual(
            sw_c6_item["point"]["energy_rem_p_ro_1e3_ha"], float(rec_sw_c6["energy_rem_p_ro_1e3_ha"]), places=11
        )
        self.assertAlmostEqual(
            sw_c6_item["point"]["energy_raw_p_ro_1e3_ha"], float(rec_sw_c6["energy_raw_p_ro_1e3_ha"]), places=11
        )
        self.assertAlmostEqual(
            sw_c6_item["point"]["energy_p_ro_0_se_ha"], float(rec_sw_c6["energy_p_ro_0_se_ha"]), places=11
        )
        rec_sw_c8 = f10_c8_geoms["noise_sweep"][1]
        self.assertEqual(sw_c8_item["point"]["n_error_trajectories"], noise.TRAJECTORY_EVAL_CAS8)
        self.assertAlmostEqual(
            sw_c8_item["point"]["energy_rem_p_ro_1e3_ha"], float(rec_sw_c8["energy_rem_p_ro_1e3_ha"]), places=11
        )
        self.assertAlmostEqual(
            sw_c8_item["point"]["energy_raw_p_ro_1e3_ha"], float(rec_sw_c8["energy_raw_p_ro_1e3_ha"]), places=11
        )
        self.assertAlmostEqual(
            sw_c8_item["point"]["energy_p_ro_0_se_ha"], float(rec_sw_c8["energy_p_ro_0_se_ha"]), places=11
        )

        # 5. Verify EXP-004.md sync: Verdict, Project decision, VQE table, noise-sweep table, QPE table, and timings.
        self.assertIn(f"- **Verdict:** {rescored['verdict']}", report_text)
        self.assertIn(f"- **Project decision:** {rescored['project_decision']}", report_text)

        def _fmt(v: float, comma: bool = False) -> str:
            if abs(v) < 0.005:
                return "0.00"
            return f"{v:+,.2f}" if comma else f"{v:+.2f}"

        sc = receipt["scoring"]["ansatze"]
        labels = {"uccsd": "UCCSD", "uccgsd2": "2-UCCGSD", "qnp_hea": "QNP-HEA"}
        for aname in ansatz.ANSATZ_NAMES:
            sym = receipt["ansatze"][aname]["target_symmetry"]
            for ck in ("cas4", "cas6", "cas8"):
                geoms_data = receipt["ansatze"][aname]["active_spaces"][ck]["geometries"]
                cx_vals = [int(geoms_data[g]["circuit_stats"]["n_2q_gates"]) for g in runner.GEOMETRIES]
                cx_str = f"{cx_vals[0]:,}" if min(cx_vals) == max(cx_vals) else f"{min(cx_vals):,}–{max(cx_vals):,}"
                sid = sc[aname]["active_spaces"][ck]["ideal"]
                sno = sc[aname]["active_spaces"][ck]["primary_noisy"]
                id_errs = " / ".join(_fmt(sid["per_geometry"][g]["mean_error_mha"]) for g in runner.GEOMETRIES)
                no_errs = " / ".join(_fmt(sno["per_geometry"][g]["mean_error_mha"], comma=True) for g in runner.GEOMETRIES)
                max_se = max(sno["per_geometry"][g]["max_energy_se_mha"] for g in runner.GEOMETRIES)
                max_s2 = max(sno["per_geometry"][g]["max_abs_s_squared"] for g in runner.GEOMETRIES)
                max_qwc = max(sno["per_geometry"][g]["max_qwc_shots"] for g in runner.GEOMETRIES)
                vqe_row = (
                    f"| `{labels[aname]}` `{ck}` | {cx_str} | {id_errs} | "
                    f"{_fmt(sid['delta_e_error_mha'])} | {'Yes' if sid['passed'] else 'No'} | "
                    f"{no_errs} | {max_se:.2f} | {max_s2:.4f} | {max_qwc:,} | "
                    f"{'Yes' if sno['passed'] else 'No'} |"
                )
                self.assertIn(vqe_row, report_text)

                ro_biases = []
                p_errs: dict[float, list[float]] = {1e-4: [], 3e-4: [], 1e-3: []}
                for g in runner.GEOMETRIES:
                    fci_g = self.tier0["geometries"][g]["active_spaces"][ck]["fci"]
                    ref_g = float(fci_g["d2h_ag_singlet_energy_ha"] if sym == "d2h_ag" else fci_g["energy_ha"])
                    sw = geoms_data[g]["noise_sweep"]
                    ro_biases.append(float(sw[0]["readout_bias_mha"]))
                    for pt in sw[1:]:
                        p_errs[float(pt["p_2q"])].append((float(pt["energy_rem_p_ro_1e3_ha"]) - ref_g) * 1000.0)
                sw_row = (
                    f"| `{labels[aname]}` `{ck}` | {min(ro_biases):+.2f} to {max(ro_biases):+.2f} | "
                    + " | ".join(
                        f"{min(p_errs[p]):+,.2f} to {max(p_errs[p]):+,.2f}" for p in (1e-4, 3e-4, 1e-3)
                    )
                    + " |"
                )
                self.assertIn(sw_row, report_text)

        # Verify all 3 analytical QPE table rows in EXP-004.md.
        def _fmt_sci(v: int) -> str:
            s = f"{v:.2e}"
            return s.replace("e+0", "e").replace("e+", "e")

        for ck, nq in (("cas4", 8), ("cas6", 12), ("cas8", 16)):
            qs = [receipt["qpe_resources"][ck][g] for g in runner.GEOMETRIES]
            ls = [int(q["num_non_identity_terms"]) for q in qs]
            l_str = str(ls[0]) if min(ls) == max(ls) else f"{min(ls)}–{max(ls)}"
            lams = [float(q["one_norm_non_identity_ha"]) for q in qs]
            ws = [int(q["walk_operator_queries"]) for q in qs]
            lqs = [int(q["logical_qubits_pauli_lcu"]) for q in qs]
            lq_str = str(lqs[0]) if min(lqs) == max(lqs) else f"{min(lqs)}–{max(lqs)}"
            tofs = [int(q["total_toffoli_pauli_lcu_upper"]) for q in qs]
            ts = [int(q["total_t_gates_pauli_lcu_upper"]) for q in qs]
            r_ag = [float(q["hf_repetition_factor_d2h_ag"]) for q in qs]
            r_c1 = [q["hf_repetition_factor_c1"] for q in qs]
            c1_vals = [float(x) for x in r_c1 if x is not None]
            c1_str = f"{min(c1_vals):.2f}–{max(c1_vals):.2f}" + (" (`f00`: zero overlap)" if None in r_c1 else "")
            qpe_row = (
                f"| `{ck}` (`f00/f05/f10`, {nq}q) | {l_str} | {min(lams):.2f}–{max(lams):.2f} | "
                f"{min(ws):,}–{max(ws):,} | {lq_str} | {_fmt_sci(min(tofs))}–{_fmt_sci(max(tofs))} | "
                f"{_fmt_sci(min(ts))}–{_fmt_sci(max(ts))} | {min(r_ag):.2f}–{max(r_ag):.2f} / {c1_str} |"
            )
            self.assertIn(qpe_row, report_text)

        # Verify operational wall-clock and CPU totals appear in EXP-004.md.
        op = receipt["operational"]
        for g in runner.GEOMETRIES:
            self.assertIn(f"{op['per_geometry_wall_time_s'][g]:,.2f} s", report_text)
            self.assertIn(f"{op['per_geometry_worker_cpu_time_s'][g]:,.2f} s", report_text)
        self.assertIn(f"{op['total_wall_time_s']:,.2f} s", report_text)
        self.assertIn(f"{op['total_cpu_time_s']:,.2f} s", report_text)


if __name__ == "__main__":
    unittest.main()
