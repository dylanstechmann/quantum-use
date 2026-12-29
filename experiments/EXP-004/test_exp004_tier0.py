#!/usr/bin/env python3
"""Verification tests for EXP-004 Tier-0 PySCF baselines and frozen [Cu2O2]2+ Hamiltonians."""

from __future__ import annotations

import os

for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # must precede NumPy/PySCF imports
    os.environ.setdefault(_env, "1")

import io
import json
import statistics
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np
from pyscf import ao2mo, fci, gto, mp, scf
from pyscf.tools import fcidump

EXP_DIR = Path(__file__).resolve().parent
HAMILTONIANS_DIR = EXP_DIR / "hamiltonians"
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import build_tier0_baseline as builder  # noqa: E402
import jw_utils  # noqa: E402

RECEIPT_PATH = EXP_DIR / "tier0_baseline.json"
REPORT_PATH = REPO_ROOT / "experiments" / "EXP-004.md"
_D2H_MOLPRO_TO_PYSCF = {molpro_id: pyscf_id for pyscf_id, molpro_id in enumerate(fcidump.ORBSYM_MAP["D2h"])}


class Exp004Tier0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.receipt_raw = RECEIPT_PATH.read_bytes()
        cls.receipt_sha256 = builder.sha256_bytes(cls.receipt_raw)
        cls.receipt = json.loads(cls.receipt_raw.decode("utf-8"))
        cls.report_text = REPORT_PATH.read_text(encoding="utf-8")

    def test_frozen_artifact_hashes_paths_irreps_and_provenance(self) -> None:
        self.assertIn(self.receipt_sha256, self.report_text)
        prov = self.receipt["provenance"]
        self.assertIs(prov["git_uncommitted_changes"], False)
        self.assertIsInstance(prov["git_commit"], str)
        self.assertIn(prov["git_commit"], self.report_text)

        for key in (
            "generated_at_utc",
            "python_version",
            "numpy_version",
            "scipy_version",
            "pyscf_version",
            "h5py_version",
            "pyscf_num_threads",
            "openblas_num_threads",
            "omp_num_threads",
        ):
            self.assertIn(key, prov)

        for key in ("rhf_conv_tol_grad", "active_ccsd_conv_tol", "active_ccsd_max_cycle", "fci_c1_max_space"):
            self.assertIn(key, self.receipt["solver_config"])

        source_hashes = prov["source_sha256"]
        for filename in ("build_tier0_baseline.py", "jw_utils.py", "requirements.txt"):
            self.assertEqual(source_hashes[filename], builder.sha256_file(EXP_DIR / filename), filename)
            self.assertIn(source_hashes[filename], self.report_text)

        expected_files: set[str] = set()
        for label, _, _ in builder.GEOMETRY_POINTS:
            g = self.receipt["geometries"][label]
            self.assertEqual(g["nao"], 62)
            self.assertEqual(g["nelectron_explicit"], 52)
            self.assertEqual(g["cu_ecp_core_electrons_per_atom"], 10)
            self.assertIn("soscf_fallbacks", g["full_basis"]["bs_uhf"])
            self.assertIn("wall_time_s", g["full_basis"]["ccsd_fc10"])
            for ncas in builder.ACTIVE_SPACES:
                cas_key = f"cas{ncas}"
                fc_name = f"cu2o2_{label}_{cas_key}.fcidump"
                jw_name = f"cu2o2_{label}_{cas_key}_jw.json"
                expected_files.update((fc_name, jw_name))

                a = g["active_spaces"][cas_key]
                art = a["artifacts"]
                self.assertEqual(art["fcidump_path"], f"hamiltonians/{fc_name}")
                self.assertEqual(art["jw_path"], f"hamiltonians/{jw_name}")

                fc_path = HAMILTONIANS_DIR / fc_name
                jw_path = HAMILTONIANS_DIR / jw_name
                self.assertFalse(fc_path.is_symlink())
                self.assertFalse(jw_path.is_symlink())
                self.assertTrue(fc_path.is_file(), f"missing {fc_path}")
                self.assertTrue(jw_path.is_file(), f"missing {jw_path}")

                self.assertEqual(art["fcidump_sha256"], builder.sha256_file(fc_path), f"{label} {cas_key} FCIDUMP")
                self.assertEqual(art["jw_sha256"], builder.sha256_file(jw_path), f"{label} {cas_key} JW")

                jw_obj = json.loads(jw_path.read_text(encoding="utf-8"))
                self.assertEqual(jw_obj["fcidump_file"], fc_name)
                self.assertEqual(jw_obj["fcidump_sha256"], art["fcidump_sha256"])
                self.assertIsInstance(jw_obj["terms"], dict)
                self.assertEqual(len(jw_obj["terms"]), jw_obj["num_pauli_terms"])

                # Verify D2h orbital irreps match across receipt, JW JSON, and FCIDUMP header.
                self.assertEqual(a["point_group"], "D2h")
                self.assertEqual(jw_obj["point_group"], "D2h")
                self.assertEqual(jw_obj["active_orbsym_molpro"], a["active_orbsym_molpro"])
                self.assertEqual(jw_obj["active_orbsym_pyscf"], a["active_orbsym_pyscf"])
                self.assertEqual(jw_obj["active_irrep_labels"], a["active_irrep_labels"])
                self.assertEqual(
                    [fcidump.ORBSYM_MAP["D2h"][i] for i in a["active_orbsym_pyscf"]],
                    a["active_orbsym_molpro"],
                )
                fc_raw = fcidump.read(str(fc_path), molpro_orbsym=False, verbose=False)
                self.assertEqual(fc_raw["ORBSYM"], a["active_orbsym_molpro"])

        on_disk = {p.name for p in HAMILTONIANS_DIR.iterdir() if p.is_file()}
        self.assertEqual(on_disk, expected_files)

    def test_jw_conversion_and_input_validation_guards(self) -> None:
        # Dense synthetic 2-orbital Hermitian system (non-zero off-diagonal h1e and symmetric eri4).
        h1e = np.array([[-1.25, 0.35], [0.35, -0.60]], dtype=np.float64)
        eri = np.zeros((2, 2, 2, 2), dtype=np.float64)
        eri[0, 0, 0, 0] = 0.72
        eri[1, 1, 1, 1] = 0.65
        eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = 0.41
        eri[0, 1, 1, 0] = eri[1, 0, 0, 1] = eri[0, 1, 0, 1] = eri[1, 0, 1, 0] = 0.14
        eri[0, 0, 0, 1] = eri[0, 0, 1, 0] = eri[0, 1, 0, 0] = eri[1, 0, 0, 0] = -0.09
        ecore = 0.55

        jw = jw_utils.spatial_integrals_to_jw(h1e, eri, ecore, tol=1e-12)
        for sector in ((1, 1), (2, 0), (1, 0)):
            h_mat, _ = jw_utils.build_fock_sector_matrix(jw, sector[0], sector[1])
            jw_evals = np.linalg.eigvalsh(h_mat.toarray())
            solver = fci.direct_spin1.FCI()
            e_fci, _ = solver.kernel(h1e, eri, 2, sector, ecore=ecore)
            self.assertAlmostEqual(float(e_fci), float(jw_evals[0]), places=11, msg=f"sector={sector}")

        # Exercise multi-word _bit_parity path for n_qubits > 16 (n_orb=31, 62 qubits).
        jw_62 = {
            "schema_version": 1,
            "encoding": "jordan-wigner",
            "spin_orbital_ordering": "blocked_alpha_then_beta",
            "n_spatial_orbitals": 31,
            "n_qubits": 62,
            "terms": {"Z0 Z16 Z32 Z61": 1.25},
        }
        mat_62, basis_62 = jw_utils.build_fock_sector_matrix(jw_62, 1, 1)
        z_mask_62 = (1 << 0) | (1 << 16) | (1 << 32) | (1 << 61)
        expected_diag = np.array(
            [1.25 * (-1.0 if (int(z) & z_mask_62).bit_count() & 1 else 1.0) for z in basis_62],
            dtype=np.float64,
        )
        self.assertTrue(np.allclose(mat_62.diagonal(), expected_diag, atol=1e-12))

        # Non-Hermitian h1e and non-finite inputs must fail closed.
        bad_h1 = np.array([[-1.0, 0.5], [0.1, -0.5]], dtype=np.float64)
        with self.assertRaises(RuntimeError):
            jw_utils.spatial_integrals_to_jw(bad_h1, eri, ecore)
        with self.assertRaises(ValueError):
            jw_utils.spatial_integrals_to_jw(h1e, eri, float("nan"))

        # Pauli string parser bounds, ASCII-only digits, and malformed-token guards.
        for bad_str in ("", " ", "I0", "Q0", "X-1", "X", "X0 Z0", "Y2 Y2", "X\u0660", "X10000000000"):
            with self.assertRaises(ValueError, msg=bad_str):
                jw_utils.sparse_str_to_masks(bad_str)
        with self.assertRaises(ValueError):
            jw_utils.sparse_str_to_masks("Z4", n_qubits=4)
        with self.assertRaises(ValueError):
            jw_utils.sparse_str_to_masks("Z0", n_qubits=True)  # type: ignore[arg-type]
        self.assertEqual(jw_utils.sparse_str_to_masks("I", n_qubits=4), (0, 0, 0))
        self.assertEqual(jw_utils.sparse_str_to_masks("X0 Y2 Z3", n_qubits=4), (0b0101, 0b1100, 1))

        # Orbital-count, combinatorial-dimension, metadata, NaN, and solve_jw_ground_state guards.
        with self.assertRaises(ValueError):
            jw_utils.fock_sector_basis(0, 0, 0)
        with self.assertRaises(ValueError):
            jw_utils.fock_sector_basis(32, 1, 1)
        with self.assertRaises(ValueError):
            jw_utils.fock_sector_basis(31, 15, 15)
        with self.assertRaises(ValueError):
            jw_utils.jw_ladder(4, 4, creation=True)
        with self.assertRaises(ValueError):
            jw_utils.mul_pauli_words((0, 1), (0, 1, 2))
        for bad_payload in (
            {**jw, "encoding": "bravyi-kitaev"},
            {**jw, "spin_orbital_ordering": "interleaved_alpha_beta"},
            {**jw, "schema_version": 2},
            {**jw, "schema_version": True},
            {**jw, "schema_version": 1.0},
            {**jw, "n_spatial_orbitals": True},
            {**jw, "terms": {"I": float("nan")}},
        ):
            with self.assertRaises(ValueError):
                jw_utils.build_fock_sector_matrix(bad_payload, 1, 1)
        with self.assertRaises(ValueError):
            jw_utils.solve_jw_ground_state(jw, 2, 0)
        with self.assertRaises(ValueError):
            jw_utils.solve_jw_ground_state(jw, 1, 1, spin_penalty=0.0)

        # Post-solve spin-contamination guard: -S^2 has triplet at -2.0 and singlet at 0.0.
        s2_2 = jw_utils.build_s2_jw(2)
        neg_s2 = {**s2_2, "terms": {k: -v for k, v in s2_2["terms"].items()}}
        with self.assertRaisesRegex(RuntimeError, "pure singlet"):
            jw_utils.solve_jw_ground_state(neg_s2, 1, 1, spin_penalty=0.5)
        pure_res = jw_utils.solve_jw_ground_state(neg_s2, 1, 1, spin_penalty=2.0)
        self.assertLess(abs(float(pure_res["singlet_s_squared"])), 1e-7)
        self.assertAlmostEqual(float(pure_res["singlet_ground_energy"]), 0.0, places=10)

    def test_s2_jordan_wigner_operator_across_spin_sectors_and_commutator(self) -> None:
        n_orb = 4
        s2_jw = jw_utils.build_s2_jw(n_orb)

        # Exact S(S+1) eigenvalues and multiplicities for M_S=0 and M_S!=0 (catches S_z sign bugs).
        expected_spectra = {
            (2, 2): {0.0: 20, 2.0: 15, 6.0: 1},
            (3, 1): {2.0: 15, 6.0: 1},
            (1, 3): {2.0: 15, 6.0: 1},
            (4, 0): {6.0: 1},
        }
        for (na, nb), mult_map in expected_spectra.items():
            s2_mat, _ = jw_utils.build_fock_sector_matrix(s2_jw, na, nb)
            s2_dense = s2_mat.toarray()
            self.assertTrue(np.allclose(s2_dense, s2_dense.T, atol=1e-12))
            evals = np.linalg.eigvalsh(s2_dense)
            counts: dict[float, int] = {k: 0 for k in mult_map}
            for val in evals:
                nearest = min(mult_map, key=lambda target: abs(val - target))
                self.assertAlmostEqual(nearest, float(val), places=10, msg=f"sector=({na},{nb})")
                counts[nearest] += 1
            self.assertEqual(counts, mult_map, f"sector=({na},{nb})")

        # Cross-check [H, S^2] = 0 and PySCF spin_square0 on the lowest 6 eigenvectors of f00 cas4.
        fc = fcidump.read(str(HAMILTONIANS_DIR / "cu2o2_f00_cas4.fcidump"), molpro_orbsym=False, verbose=False)
        solver = fci.direct_spin1.FCI()
        solver.nroots = 6
        fci_evals, fci_evecs = solver.kernel(fc["H1"], fc["H2"], n_orb, (2, 2), ecore=fc["ECORE"])
        jw_obj = json.loads((HAMILTONIANS_DIR / "cu2o2_f00_cas4_jw.json").read_text(encoding="utf-8"))
        h_mat, _ = jw_utils.build_fock_sector_matrix(jw_obj, 2, 2)
        s2_mat, _ = jw_utils.build_fock_sector_matrix(s2_jw, 2, 2)

        comm = (h_mat @ s2_mat - s2_mat @ h_mat).tocoo()
        max_comm = float(np.max(np.abs(comm.data))) if comm.nnz else 0.0
        self.assertLess(max_comm, 1e-11)

        jw_evals, jw_evecs = np.linalg.eigh(h_mat.toarray())
        for root_idx in range(6):
            self.assertAlmostEqual(float(fci_evals[root_idx]), float(jw_evals[root_idx]), places=10)
            pyscf_ss, _ = fci.spin_op.spin_square0(fci_evecs[root_idx], n_orb, (2, 2))
            jw_ss = float(jw_evecs[:, root_idx] @ (s2_mat @ jw_evecs[:, root_idx]))
            self.assertAlmostEqual(float(pyscf_ss), jw_ss, places=8)

    def test_sparse_eigsh_matches_dense_eigh_deterministically(self) -> None:
        jw_obj = json.loads((HAMILTONIANS_DIR / "cu2o2_f00_cas4_jw.json").read_text(encoding="utf-8"))
        h_mat, _ = jw_utils.build_fock_sector_matrix(jw_obj, 2, 2)
        e_dense, _ = jw_utils._lowest_eigenpair(h_mat)
        with mock.patch.object(jw_utils, "_EIGH_MAX_DIM", 8):
            e_sparse_1, v_sparse_1 = jw_utils._lowest_eigenpair(h_mat)
            e_sparse_2, v_sparse_2 = jw_utils._lowest_eigenpair(h_mat)
        self.assertAlmostEqual(e_dense, e_sparse_1, places=10)
        self.assertEqual(e_sparse_1, e_sparse_2)
        self.assertTrue(np.allclose(v_sparse_1, v_sparse_2, atol=1e-12))

    def test_all_nine_frozen_hamiltonians_reconvert_and_match_fci(self) -> None:
        for label, g in self.receipt["geometries"].items():
            e_rhf = g["full_basis"]["rhf"]["energy_ha"]
            for cas_key, a in g["active_spaces"].items():
                ncas = int(a["n_spatial_orbitals"])
                n_half = ncas // 2
                fc_path = HAMILTONIANS_DIR / f"cu2o2_{label}_{cas_key}.fcidump"
                jw_path = HAMILTONIANS_DIR / f"cu2o2_{label}_{cas_key}_jw.json"
                jw_obj = json.loads(jw_path.read_text(encoding="utf-8"))

                # Re-convert every frozen FCIDUMP (including cas8) and verify JW terms and norms.
                fc = fcidump.read(str(fc_path), molpro_orbsym=False, verbose=False)
                eri4 = ao2mo.restore(1, fc["H2"], ncas)
                rebuilt = jw_utils.spatial_integrals_to_jw(fc["H1"], eri4, float(fc["ECORE"]), tol=builder.JW_TOL)
                self.assertEqual(set(rebuilt["terms"]), set(jw_obj["terms"]), f"{label} {cas_key} JW keys")
                max_coeff_diff = max(
                    abs(rebuilt["terms"][k] - jw_obj["terms"][k]) for k in rebuilt["terms"]
                )
                self.assertLess(max_coeff_diff, 1e-12, f"{label} {cas_key} JW coeff diff")

                # Independently verify JW summary metrics (identity_coeff, lambda, total L1, max weight).
                terms = jw_obj["terms"]
                exp_id = terms.get("I", 0.0)
                exp_non_id_l1 = sum(abs(c) for pstr, c in terms.items() if pstr != "I")
                exp_total_l1 = sum(abs(c) for c in terms.values())
                exp_max_w = max((0 if pstr == "I" else len(pstr.split()) for pstr in terms), default=0)
                jw_sum = a["jw_summary"]
                self.assertEqual(jw_obj["num_pauli_terms"], len(terms))
                self.assertEqual(jw_sum["num_pauli_terms"], len(terms))
                self.assertEqual(jw_obj["max_pauli_weight"], exp_max_w)
                self.assertEqual(jw_sum["max_pauli_weight"], exp_max_w)
                self.assertAlmostEqual(jw_obj["identity_coeff"], exp_id, places=11)
                self.assertAlmostEqual(jw_sum["identity_coeff"], exp_id, places=11)
                self.assertAlmostEqual(jw_obj["one_norm_non_identity"], exp_non_id_l1, places=11)
                self.assertAlmostEqual(jw_sum["one_norm_non_identity_ha"], exp_non_id_l1, places=11)
                self.assertAlmostEqual(rebuilt["one_norm_non_identity"], exp_non_id_l1, places=11)
                self.assertAlmostEqual(jw_obj["one_norm_total"], exp_total_l1, places=11)
                self.assertAlmostEqual(jw_sum["one_norm_total_ha"], exp_total_l1, places=11)

                # Independent JW Fock-sector eigensolve.
                jw_res = jw_utils.solve_jw_ground_state(jw_obj, n_half, n_half)
                self.assertAlmostEqual(e_rhf, float(jw_res["hf_energy"]), places=9, msg=f"{label} {cas_key} HF")
                self.assertAlmostEqual(
                    a["fci"]["ms0_unconstrained_energy_ha"],
                    float(jw_res["ms0_ground_energy"]),
                    places=8,
                    msg=f"{label} {cas_key} Ms0",
                )
                self.assertAlmostEqual(
                    a["fci"]["ms0_unconstrained_s_squared"],
                    float(jw_res["ms0_s_squared"]),
                    places=6,
                    msg=f"{label} {cas_key} Ms0 S^2",
                )
                self.assertAlmostEqual(
                    jw_sum["jw_ms0_s_squared"],
                    float(jw_res["ms0_s_squared"]),
                    places=6,
                    msg=f"{label} {cas_key} receipt JW Ms0 S^2",
                )
                self.assertAlmostEqual(
                    a["fci"]["energy_ha"],
                    float(jw_res["singlet_ground_energy"]),
                    places=8,
                    msg=f"{label} {cas_key} S0",
                )
                self.assertLess(abs(float(jw_res["singlet_s_squared"])), 1e-7, msg=f"{label} {cas_key} S^2")

                # Independent PySCF C1 FCI check (M_S=0, S=0, M_S=+1 triplet) on all 9 FCIDUMPs.
                c1_ref = builder._solve_c1_fci_references(
                    fc["H1"], eri4, float(fc["ECORE"]), ncas, label, cas_key
                )
                self.assertAlmostEqual(c1_ref["e_ms0"], float(jw_res["ms0_ground_energy"]), places=8)
                self.assertAlmostEqual(c1_ref["e_s0"], float(jw_res["singlet_ground_energy"]), places=8)
                self.assertAlmostEqual(c1_ref["e_t1"], a["fci"]["triplet_energy_ha"], places=8)
                self.assertAlmostEqual(
                    (c1_ref["e_t1"] - c1_ref["e_s0"]) * builder.HARTREE_TO_MHA,
                    a["fci"]["triplet_minus_singlet_gap_mha"],
                    places=6,
                )

                # Independent symmetry-adapted D2h ^1 Ag FCI check using the FCIDUMP's own ORBSYM header.
                pyscf_orbsym = np.asarray([_D2H_MOLPRO_TO_PYSCF[m] for m in fc["ORBSYM"]], dtype=int)
                symm_solver = fci.direct_spin0_symm.FCI()
                symm_solver.conv_tol = builder.FCI_C1_CONV_TOL
                symm_solver.max_cycle = 200
                symm_solver.max_space = builder.FCI_C1_MAX_SPACE
                e_ag_el, ci_ag = symm_solver.kernel(
                    fc["H1"], eri4, ncas, (n_half, n_half), ecore=0.0, orbsym=pyscf_orbsym, wfnsym=0
                )
                self.assertTrue(symm_solver.converged, f"{label} {cas_key} D2h Ag FCI")
                e_ag_check = float(e_ag_el) + float(fc["ECORE"])
                ss_ag_check, _ = fci.spin_op.spin_square0(ci_ag, ncas, (n_half, n_half))
                self.assertLess(abs(float(ss_ag_check)), 1e-7, f"{label} {cas_key} D2h Ag S^2")
                self.assertAlmostEqual(
                    e_ag_check, a["fci"]["d2h_ag_singlet_energy_ha"], places=8, msg=f"{label} {cas_key} D2h Ag"
                )

    def test_builder_helpers_replay_and_no_overwrite_guards(self) -> None:
        # Bond lengths, molecule construction, and 10-electron Cu ECP count.
        self.assertEqual(builder.cu2o2_bond_lengths(0.0), (2.8, 2.3))
        self.assertEqual(builder.cu2o2_bond_lengths(0.5), (3.2, 1.85))
        self.assertEqual(builder.cu2o2_bond_lengths(1.0), (3.6, 1.4))
        mol = builder.build_mol(1.0, symmetry="D2h")
        self.assertEqual(mol.nao, 62)
        self.assertEqual(mol.nelectron, 52)
        self.assertEqual(mol.atom_nelec_core(0), 10)

        # Deterministic tie-broken MO sign canonicalization.
        a = np.array([[0.5, -0.5], [-0.5 - 1e-13, 0.5 + 1e-13]], dtype=np.float64)
        b = np.array([[0.5, -0.5], [-0.5 + 1e-13, 0.5 - 1e-13]], dtype=np.float64)
        ca = builder.canonicalize_mo_signs(a)
        cb = builder.canonicalize_mo_signs(b)
        self.assertTrue(np.allclose(ca, cb, atol=1e-12))
        self.assertGreater(ca[0, 0], 0.0)
        self.assertGreater(ca[0, 1], 0.0)

        # Isomerization summary recomputed directly from frozen geometries matches receipt.
        recomputed_iso = builder.compute_isomerization_summary(self.receipt["geometries"])
        self.assertEqual(recomputed_iso, self.receipt["isomerization_summary"])

        # Replay active-space HF/MP2/CCSD/CCSD(T) on f00 cas8 (non-zero triples, T1, distinct C1 vs Ag errors).
        f00_cas8 = self.receipt["geometries"]["f00"]["active_spaces"]["cas8"]
        fc8 = fcidump.read(str(HAMILTONIANS_DIR / "cu2o2_f00_cas8.fcidump"), molpro_orbsym=False, verbose=False)
        eri4_8 = ao2mo.restore(1, fc8["H2"], 8)
        act_replay = builder.run_active_space_classical_methods(
            fc8["H1"],
            eri4_8,
            float(fc8["ECORE"]),
            8,
            f00_cas8["fci"]["energy_ha"],
            f00_cas8["fci"]["d2h_ag_singlet_energy_ha"],
            label="f00",
        )
        for method in ("hf", "mp2", "ccsd", "ccsd_t"):
            self.assertAlmostEqual(
                act_replay[method]["energy_ha"],
                f00_cas8["active_classical"][method]["energy_ha"],
                places=8,
                msg=f"f00 cas8 {method} energy",
            )
            self.assertAlmostEqual(
                act_replay[method]["error_vs_fci_mha"],
                f00_cas8["active_classical"][method]["error_vs_fci_mha"],
                places=5,
                msg=f"f00 cas8 {method} C1 err",
            )
            self.assertAlmostEqual(
                act_replay[method]["error_vs_ag_fci_mha"],
                f00_cas8["active_classical"][method]["error_vs_ag_fci_mha"],
                places=5,
                msg=f"f00 cas8 {method} Ag err",
            )
        self.assertGreater(act_replay["ccsd"]["t1_diagnostic"], 0.005)
        self.assertAlmostEqual(
            act_replay["ccsd"]["t1_diagnostic"],
            f00_cas8["active_classical"]["ccsd"]["t1_diagnostic"],
            places=6,
        )
        self.assertLess(act_replay["ccsd_t"]["triples_correction_mha"], -5.0)
        self.assertAlmostEqual(
            act_replay["ccsd_t"]["triples_correction_mha"],
            f00_cas8["active_classical"]["ccsd_t"]["triples_correction_mha"],
            places=5,
        )

        # Fast BS-UHF test on stretched STO-3G H2 + real PySCF SOSCF fallback + double-failure guard.
        h2 = gto.M(atom=[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.5))], basis="sto-3g", verbose=0)
        rhf_h2 = scf.RHF(h2)
        e_rhf_h2 = float(rhf_h2.kernel())
        bs_h2 = builder.run_bs_uhf(h2, "h2_stretched", e_rhf_h2)
        self.assertTrue(bs_h2["converged"])
        self.assertTrue(bs_h2["stable"])
        self.assertLess(bs_h2["delta_vs_rhf_mha"], -100.0)
        self.assertAlmostEqual(bs_h2["s_squared"], 1.0, places=1)

        umf_short = scf.UHF(h2)
        umf_short.conv_tol = 1e-12
        umf_short.max_cycle = 1
        dm_a, dm_b = umf_short.get_init_guess(h2, key="minao")
        dm_a = dm_a.copy()
        dm_b = dm_b.copy()
        dm_a[0, 0] *= 1.3
        dm_b[0, 0] *= 0.7
        solved_umf, used_soscf = builder._converge_uhf(umf_short, (dm_a, dm_b), "h2_soscf", "initial")
        self.assertTrue(used_soscf)
        self.assertTrue(solved_umf.converged)

        fake_uhf = mock.MagicMock(converged=False, e_tot=-0.9, mo_coeff=None, mo_occ=None)
        fake_uhf.newton.return_value = mock.MagicMock(converged=False, e_tot=-0.8)
        with self.assertRaises(RuntimeError):
            builder._converge_uhf(fake_uhf, None, "mock", "initial")

        # Unknown git status must record None (not False) in collect_provenance.
        with mock.patch.object(builder.subprocess, "run", side_effect=OSError("git unavailable")):
            prov_no_git = builder.collect_provenance(None)
        self.assertIsNone(prov_no_git["git_commit"])
        self.assertIsNone(prov_no_git["git_uncommitted_changes"])

        # End-to-end f10 cas4 replay through builder.build_active_space() with deferred pending_writes,
        # _flush_verified_outputs rollback, write guards, and CLI main().
        mf = scf.RHF(mol)
        mf.conv_tol = builder.RHF_CONV_TOL
        mf.conv_tol_grad = builder.RHF_CONV_TOL_GRAD
        mf.max_cycle = 200
        e_rhf = float(mf.kernel())
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(e_rhf, self.receipt["geometries"]["f10"]["full_basis"]["rhf"]["energy_ha"], places=9)
        mymp = mp.MP2(mf)
        e_mp2_corr, _ = mymp.kernel()
        self.assertAlmostEqual(
            e_rhf + float(e_mp2_corr),
            self.receipt["geometries"]["f10"]["full_basis"]["mp2_all_explicit"]["energy_ha"],
            places=8,
        )
        noons, no_c = np.linalg.eigh(mymp.make_rdm1())
        order = np.argsort(noons)[::-1]
        noons = noons[order]
        no_mo = builder.canonicalize_mo_signs(mf.mo_coeff @ no_c[:, order])

        f10_cas4 = self.receipt["geometries"]["f10"]["active_spaces"]["cas4"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tmp_hams = tmp_path / "hamiltonians"
            pending: list[tuple[Path, bytes]] = []
            rebuilt_cas4 = builder.build_active_space(
                "f10", 1.0, mol, mf, e_rhf, no_mo, noons, 4, tmp_hams, tmp_path, pending_writes=pending
            )
            # Nothing written before flush when pending_writes is supplied.
            self.assertFalse(tmp_hams.exists())
            self.assertEqual(len(pending), 2)
            self.assertAlmostEqual(
                rebuilt_cas4["fci"]["d2h_ag_singlet_energy_ha"],
                f10_cas4["fci"]["d2h_ag_singlet_energy_ha"],
                places=9,
            )
            self.assertEqual(rebuilt_cas4["active_orbsym_molpro"], f10_cas4["active_orbsym_molpro"])
            self.assertEqual(rebuilt_cas4["active_orbsym_pyscf"], f10_cas4["active_orbsym_pyscf"])

            # Flush rollback on fresh directory: failing receipt write must unlink Hamiltonian files and rmdir.
            existing_receipt = tmp_path / "existing.json"
            existing_receipt.write_text('{"keep": true}\n', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                builder._flush_verified_outputs(tmp_hams, pending, existing_receipt, b"{}\n")
            self.assertFalse(tmp_hams.exists())
            self.assertEqual(existing_receipt.read_text(encoding="utf-8"), '{"keep": true}\n')

            # Flush rollback on pre-existing empty directory: must unlink written files but keep empty dir.
            pre_empty = tmp_path / "pre_empty"
            pre_empty.mkdir()
            pre_pending = [(pre_empty / p.name, data) for p, data in pending]
            with self.assertRaises(FileExistsError):
                builder._flush_verified_outputs(pre_empty, pre_pending, existing_receipt, b"{}\n")
            self.assertTrue(pre_empty.is_dir())
            self.assertEqual(list(pre_empty.iterdir()), [])

            # Successful flush creates hamiltonians_dir, both Hamiltonian files, and receipt.
            new_receipt = tmp_path / "tier0.json"
            digest = builder._flush_verified_outputs(tmp_hams, pending, new_receipt, b'{"ok": true}\n')
            self.assertEqual(digest, builder.sha256_file(new_receipt))
            emitted_fc = tmp_hams / "cu2o2_f10_cas4.fcidump"
            emitted_jw = tmp_hams / "cu2o2_f10_cas4_jw.json"
            self.assertTrue(emitted_fc.is_file())
            self.assertTrue(emitted_jw.is_file())
            self.assertNotIn(b"\r\n", emitted_fc.read_bytes())
            fc_emitted = fcidump.read(str(emitted_fc), molpro_orbsym=False, verbose=False)
            self.assertEqual(fc_emitted["ORBSYM"], f10_cas4["active_orbsym_molpro"])

            # Mid-write failure in write_new_bytes must unlink the newly created partial file.
            partial_path = tmp_path / "partial.json"

            class _FailingWriter:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def write(self, _data):
                    raise OSError("simulated ENOSPC")

            orig_open = Path.open

            def _failing_open(self_path, mode="r", *args, **kwargs):
                if self_path == partial_path and mode == "xb":
                    orig_open(self_path, "xb").close()
                    return _FailingWriter()
                return orig_open(self_path, mode, *args, **kwargs)

            with mock.patch.object(Path, "open", _failing_open):
                with self.assertRaisesRegex(OSError, "simulated ENOSPC"):
                    builder.write_new_bytes(partial_path, b"data")
            self.assertFalse(partial_path.exists())

            # Overwrite guard on existing file (FileExistsError), non-empty directory, and nested receipt.
            with self.assertRaises(FileExistsError):
                builder.write_new_bytes(emitted_jw, b"{}\n")
            with self.assertRaisesRegex(ValueError, "non-empty"):
                builder.validate_output_targets(tmp_hams, tmp_path / "new.json")
            with self.assertRaisesRegex(ValueError, "outside hamiltonians directory"):
                builder.validate_output_targets(pre_empty, pre_empty / "inside.json")

            # CLI main() must exit 2 and leave existing receipt untouched.
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                builder.main(["--hamiltonians-dir", str(tmp_path / "fresh_hams"), "--receipt", str(existing_receipt)])
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(existing_receipt.read_text(encoding="utf-8"), '{"keep": true}\n')

            # Parent traversal ('..') rejection using an existing parent directory.
            with self.assertRaisesRegex(ValueError, "parent-traversal"):
                builder.validate_output_targets(tmp_hams / ".." / "escaped_hams", tmp_path / "out.json")

            # Windows-safe dangling-receipt symlink & symlinked empty hamiltonians_dir rejection.
            link_receipt = tmp_path / "dangling_link.json"
            link_dir = tmp_path / "link_hams"
            try:
                link_receipt.symlink_to(tmp_path / "does_not_exist.json")
                link_dir.symlink_to(pre_empty)
            except OSError:
                with mock.patch.object(Path, "is_symlink", lambda p: p in (link_receipt, link_dir)):
                    with self.assertRaisesRegex(ValueError, "symbolic link"):
                        builder.validate_output_targets(tmp_path / "hams_new", link_receipt)
                    with self.assertRaisesRegex(ValueError, "symbolic link"):
                        builder.validate_output_targets(link_dir, tmp_path / "fresh_receipt.json")
                    with self.assertRaisesRegex(OSError, "symbolic link"):
                        builder.write_new_bytes(link_receipt, b"{}\n")
            else:
                with self.assertRaisesRegex(ValueError, "symbolic link"):
                    builder.validate_output_targets(tmp_path / "hams_new", link_receipt)
                with self.assertRaisesRegex(ValueError, "symbolic link"):
                    builder.validate_output_targets(link_dir, tmp_path / "fresh_receipt.json")
                with self.assertRaisesRegex(OSError, "symbolic link"):
                    builder.write_new_bytes(link_receipt, b"{}\n")

    def test_report_numbers_match_frozen_tier0_receipt(self) -> None:
        iso = self.receipt["isomerization_summary"]
        for expected_fragment in (
            f"RHF = {iso['full_basis']['rhf']['delta_e_mha']:+.2f} mHa",
            f"BS-UHF = {iso['full_basis']['bs_uhf']['delta_e_mha']:+.2f} mHa",
            f"MP2 = {iso['full_basis']['mp2_all_explicit']['delta_e_mha']:+.2f} mHa",
            f"fc-CCSD = {iso['full_basis']['ccsd_fc10']['delta_e_mha']:+.2f} mHa",
            f"fc-CCSD(T) = {iso['full_basis']['ccsd_t_fc10']['delta_e_mha']:+.2f} mHa",
            f"(`{iso['full_basis']['ccsd_t_fc10']['delta_e_kcal_mol']:+.2f} kcal/mol`)",
            f"{iso['active_spaces']['cas4']['fci']['delta_e_mha']:+.2f} mHa",
            f"{iso['active_spaces']['cas6']['fci']['delta_e_mha']:+.2f} mHa",
            f"{iso['active_spaces']['cas8']['fci']['delta_e_mha']:+.2f} mHa",
            f"{iso['active_spaces']['cas8']['fci_d2h_ag']['delta_e_mha']:+.2f} mHa",
        ):
            self.assertIn(expected_fragment, self.report_text)

        # Verify ranges and active-space reference values directly against receipt.
        geoms = self.receipt["geometries"]
        bs_s2 = [geoms[lbl]["full_basis"]["bs_uhf"]["s_squared"] for lbl in ("f00", "f05", "f10")]
        t1_vals = [geoms[lbl]["full_basis"]["ccsd_fc10"]["t1_diagnostic"] for lbl in ("f00", "f05", "f10")]
        cc_times = [geoms[lbl]["full_basis"]["ccsd_t_fc10"]["wall_time_s"] for lbl in ("f00", "f05", "f10")]
        ag_c0 = [
            geoms[lbl]["active_spaces"][f"cas{n}"]["fci"]["d2h_ag_max_det_weight_sq"]
            for lbl in ("f00", "f05", "f10")
            for n in builder.ACTIVE_SPACES
        ]
        c1_c0 = [
            geoms[lbl]["active_spaces"][f"cas{n}"]["fci"]["max_det_weight_sq"]
            for lbl in ("f00", "f05", "f10")
            for n in builder.ACTIVE_SPACES
        ]
        self.assertIn(f"BS-UHF <S^2> = {min(bs_s2):.2f}–{max(bs_s2):.2f}", self.report_text)
        self.assertIn(f"T1 = {min(t1_vals):.3f}–{max(t1_vals):.3f}", self.report_text)
        self.assertIn(f"{min(cc_times):.2f}–{max(cc_times):.2f} s", self.report_text)
        self.assertIn(f"{min(ag_c0):.2f}–{max(ag_c0):.2f}", self.report_text)
        self.assertIn(f"{min(c1_c0):.2f}–{max(c1_c0):.2f}", self.report_text)

        for ncas in builder.ACTIVE_SPACES:
            cas_key = f"cas{ncas}"
            cas_times = [geoms[lbl]["active_spaces"][cas_key]["fci"]["casci_wall_time_s"] for lbl in ("f00", "f05", "f10")]
            lams = [geoms[lbl]["active_spaces"][cas_key]["jw_summary"]["one_norm_non_identity_ha"] for lbl in ("f00", "f05", "f10")]
            med_t = statistics.median(cas_times)
            self.assertIn(f"{min(cas_times):.3f}–{max(cas_times):.3f} s", self.report_text)
            self.assertIn(f"median `{med_t:.3f} s`", self.report_text)
            self.assertIn(f"{min(lams):.2f}–{max(lams):.2f} Ha", self.report_text)

            for lbl in ("f00", "f05", "f10"):
                a = geoms[lbl]["active_spaces"][cas_key]
                f = a["fci"]
                cc = a["active_classical"]["ccsd_t"]
                jw = a["jw_summary"]
                expected_row = (
                    f"| `{lbl} {cas_key}` ({a['n_qubits']}q) | "
                    f"{f['energy_ha']:.6f} | {f['d2h_ag_singlet_energy_ha']:.6f} | "
                    f"{f['triplet_minus_singlet_gap_mha']:+.2f} | "
                    f"{cc['error_vs_fci_mha']:+.2f} / {cc['error_vs_ag_fci_mha']:+.2f} | "
                    f"{f['casci_wall_time_s']:.3f} | {jw['num_pauli_terms']} | "
                    f"{jw['one_norm_non_identity_ha']:.2f} |"
                )
                self.assertIn(expected_row, self.report_text)

        f00_cas8 = geoms["f00"]["active_spaces"]["cas8"]["fci"]
        self.assertIn(f"{f00_cas8['ms0_unconstrained_energy_ha']:.6f} Ha", self.report_text)
        self.assertIn(f"{f00_cas8['energy_ha']:.6f} Ha", self.report_text)
        self.assertIn(f"{f00_cas8['d2h_ag_singlet_energy_ha']:.6f} Ha", self.report_text)


if __name__ == "__main__":
    unittest.main()
