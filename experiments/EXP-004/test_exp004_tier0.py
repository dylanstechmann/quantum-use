#!/usr/bin/env python3
"""Verification tests for EXP-004 Tier-0 PySCF baselines and frozen [Cu2O2]2+ Hamiltonians."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from pyscf import fci
from pyscf.tools import fcidump

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import jw_utils  # noqa: E402

RECEIPT_PATH = EXP_DIR / "tier0_baseline.json"
REPORT_PATH = REPO_ROOT / "experiments" / "EXP-004.md"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Exp004Tier0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.receipt_raw = RECEIPT_PATH.read_bytes()
        cls.receipt_sha256 = hashlib.sha256(cls.receipt_raw).hexdigest()
        cls.receipt = json.loads(cls.receipt_raw.decode("utf-8"))
        cls.report_text = REPORT_PATH.read_text(encoding="utf-8")

    def test_frozen_artifact_hashes_match_receipt_and_report(self) -> None:
        self.assertIn(self.receipt_sha256, self.report_text)
        self.assertEqual(
            self.receipt["script_sha256"],
            sha256_file(EXP_DIR / "build_tier0_baseline.py"),
        )
        self.assertIn(self.receipt["script_sha256"], self.report_text)
        self.assertEqual(
            self.receipt["jw_utils_sha256"],
            sha256_file(EXP_DIR / "jw_utils.py"),
        )
        self.assertIn(self.receipt["jw_utils_sha256"], self.report_text)

        seen_files = 0
        for label, g in self.receipt["geometries"].items():
            for cas_key, a in g["active_spaces"].items():
                art = a["artifacts"]
                fc_path = REPO_ROOT / art["fcidump_path"]
                jw_path = REPO_ROOT / art["jw_path"]
                self.assertTrue(fc_path.is_file(), f"missing {fc_path}")
                self.assertTrue(jw_path.is_file(), f"missing {jw_path}")
                self.assertEqual(art["fcidump_sha256"], sha256_file(fc_path), f"{label} {cas_key} FCIDUMP")
                self.assertEqual(art["jw_sha256"], sha256_file(jw_path), f"{label} {cas_key} JW")
                jw_obj = json.loads(jw_path.read_text(encoding="utf-8"))
                self.assertEqual(art["fcidump_sha256"], jw_obj["fcidump_sha256"])
                seen_files += 2
        self.assertEqual(18, seen_files)

    def test_s2_jordan_wigner_operator_matches_pyscf_spin_square(self) -> None:
        n_orb = 4
        n_alpha = 2
        n_beta = 2
        s2_mat, basis = jw_utils.build_fock_sector_matrix(jw_utils.build_s2_jw(n_orb), n_alpha, n_beta)
        s2_dense = s2_mat.toarray()
        self.assertTrue(np.allclose(s2_dense, s2_dense.T, atol=1e-12))

        evals = np.linalg.eigvalsh(s2_dense)
        # In (2a, 2b) over 4 orbitals, possible S are 0 (S^2=0), 1 (S^2=2), 2 (S^2=6).
        for val in evals:
            nearest = min((0.0, 2.0, 6.0), key=lambda target: abs(val - target))
            self.assertAlmostEqual(nearest, float(val), places=10)

        # Cross-check against PySCF spin_square0 on every eigenvector of a frozen CAS(4e,4o) FCIDUMP.
        fc = fcidump.read(str(EXP_DIR / "hamiltonians" / "cu2o2_f00_cas4.fcidump"))
        solver = fci.direct_spin1.FCI()
        solver.nroots = 6
        fci_evals, fci_evecs = solver.kernel(fc["H1"], fc["H2"], n_orb, (n_alpha, n_beta), ecore=fc["ECORE"])
        jw_obj = json.loads((EXP_DIR / "hamiltonians" / "cu2o2_f00_cas4_jw.json").read_text(encoding="utf-8"))
        h_mat, _ = jw_utils.build_fock_sector_matrix(jw_obj, n_alpha, n_beta)
        jw_evals, jw_evecs = np.linalg.eigh(h_mat.toarray())

        for root_idx in range(6):
            self.assertAlmostEqual(float(fci_evals[root_idx]), float(jw_evals[root_idx]), places=10)
            pyscf_ss, _ = fci.spin_op.spin_square0(fci_evecs[root_idx], n_orb, (n_alpha, n_beta))
            jw_ss = float(jw_evecs[:, root_idx] @ (s2_mat @ jw_evecs[:, root_idx]))
            self.assertAlmostEqual(float(pyscf_ss), jw_ss, places=8)

    def test_all_frozen_jw_hamiltonians_match_fcidump_fci_and_receipt(self) -> None:
        for label, g in self.receipt["geometries"].items():
            e_rhf = g["full_basis"]["rhf"]["energy_ha"]
            for cas_key, a in g["active_spaces"].items():
                ncas = int(a["n_spatial_orbitals"])
                n_half = ncas // 2
                jw_path = REPO_ROOT / a["artifacts"]["jw_path"]
                fc_path = REPO_ROOT / a["artifacts"]["fcidump_path"]
                jw_obj = json.loads(jw_path.read_text(encoding="utf-8"))

                # Independent JW Fock-sector eigensolve
                jw_res = jw_utils.solve_jw_ground_state(jw_obj, n_half, n_half)
                self.assertAlmostEqual(e_rhf, jw_res["hf_energy"], places=9, msg=f"{label} {cas_key} HF")
                self.assertAlmostEqual(
                    a["fci"]["ms0_unconstrained_energy_ha"],
                    jw_res["ms0_ground_energy"],
                    places=8,
                    msg=f"{label} {cas_key} Ms0",
                )
                self.assertAlmostEqual(
                    a["fci"]["energy_ha"],
                    jw_res["singlet_ground_energy"],
                    places=8,
                    msg=f"{label} {cas_key} S0",
                )
                self.assertLess(abs(jw_res["singlet_s_squared"]), 1e-7, msg=f"{label} {cas_key} S^2")

                # Independent PySCF FCIDUMP FCI check on cas4 and cas6 (fast, < 0.2s total)
                if ncas <= 6:
                    fc = fcidump.read(str(fc_path))
                    solver = fci.direct_spin1.FCI()
                    solver.conv_tol = 1e-13
                    solver.nroots = 4
                    evals, _ = solver.kernel(fc["H1"], fc["H2"], ncas, (n_half, n_half), ecore=fc["ECORE"])
                    self.assertAlmostEqual(
                        float(evals[0]),
                        jw_res["ms0_ground_energy"],
                        places=9,
                        msg=f"{label} {cas_key} FCIDUMP vs JW",
                    )

    def test_report_numbers_match_frozen_tier0_receipt(self) -> None:
        iso = self.receipt["isomerization_summary"]
        for expected_fragment in (
            f"RHF = {iso['full_basis']['rhf']['delta_e_mha']:+.2f} mHa",
            f"BS-UHF = {iso['full_basis']['bs_uhf']['delta_e_mha']:+.2f} mHa",
            f"MP2 = {iso['full_basis']['mp2_all_explicit']['delta_e_mha']:+.2f} mHa",
            f"fc-CCSD = {iso['full_basis']['ccsd_fc10']['delta_e_mha']:+.2f} mHa",
            f"fc-CCSD(T) = {iso['full_basis']['ccsd_t_fc10']['delta_e_mha']:+.2f} mHa",
            f"{iso['active_spaces']['cas4']['fci']['delta_e_mha']:+.2f} mHa",
            f"{iso['active_spaces']['cas6']['fci']['delta_e_mha']:+.2f} mHa",
            f"{iso['active_spaces']['cas8']['fci']['delta_e_mha']:+.2f} mHa",
        ):
            self.assertIn(expected_fragment, self.report_text)

        # Verify key f00 cas8 spin/symmetry crossing disclosure matches receipt values.
        f00_cas8 = self.receipt["geometries"]["f00"]["active_spaces"]["cas8"]["fci"]
        self.assertIn(f"{f00_cas8['ms0_unconstrained_energy_ha']:.6f} Ha", self.report_text)
        self.assertIn(f"{f00_cas8['energy_ha']:.6f} Ha", self.report_text)
        self.assertIn(f"{f00_cas8['d2h_ag_singlet_energy_ha']:.6f} Ha", self.report_text)


if __name__ == "__main__":
    unittest.main()
