#!/usr/bin/env python3
"""Build Tier-0 PySCF classical baselines and freeze [Cu2O2]^2+ active-space Hamiltonians for EXP-004.

Geometry path: Cramer et al. (J. Chem. Theory Comput. 2006, 2, 1397-1405) / Yanai et al.
(J. Chem. Phys. 2010, 132, 024105) bare D2h [Cu2O2]^2+ bis-mu-oxo (f=0.0) to
side-on mu-eta^2:eta^2-peroxo (f=1.0) isomerization coordinate:
  R(Cu-Cu) = 2.8 + 0.8 * f  Angstrom
  R(O-O)   = 2.3 - 0.9 * f  Angstrom

Basis / ECP: LANL2DZ (18-electron ECP on Cu, all-electron D95V on O; 62 AOs, 52 explicit electrons).
Active spaces: MP2 natural orbitals with (4e,4o)=8q, (6e,6o)=12q, and (8e,8o)=16q.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyscf
import scipy
from pyscf import ao2mo, cc, fci, gto, mcscf, mp, scf
from pyscf.tools import fcidump

EXP_DIR = Path(__file__).resolve().parent
HAMILTONIANS_DIR = EXP_DIR / "hamiltonians"
RECEIPT_PATH = EXP_DIR / "tier0_baseline.json"

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from jw_utils import estimate_qpe_resources, solve_jw_ground_state, spatial_integrals_to_jw  # noqa: E402

GEOMETRY_POINTS: tuple[tuple[str, float, str], ...] = (
    ("f00", 0.0, "bis-mu-oxo (f = 0.0)"),
    ("f05", 0.5, "isomerization midpoint (f = 0.5)"),
    ("f10", 1.0, "side-on mu-eta2:eta2-peroxo (f = 1.0)"),
)
ACTIVE_SPACES: tuple[int, ...] = (4, 6, 8)
FROZEN_CORE_ORBITALS = 10  # Cu 3s/3p (4 per Cu = 8) + O 1s (1 per O = 2)
HARTREE_TO_KCAL = 627.5094740631
HARTREE_TO_MHA = 1000.0


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_canonical_json(path: Path, payload: dict[str, Any]) -> str:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def cu2o2_atoms(f_val: float) -> list[list[Any]]:
    r_cucu = round(2.8 + 0.8 * f_val, 6)
    r_oo = round(2.3 - 0.9 * f_val, 6)
    return [
        ["Cu", [0.0, 0.0, round(+r_cucu / 2.0, 6)]],
        ["Cu", [0.0, 0.0, round(-r_cucu / 2.0, 6)]],
        ["O", [0.0, round(+r_oo / 2.0, 6), 0.0]],
        ["O", [0.0, round(-r_oo / 2.0, 6), 0.0]],
    ]


def build_mol(f_val: float, symmetry: str | bool = "D2h") -> gto.Mole:
    atoms = [(sym, tuple(coords)) for sym, coords in cu2o2_atoms(f_val)]
    return gto.M(
        atom=atoms,
        basis="lanl2dz",
        ecp={"Cu": "lanl2dz"},
        charge=2,
        spin=0,
        symmetry=symmetry,
        verbose=0,
    )


def canonicalize_mo_signs(mo_coeff: np.ndarray) -> np.ndarray:
    """Fix arbitrary +/- orbital column signs by making the largest-magnitude element positive."""
    out = mo_coeff.copy()
    for col in range(out.shape[1]):
        idx = int(np.argmax(np.abs(out[:, col])))
        if out[idx, col] < 0.0:
            out[:, col] *= -1.0
    return out


def cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def run_active_space_classical_methods(
    h1e: np.ndarray,
    eri4: np.ndarray,
    ecore: float,
    ncas: int,
    e_fci: float,
) -> dict[str, Any]:
    """Run exact same-Hamiltonian RHF, MP2, CCSD, and CCSD(T) inside the frozen active space."""
    m_act = gto.M(verbose=0)
    m_act.nelectron = ncas
    m_act.spin = 0
    m_act.incore_anyway = True

    t0 = time.perf_counter()
    c0 = time.process_time()
    mf_act = scf.RHF(m_act)
    mf_act.get_hcore = lambda *args, _h=h1e: _h
    mf_act.get_ovlp = lambda *args, _n=ncas: np.eye(_n)
    mf_act._eri = ao2mo.restore(8, eri4, ncas)
    mf_act.energy_nuc = lambda *args, _e=ecore: _e
    mf_act.conv_tol = 1e-11
    mf_act.max_cycle = 200
    e_hf = float(mf_act.kernel(dm0=np.diag([2.0] * (ncas // 2) + [0.0] * (ncas // 2))))
    t_hf = time.perf_counter() - t0
    cpu_hf = time.process_time() - c0

    t1 = time.perf_counter()
    c1 = time.process_time()
    mp_act = mp.MP2(mf_act)
    mp_act.kernel()
    e_mp2 = float(mp_act.e_tot)
    t_mp2 = time.perf_counter() - t1
    cpu_mp2 = time.process_time() - c1

    t2 = time.perf_counter()
    c2 = time.process_time()
    cc_act = cc.CCSD(mf_act)
    cc_act.conv_tol = 1e-10
    cc_act.max_cycle = 250
    cc_act.kernel()
    e_ccsd = float(cc_act.e_tot)
    t1_diag = float(cc_act.get_t1_diagnostic())
    e_t = float(cc_act.ccsd_t())
    e_ccsdt = e_ccsd + e_t
    t_cc = time.perf_counter() - t2
    cpu_cc = time.process_time() - c2

    return {
        "hf": {
            "energy_ha": e_hf,
            "error_vs_fci_mha": (e_hf - e_fci) * HARTREE_TO_MHA,
            "converged": bool(mf_act.converged),
            "wall_time_s": t_hf,
            "cpu_time_s": cpu_hf,
        },
        "mp2": {
            "energy_ha": e_mp2,
            "error_vs_fci_mha": (e_mp2 - e_fci) * HARTREE_TO_MHA,
            "wall_time_s": t_mp2,
            "cpu_time_s": cpu_mp2,
        },
        "ccsd": {
            "energy_ha": e_ccsd,
            "error_vs_fci_mha": (e_ccsd - e_fci) * HARTREE_TO_MHA,
            "converged": bool(cc_act.converged),
            "t1_diagnostic": t1_diag,
        },
        "ccsd_t": {
            "energy_ha": e_ccsdt,
            "error_vs_fci_mha": (e_ccsdt - e_fci) * HARTREE_TO_MHA,
            "triples_correction_mha": e_t * HARTREE_TO_MHA,
            "wall_time_s": t_cc,
            "cpu_time_s": cpu_cc,
        },
    }


def run_geometry(
    label: str,
    f_val: float,
    description: str,
    hamiltonians_dir: Path,
) -> dict[str, Any]:
    mol = build_mol(f_val, symmetry="D2h")
    nocc = mol.nelectron // 2

    # 1. Full-basis RHF
    t0 = time.perf_counter()
    c0 = time.process_time()
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 200
    e_rhf = float(mf.kernel())
    t_rhf = time.perf_counter() - t0
    cpu_rhf = time.process_time() - c0
    if not mf.converged:
        raise RuntimeError(f"RHF failed to converge at {label}")

    # 2. Broken-symmetry UHF (symmetry disabled so spin-symmetry breaking can occur)
    mol_nosym = build_mol(f_val, symmetry=False)
    t_u0 = time.perf_counter()
    c_u0 = time.process_time()
    umf = scf.UHF(mol_nosym)
    umf.conv_tol = 1e-10
    umf.max_cycle = 200
    umf.kernel()
    mo1, _, stable, _ = umf.stability(internal=True, external=False, return_status=True)
    for _ in range(5):
        if stable:
            break
        dm1 = umf.make_rdm1(mo1, umf.mo_occ)
        umf.kernel(dm1)
        mo1, _, stable, _ = umf.stability(internal=True, external=False, return_status=True)
    t_uhf = time.perf_counter() - t_u0
    cpu_uhf = time.process_time() - c_u0
    s_squared, spin_mult = umf.spin_square()

    # 3. Full-basis MP2 (all explicit electrons, used to construct canonical MP2 natural orbitals)
    t_m0 = time.perf_counter()
    c_m0 = time.process_time()
    mymp = mp.MP2(mf)
    e_mp2_corr, _ = mymp.kernel()
    e_mp2 = float(e_rhf + e_mp2_corr)
    rdm1 = mymp.make_rdm1()
    noons, no_c = np.linalg.eigh(rdm1)
    order = np.argsort(noons)[::-1]
    noons = noons[order]
    no_mo = canonicalize_mo_signs(mf.mo_coeff @ no_c[:, order])
    t_mp2 = time.perf_counter() - t_m0
    cpu_mp2 = time.process_time() - c_m0

    # 4. Full-basis frozen-core CCSD and CCSD(T) (10 core orbitals frozen: Cu 3s/3p + O 1s)
    t_c0 = time.perf_counter()
    c_c0 = time.process_time()
    mycc_fc = cc.CCSD(mf, frozen=FROZEN_CORE_ORBITALS)
    mycc_fc.conv_tol = 1e-9
    mycc_fc.max_cycle = 200
    mycc_fc.kernel()
    if not mycc_fc.converged:
        raise RuntimeError(f"Frozen-core CCSD failed to converge at {label}")
    e_ccsd_fc = float(mycc_fc.e_tot)
    t1_fc = float(mycc_fc.get_t1_diagnostic())
    e_t_fc = float(mycc_fc.ccsd_t())
    e_ccsdt_fc = e_ccsd_fc + e_t_fc
    t_cc_fc = time.perf_counter() - t_c0
    cpu_cc_fc = time.process_time() - c_c0

    # 5. Active-space CASCI(ncas, ncas) on canonical MP2 natural orbitals + freeze FCIDUMP & JW JSON
    active_spaces: dict[str, Any] = {}
    for ncas in ACTIVE_SPACES:
        cas_key = f"cas{ncas}"
        t_cas0 = time.perf_counter()
        c_cas0 = time.process_time()
        mc = mcscf.CASCI(mf, ncas, ncas)
        mc.fcisolver.conv_tol = 1e-11
        e_fci = float(mc.kernel(no_mo)[0])
        h1e, ecore = mc.get_h1eff(no_mo)
        eri_packed = mc.get_h2eff(no_mo)
        eri4 = ao2mo.restore(1, eri_packed, ncas)
        t_cas = time.perf_counter() - t_cas0
        cpu_cas = time.process_time() - c_cas0

        # Zero tiny numerical noise (< 1e-12) before freezing for clean canonical FCIDUMP & JW files.
        h1e_clean = np.where(np.abs(h1e) > 1e-12, h1e, 0.0)
        eri4_clean = np.where(np.abs(eri4) > 1e-12, eri4, 0.0)
        ecore_f = float(ecore)

        # Write canonical FCIDUMP
        fcidump_path = hamiltonians_dir / f"cu2o2_{label}_{cas_key}.fcidump"
        fcidump.from_integrals(
            str(fcidump_path),
            h1e_clean,
            eri4_clean,
            ncas,
            ncas,
            nuc=ecore_f,
            ms=0,
            tol=1e-12,
        )
        # Ensure LF-only line endings on FCIDUMP
        fcidump_raw = fcidump_path.read_bytes().replace(b"\r\n", b"\n")
        fcidump_path.write_bytes(fcidump_raw)
        fcidump_sha256 = sha256_bytes(fcidump_raw)

        # Build & freeze Jordan-Wigner qubit Hamiltonian
        jw_ham = spatial_integrals_to_jw(h1e_clean, eri4_clean, ecore_f, tol=1e-12)
        jw_payload = {
            "schema_version": 1,
            "experiment_id": "EXP-004",
            "geometry_label": label,
            "f_coordinate": f_val,
            "active_space": f"CAS({ncas}e,{ncas}o)",
            "fcidump_file": f"experiments/EXP-004/hamiltonians/{fcidump_path.name}",
            "fcidump_sha256": fcidump_sha256,
            **jw_ham,
        }
        jw_path = hamiltonians_dir / f"cu2o2_{label}_{cas_key}_jw.json"
        jw_sha256 = write_canonical_json(jw_path, jw_payload)

        # Independently compute exact C1 FCI references directly from the clean active-space integrals:
        #   1) unconstrained M_S=0 ground state (any spin S, any spatial symmetry)
        #   2) lowest C1 singlet (S=0, any spatial symmetry) via spin-shifted FCI
        #   3) D2h Ag singlet from PySCF CASCI above (e_fci)
        t_c1_0 = time.perf_counter()
        c_c1_0 = time.process_time()
        fci_ms0 = fci.direct_spin1.FCI()
        fci_ms0.conv_tol = 1e-13
        fci_ms0.max_cycle = 200
        fci_ms0.nroots = 8
        evals_ms0, evecs_ms0 = fci_ms0.kernel(h1e_clean, eri4_clean, ncas, (ncas // 2, ncas // 2), ecore=ecore_f)
        e_fci_ms0, ci_ms0 = float(evals_ms0[0]), evecs_ms0[0]
        ss_fci_ms0, _ = fci.spin_op.spin_square0(ci_ms0, ncas, (ncas // 2, ncas // 2))

        fci_s0 = fci.addons.fix_spin_(fci.direct_spin1.FCI(), shift=2.0, ss=0.0)
        fci_s0.conv_tol = 1e-13
        fci_s0.max_cycle = 200
        fci_s0.nroots = 8
        evals_s0, evecs_s0 = fci_s0.kernel(h1e_clean, eri4_clean, ncas, (ncas // 2, ncas // 2), ecore=ecore_f)
        e_fci_s0, ci_s0 = float(evals_s0[0]), evecs_s0[0]
        ss_fci_s0, _ = fci.spin_op.spin_square0(ci_s0, ncas, (ncas // 2, ncas // 2))
        t_fci_c1 = time.perf_counter() - t_c1_0
        cpu_fci_c1 = time.process_time() - c_c1_0

        # Independently verify exact ground-state (both M_S=0 and S=0 singlet) & HF energy of the frozen JW Hamiltonian
        jw_check = solve_jw_ground_state(jw_payload, ncas // 2, ncas // 2)
        if abs(jw_check["ms0_ground_energy"] - float(e_fci_ms0)) > 1e-8:
            raise AssertionError(
                f"JW M_S=0 ground-state mismatch at {label} {cas_key}: "
                f"jw={jw_check['ms0_ground_energy']:.12f} vs fci_ms0={float(e_fci_ms0):.12f}"
            )
        if abs(jw_check["singlet_ground_energy"] - float(e_fci_s0)) > 1e-8:
            raise AssertionError(
                f"JW singlet ground-state mismatch at {label} {cas_key}: "
                f"jw={jw_check['singlet_ground_energy']:.12f} vs fci_s0={float(e_fci_s0):.12f}"
            )
        if abs(jw_check["singlet_s_squared"]) > 1e-7:
            raise AssertionError(
                f"JW singlet spin contamination at {label} {cas_key}: <S^2>={jw_check['singlet_s_squared']:.3e}"
            )
        if abs(jw_check["hf_energy"] - e_rhf) > 1e-9:
            raise AssertionError(
                f"JW HF mismatch at {label} {cas_key}: "
                f"jw_hf={jw_check['hf_energy']:.12f} vs rhf={e_rhf:.12f}"
            )

        act_classical = run_active_space_classical_methods(h1e_clean, eri4_clean, ecore_f, ncas, float(e_fci_s0))
        qpe_est = estimate_qpe_resources(
            one_norm_non_identity=jw_payload["one_norm_non_identity"],
            num_pauli_terms=jw_payload["num_pauli_terms"],
            n_qubits=2 * ncas,
            target_accuracy_ha=0.0016,
        )

        cas_noons = [float(x) for x in noons[nocc - ncas // 2 : nocc + ncas // 2]]
        active_spaces[cas_key] = {
            "n_electrons": ncas,
            "n_spatial_orbitals": ncas,
            "n_qubits": 2 * ncas,
            "fock_sector_dim": jw_check["sector_dim"],
            "active_mp2_noons": cas_noons,
            "core_energy_ha": ecore_f,
            "nz_h1": int(np.sum(np.abs(h1e_clean) > 1e-12)),
            "nz_eri4": int(np.sum(np.abs(eri4_clean) > 1e-12)),
            "fci": {
                "energy_ha": float(e_fci_s0),
                "singlet_s_squared": float(ss_fci_s0),
                "d2h_ag_singlet_energy_ha": e_fci,
                "ms0_unconstrained_energy_ha": float(e_fci_ms0),
                "ms0_unconstrained_s_squared": float(ss_fci_ms0),
                "singlet_triplet_gap_mha": (float(e_fci_ms0) - float(e_fci_s0)) * HARTREE_TO_MHA,
                "correlation_vs_rhf_mha": (float(e_fci_s0) - e_rhf) * HARTREE_TO_MHA,
                "max_det_weight_sq": jw_check["singlet_max_det_weight_sq"],
                "hf_overlap_sq": jw_check["singlet_hf_overlap_sq"],
                "casci_wall_time_s": t_cas,
                "casci_cpu_time_s": cpu_cas,
                "fci_c1_wall_time_s": t_fci_c1,
                "fci_c1_cpu_time_s": cpu_fci_c1,
                "wall_time_s": t_cas,
                "cpu_time_s": cpu_cas,
            },
            "active_classical": act_classical,
            "jw_summary": {
                "num_pauli_terms": jw_payload["num_pauli_terms"],
                "identity_coeff": jw_payload["identity_coeff"],
                "one_norm_non_identity_ha": jw_payload["one_norm_non_identity"],
                "one_norm_total_ha": jw_payload["one_norm_total"],
                "max_pauli_weight": jw_payload["max_pauli_weight"],
                "jw_singlet_energy_ha": jw_check["singlet_ground_energy"],
                "jw_singlet_s_squared": jw_check["singlet_s_squared"],
                "jw_ms0_energy_ha": jw_check["ms0_ground_energy"],
                "jw_ms0_s_squared": jw_check["ms0_s_squared"],
                "jw_hf_energy_ha": jw_check["hf_energy"],
                "abs_err_jw_singlet_vs_fci_ha": abs(jw_check["singlet_ground_energy"] - float(e_fci_s0)),
                "abs_err_jw_ms0_vs_fci_ha": abs(jw_check["ms0_ground_energy"] - float(e_fci_ms0)),
            },
            "qpe_resource_estimate": qpe_est,
            "artifacts": {
                "fcidump_path": f"experiments/EXP-004/hamiltonians/{fcidump_path.name}",
                "fcidump_sha256": fcidump_sha256,
                "jw_path": f"experiments/EXP-004/hamiltonians/{jw_path.name}",
                "jw_sha256": jw_sha256,
            },
        }

    return {
        "label": label,
        "f_coordinate": f_val,
        "description": description,
        "r_cu_cu_angstrom": round(2.8 + 0.8 * f_val, 6),
        "r_o_o_angstrom": round(2.3 - 0.9 * f_val, 6),
        "atoms_angstrom": cu2o2_atoms(f_val),
        "nao": int(mol.nao),
        "nelectron_explicit": int(mol.nelectron),
        "full_basis": {
            "rhf": {
                "energy_ha": e_rhf,
                "converged": bool(mf.converged),
                "wall_time_s": t_rhf,
                "cpu_time_s": cpu_rhf,
            },
            "bs_uhf": {
                "energy_ha": float(umf.e_tot),
                "delta_vs_rhf_mha": (float(umf.e_tot) - e_rhf) * HARTREE_TO_MHA,
                "s_squared": float(s_squared),
                "spin_multiplicity": float(spin_mult),
                "stable": bool(stable),
                "converged": bool(umf.converged),
                "wall_time_s": t_uhf,
                "cpu_time_s": cpu_uhf,
            },
            "mp2_all_explicit": {
                "energy_ha": e_mp2,
                "correlation_mha": float(e_mp2_corr) * HARTREE_TO_MHA,
                "wall_time_s": t_mp2,
                "cpu_time_s": cpu_mp2,
            },
            "ccsd_fc10": {
                "frozen_orbitals": FROZEN_CORE_ORBITALS,
                "energy_ha": e_ccsd_fc,
                "converged": bool(mycc_fc.converged),
                "t1_diagnostic": t1_fc,
            },
            "ccsd_t_fc10": {
                "frozen_orbitals": FROZEN_CORE_ORBITALS,
                "energy_ha": e_ccsdt_fc,
                "triples_correction_mha": e_t_fc * HARTREE_TO_MHA,
                "wall_time_s": t_cc_fc,
                "cpu_time_s": cpu_cc_fc,
            },
        },
        "active_spaces": active_spaces,
    }


def compute_isomerization_summary(geometries: dict[str, Any]) -> dict[str, Any]:
    """Compute bis-mu-oxo (f=0.0) minus side-on peroxo (f=1.0) energy gaps across methods."""
    g0 = geometries["f00"]
    g1 = geometries["f10"]

    def gap_entry(e0: float, e1: float) -> dict[str, float]:
        diff_ha = e0 - e1
        return {
            "delta_e_ha": diff_ha,
            "delta_e_mha": diff_ha * HARTREE_TO_MHA,
            "delta_e_kcal_mol": diff_ha * HARTREE_TO_KCAL,
        }

    summary: dict[str, Any] = {
        "definition": "E(f=0.0 bis-mu-oxo) - E(f=1.0 side-on peroxo); positive favors peroxo",
        "full_basis": {
            "rhf": gap_entry(g0["full_basis"]["rhf"]["energy_ha"], g1["full_basis"]["rhf"]["energy_ha"]),
            "bs_uhf": gap_entry(g0["full_basis"]["bs_uhf"]["energy_ha"], g1["full_basis"]["bs_uhf"]["energy_ha"]),
            "mp2_all_explicit": gap_entry(
                g0["full_basis"]["mp2_all_explicit"]["energy_ha"],
                g1["full_basis"]["mp2_all_explicit"]["energy_ha"],
            ),
            "ccsd_fc10": gap_entry(
                g0["full_basis"]["ccsd_fc10"]["energy_ha"],
                g1["full_basis"]["ccsd_fc10"]["energy_ha"],
            ),
            "ccsd_t_fc10": gap_entry(
                g0["full_basis"]["ccsd_t_fc10"]["energy_ha"],
                g1["full_basis"]["ccsd_t_fc10"]["energy_ha"],
            ),
        },
        "active_spaces": {},
    }
    for ncas in ACTIVE_SPACES:
        k = f"cas{ncas}"
        a0 = g0["active_spaces"][k]
        a1 = g1["active_spaces"][k]
        fci_gap = gap_entry(a0["fci"]["energy_ha"], a1["fci"]["energy_ha"])
        ccsdt_gap = gap_entry(
            a0["active_classical"]["ccsd_t"]["energy_ha"],
            a1["active_classical"]["ccsd_t"]["energy_ha"],
        )
        ccsd_gap = gap_entry(
            a0["active_classical"]["ccsd"]["energy_ha"],
            a1["active_classical"]["ccsd"]["energy_ha"],
        )
        summary["active_spaces"][k] = {
            "fci": fci_gap,
            "active_ccsd": {
                **ccsd_gap,
                "error_vs_fci_mha": ccsd_gap["delta_e_mha"] - fci_gap["delta_e_mha"],
            },
            "active_ccsd_t": {
                **ccsdt_gap,
                "error_vs_fci_mha": ccsdt_gap["delta_e_mha"] - fci_gap["delta_e_mha"],
            },
        }
    return summary


def build_tier0_baseline(
    hamiltonians_dir: Path = HAMILTONIANS_DIR,
    receipt_path: Path = RECEIPT_PATH,
) -> dict[str, Any]:
    hamiltonians_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    geometries: dict[str, Any] = {}
    for label, f_val, desc in GEOMETRY_POINTS:
        geometries[label] = run_geometry(label, f_val, desc, hamiltonians_dir)

    iso = compute_isomerization_summary(geometries)
    total_wall = time.perf_counter() - t_start

    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "EXP-004",
        "stage": "tier0-classical-baseline",
        "system": {
            "formula": "[Cu2O2]2+",
            "charge": 2,
            "spin_2s": 0,
            "symmetry": "D2h",
            "basis": "lanl2dz",
            "ecp": {"Cu": "lanl2dz"},
            "geometry_reference": (
                "Cramer et al., J. Chem. Theory Comput. 2006, 2, 1397-1405; "
                "Yanai et al., J. Chem. Phys. 2010, 132, 024105 "
                "(R_CuCu = 2.8 + 0.8*f A, R_OO = 2.3 - 0.9*f A)"
            ),
            "active_orbital_source": "Canonical MP2 natural orbitals (RHF + MP2 rdm1 eigendecomposition)",
            "active_spaces": [f"CAS({n}e,{n}o)" for n in ACTIVE_SPACES],
        },
        "host": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pyscf_version": pyscf.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "cpu_model": cpu_model_name(),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        },
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "jw_utils_sha256": sha256_file(EXP_DIR / "jw_utils.py"),
        "total_wall_time_s": total_wall,
        "geometries": geometries,
        "isomerization_summary": iso,
    }
    receipt_sha256 = write_canonical_json(receipt_path, payload)
    payload["receipt_sha256"] = receipt_sha256
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hamiltonians-dir", type=Path, default=HAMILTONIANS_DIR)
    parser.add_argument("--receipt", type=Path, default=RECEIPT_PATH)
    args = parser.parse_args(argv)

    summary = build_tier0_baseline(
        hamiltonians_dir=args.hamiltonians_dir,
        receipt_path=args.receipt,
    )
    print(f"EXP-004 Tier-0 baseline complete in {summary['total_wall_time_s']:.2f}s")
    print(f"tier0_baseline.json SHA-256: {summary['receipt_sha256']}")
    for label, g in summary["geometries"].items():
        fb = g["full_basis"]
        print(
            f"\n{label} ({g['description']}): RHF={fb['rhf']['energy_ha']:.6f} "
            f"BS-UHF={fb['bs_uhf']['energy_ha']:.6f} (<S^2>={fb['bs_uhf']['s_squared']:.3f}) "
            f"fc-CCSD(T)={fb['ccsd_t_fc10']['energy_ha']:.6f} (T1={fb['ccsd_fc10']['t1_diagnostic']:.4f}, {fb['ccsd_t_fc10']['wall_time_s']:.2f}s)"
        )
        for cas_key, a in g["active_spaces"].items():
            fci_d = a["fci"]
            cc_t = a["active_classical"]["ccsd_t"]
            jw = a["jw_summary"]
            qpe = a["qpe_resource_estimate"]
            print(
                f"  {cas_key} ({a['n_qubits']}q, dim={a['fock_sector_dim']}): "
                f"S0_FCI={fci_d['energy_ha']:.6f} (Ag={fci_d['d2h_ag_singlet_energy_ha']:.6f}, "
                f"Ms0={fci_d['ms0_unconstrained_energy_ha']:.6f} <S^2>={fci_d['ms0_unconstrained_s_squared']:.2f}, "
                f"t={fci_d['wall_time_s']:.3f}s, |c0|^2={fci_d['max_det_weight_sq']:.4f}), "
                f"act-CCSD(T) err={cc_t['error_vs_fci_mha']:+.2f} mHa, "
                f"JW terms={jw['num_pauli_terms']}, lambda={jw['one_norm_non_identity_ha']:.2f} Ha, "
                f"JW_err={jw['abs_err_jw_singlet_vs_fci_ha']:.2e} Ha, QPE_calls={qpe['estimated_walk_operator_calls']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
