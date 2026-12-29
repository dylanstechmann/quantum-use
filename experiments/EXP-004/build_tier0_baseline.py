#!/usr/bin/env python3
"""Build Tier-0 PySCF classical baselines and freeze [Cu2O2]^2+ active-space Hamiltonians for EXP-004.

Geometry path: Cramer et al. (J. Chem. Theory Comput. 2006, 2, 1397-1405) / Yanai et al.
(J. Chem. Phys. 2010, 132, 024105) bare D2h [Cu2O2]^2+ bis-mu-oxo (f=0.0) to
side-on mu-eta^2:eta^2-peroxo (f=1.0) isomerization coordinate:
  R(Cu-Cu) = 2.8 + 0.8 * f  Angstrom
  R(O-O)   = 2.3 - 0.9 * f  Angstrom

Basis / ECP: LANL2DZ (10-electron [Ne] ECP on Cu leaving 19 explicit e-/Cu, all-electron D95V
on O; 62 AOs, 52 explicit electrons total).
Active spaces: canonical MP2 natural orbitals with (4e,4o)=8q, (6e,6o)=12q, and (8e,8o)=16q.

Output files and non-empty directories are never overwritten.
"""

from __future__ import annotations

import os

for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # must precede NumPy/PySCF imports
    os.environ.setdefault(_env, "1")

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyscf
import scipy
from pyscf import ao2mo, cc, fci, gto, mcscf, mp, scf, symm
from pyscf.tools import fcidump

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from jw_utils import solve_jw_ground_state, spatial_integrals_to_jw  # noqa: E402

GEOMETRY_POINTS = (
    ("f00", 0.0, "bis-mu-oxo (f = 0.0)"),
    ("f05", 0.5, "isomerization midpoint (f = 0.5)"),
    ("f10", 1.0, "side-on mu-eta2:eta2-peroxo (f = 1.0)"),
)
ACTIVE_SPACES = (4, 6, 8)
FROZEN_CORE_ORBITALS = 10  # Cu 3s/3p (4 per Cu = 8) + O 1s (1 per O = 2)
HARTREE_TO_KCAL = 627.5094740631
HARTREE_TO_MHA = 1000.0

RHF_CONV_TOL = 1e-11
RHF_CONV_TOL_GRAD = 1e-8
UHF_CONV_TOL = 1e-10
UHF_MAX_STAB_CYCLES = 10
CCSD_FC_CONV_TOL = 1e-9
ACTIVE_CCSD_CONV_TOL = 1e-10
ACTIVE_CCSD_MAX_CYCLE = 250
CASCI_CONV_TOL = 1e-11
FCI_C1_CONV_TOL = 1e-12
FCI_C1_MAX_SPACE = 24
INTEGRAL_ZERO_TOL = 1e-12
JW_TOL = 1e-12
SPIN_PENALTY = 2.0
FCI_SEED = 0
MO_SIGN_TIE_TOL = 1e-10


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def render_canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_new_bytes(path: Path, data: bytes) -> str:
    """Create a brand-new regular file without following symlinks or overwriting."""
    if path.is_symlink():
        raise OSError(f"Refusing to write to symbolic link: {path}")
    digest = sha256_bytes(data)
    output = path.open("xb")
    try:
        with output:
            output.write(data)
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    return digest


def write_new_canonical_json(path: Path, payload: dict[str, Any]) -> str:
    return write_new_bytes(path, render_canonical_json_bytes(payload))


def format_fcidump_bytes(
    h1e: np.ndarray,
    eri4: np.ndarray,
    nmo: int,
    nelec: int,
    nuc: float,
    orbsym: list[int],
    ms: int = 0,
    tol: float = INTEGRAL_ZERO_TOL,
) -> bytes:
    """Render canonical LF-only Molpro-convention FCIDUMP bytes in memory."""
    buf = io.StringIO()
    fcidump.write_head(buf, nmo, nelec, ms=ms, orbsym=orbsym)
    fcidump.write_eri(buf, eri4, nmo, tol=tol, float_format=fcidump.DEFAULT_FLOAT_FORMAT)
    fcidump.write_hcore(buf, h1e, nmo, tol=tol, float_format=fcidump.DEFAULT_FLOAT_FORMAT)
    buf.write((fcidump.DEFAULT_FLOAT_FORMAT + "  0  0  0  0\n") % nuc)
    return buf.getvalue().replace("\r\n", "\n").encode("utf-8")


def validate_output_targets(hamiltonians_dir: Path, receipt_path: Path) -> None:
    """Fail fast before running calculations if targets exist, are non-empty, or are unsafe."""
    for target, label in (
        (receipt_path, "receipt path"),
        (hamiltonians_dir, "hamiltonians directory"),
    ):
        if ".." in target.parts:
            raise ValueError(f"Refusing parent-traversal component ('..') in {label}: {target}")
        if target.is_symlink():
            raise ValueError(f"Refusing symbolic link for {label}: {target}")

    if receipt_path.exists():
        raise ValueError(f"Refusing to overwrite existing receipt: {receipt_path}")
    if not receipt_path.parent.is_dir():
        raise ValueError(f"Receipt parent directory does not exist: {receipt_path.parent}")

    if hamiltonians_dir.exists():
        if not hamiltonians_dir.is_dir():
            raise ValueError(f"Hamiltonians target exists and is not a directory: {hamiltonians_dir}")
        if any(hamiltonians_dir.iterdir()):
            raise ValueError(f"Refusing to write into non-empty hamiltonians directory: {hamiltonians_dir}")
    elif not hamiltonians_dir.parent.is_dir():
        raise ValueError(f"Hamiltonians parent directory does not exist: {hamiltonians_dir.parent}")

    resolved_receipt = receipt_path.resolve()
    resolved_receipt_parent = receipt_path.parent.resolve()
    resolved_hams = hamiltonians_dir.resolve()
    if resolved_receipt == resolved_hams or resolved_hams in resolved_receipt.parents:
        raise ValueError("Receipt path must be distinct from and outside hamiltonians directory")
    try:
        os.path.relpath(resolved_hams, resolved_receipt_parent)
    except ValueError as error:
        raise ValueError(
            f"Cannot compute relative path between {hamiltonians_dir} and {receipt_path.parent}: {error}"
        ) from error


def cu2o2_bond_lengths(f_val: float) -> tuple[float, float]:
    """Return (R_CuCu, R_OO) in Angstrom along the Cramer (2006) / Yanai (2010) isomerization path."""
    return round(2.8 + 0.8 * f_val, 6), round(2.3 - 0.9 * f_val, 6)


def cu2o2_atoms(f_val: float) -> list[list[Any]]:
    r_cucu, r_oo = cu2o2_bond_lengths(f_val)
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


def canonicalize_mo_signs(mo_coeff: np.ndarray, tie_tol: float = MO_SIGN_TIE_TOL) -> np.ndarray:
    """Fix arbitrary +/- orbital column signs deterministically with tie-breaking on lowest AO index."""
    out = mo_coeff.copy()
    for col in range(out.shape[1]):
        ab = np.abs(out[:, col])
        max_val = float(np.max(ab))
        if max_val == 0.0:
            continue
        idx = int(np.flatnonzero(ab >= max_val - tie_tol)[0])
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


def _converge_uhf(umf: scf.uhf.UHF, dm0: Any, label: str, stage: str) -> tuple[scf.uhf.UHF, bool]:
    """Converge a UHF solver cleanly, falling back once to second-order SOSCF if DIIS stalls."""
    umf.kernel(dm0=dm0)
    used_soscf = False
    if not umf.converged:
        used_soscf = True
        umf = umf.newton()
        umf.conv_tol = UHF_CONV_TOL
        umf.max_cycle = 100
        umf.kernel(umf.mo_coeff, umf.mo_occ)
    if not umf.converged:
        raise RuntimeError(
            f"BS-UHF ({stage}) failed to converge at {label} (last e_tot={float(umf.e_tot):.8f} Ha)"
        )
    return umf, used_soscf


def run_bs_uhf(mol_nosym: gto.Mole, label: str, e_rhf: float) -> dict[str, Any]:
    """Run deterministic broken-symmetry UHF by biasing atom 0 (+alpha/-beta) vs atom 1 (-alpha/+beta)."""
    t0 = time.perf_counter()
    c0 = time.process_time()
    umf = scf.UHF(mol_nosym)
    umf.conv_tol = UHF_CONV_TOL
    umf.max_cycle = 200

    dm_a, dm_b = umf.get_init_guess(mol_nosym, key="minao")
    ao_slices = mol_nosym.aoslice_by_atom()
    p0, p1 = ao_slices[0][2], ao_slices[0][3]
    q0, q1 = ao_slices[1][2], ao_slices[1][3]
    dm_a = dm_a.copy()
    dm_b = dm_b.copy()
    dm_a[p0:p1, p0:p1] *= 1.15
    dm_b[p0:p1, p0:p1] *= 0.85
    dm_a[q0:q1, q0:q1] *= 0.85
    dm_b[q0:q1, q0:q1] *= 1.15

    soscf_fallbacks = 0
    umf, used_soscf = _converge_uhf(umf, (dm_a, dm_b), label, "initial")
    soscf_fallbacks += int(used_soscf)

    mo1, _, stable, _ = umf.stability(internal=True, external=False, return_status=True)
    stab_cycles = 0
    for cycle in range(1, UHF_MAX_STAB_CYCLES + 1):
        if stable:
            break
        stab_cycles = cycle
        dm1 = umf.make_rdm1(mo1, umf.mo_occ)
        umf = scf.UHF(mol_nosym)
        umf.conv_tol = UHF_CONV_TOL
        umf.max_cycle = 200
        umf, used_soscf = _converge_uhf(umf, dm1, label, f"stability restart {cycle}")
        soscf_fallbacks += int(used_soscf)
        mo1, _, stable, _ = umf.stability(internal=True, external=False, return_status=True)

    s_squared, spin_mult = umf.spin_square()
    if not stable:
        raise RuntimeError(
            f"BS-UHF remained unstable after {UHF_MAX_STAB_CYCLES} cycles at {label} "
            f"(e_tot={float(umf.e_tot):.8f} Ha, <S^2>={float(s_squared):.4f})"
        )

    t_uhf = time.perf_counter() - t0
    cpu_uhf = time.process_time() - c0
    return {
        "energy_ha": float(umf.e_tot),
        "delta_vs_rhf_mha": (float(umf.e_tot) - e_rhf) * HARTREE_TO_MHA,
        "s_squared": float(s_squared),
        "spin_multiplicity": float(spin_mult),
        "stable": bool(stable),
        "stability_restarts": stab_cycles,
        "soscf_fallbacks": soscf_fallbacks,
        "converged": bool(umf.converged),
        "wall_time_s": t_uhf,
        "cpu_time_s": cpu_uhf,
    }


def run_active_space_classical_methods(
    h1e: np.ndarray,
    eri4: np.ndarray,
    ecore: float,
    ncas: int,
    e_fci_s0: float,
    e_fci_ag: float,
    label: str = "active",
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
    mf_act.conv_tol = RHF_CONV_TOL
    mf_act.conv_tol_grad = RHF_CONV_TOL_GRAD
    mf_act.max_cycle = 200
    e_hf = float(mf_act.kernel(dm0=np.diag([2.0] * (ncas // 2) + [0.0] * (ncas // 2))))
    if not mf_act.converged:
        raise RuntimeError(f"Active-space RHF failed to converge at {label} CAS({ncas}e,{ncas}o)")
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
    cc_act.conv_tol = ACTIVE_CCSD_CONV_TOL
    cc_act.max_cycle = ACTIVE_CCSD_MAX_CYCLE
    cc_act.kernel()
    if not cc_act.converged:
        raise RuntimeError(f"Active-space CCSD failed to converge at {label} CAS({ncas}e,{ncas}o)")
    t_ccsd = time.perf_counter() - t2
    cpu_ccsd = time.process_time() - c2
    e_ccsd = float(cc_act.e_tot)
    t1_diag = float(cc_act.get_t1_diagnostic())
    e_t = float(cc_act.ccsd_t())
    e_ccsdt = e_ccsd + e_t
    t_ccsdt = time.perf_counter() - t2
    cpu_ccsdt = time.process_time() - c2

    return {
        "hf": {
            "energy_ha": e_hf,
            "error_vs_fci_mha": (e_hf - e_fci_s0) * HARTREE_TO_MHA,
            "error_vs_ag_fci_mha": (e_hf - e_fci_ag) * HARTREE_TO_MHA,
            "converged": bool(mf_act.converged),
            "wall_time_s": t_hf,
            "cpu_time_s": cpu_hf,
        },
        "mp2": {
            "energy_ha": e_mp2,
            "error_vs_fci_mha": (e_mp2 - e_fci_s0) * HARTREE_TO_MHA,
            "error_vs_ag_fci_mha": (e_mp2 - e_fci_ag) * HARTREE_TO_MHA,
            "wall_time_s": t_mp2,
            "cpu_time_s": cpu_mp2,
        },
        "ccsd": {
            "energy_ha": e_ccsd,
            "error_vs_fci_mha": (e_ccsd - e_fci_s0) * HARTREE_TO_MHA,
            "error_vs_ag_fci_mha": (e_ccsd - e_fci_ag) * HARTREE_TO_MHA,
            "converged": bool(cc_act.converged),
            "t1_diagnostic": t1_diag,
            "wall_time_s": t_ccsd,
            "cpu_time_s": cpu_ccsd,
        },
        "ccsd_t": {
            "energy_ha": e_ccsdt,
            "error_vs_fci_mha": (e_ccsdt - e_fci_s0) * HARTREE_TO_MHA,
            "error_vs_ag_fci_mha": (e_ccsdt - e_fci_ag) * HARTREE_TO_MHA,
            "triples_correction_mha": e_t * HARTREE_TO_MHA,
            "wall_time_s": t_ccsdt,
            "cpu_time_s": cpu_ccsdt,
        },
    }


def _solve_c1_fci_references(
    h1e_clean: np.ndarray,
    eri4_clean: np.ndarray,
    ecore_f: float,
    ncas: int,
    label: str,
    cas_key: str,
) -> dict[str, float]:
    """Solve deterministic C1 FCI for unconstrained M_S=0, singlet (S=0), and triplet (M_S=1)."""
    n_half = ncas // 2
    rng = np.random.default_rng(FCI_SEED)

    na_0 = int(fci.cistring.num_strings(ncas, n_half))
    ci0_ms0 = rng.standard_normal((na_0, na_0))
    ci0_ms0 /= np.linalg.norm(ci0_ms0)

    ci0_s0 = ci0_ms0 + ci0_ms0.T
    ci0_s0 /= np.linalg.norm(ci0_s0)

    na_t = int(fci.cistring.num_strings(ncas, n_half + 1))
    nb_t = int(fci.cistring.num_strings(ncas, n_half - 1))
    ci0_t1 = rng.standard_normal((na_t, nb_t))
    ci0_t1 /= np.linalg.norm(ci0_t1)

    t0 = time.perf_counter()
    c0 = time.process_time()

    # Pass ecore=0.0 into Davidson and add ecore_f afterward to avoid ~531 Ha float64 cancellation.
    fci_ms0 = fci.direct_spin1.FCI()
    fci_ms0.conv_tol = FCI_C1_CONV_TOL
    fci_ms0.max_cycle = 200
    fci_ms0.max_space = FCI_C1_MAX_SPACE
    e_el_ms0, ci_ms0 = fci_ms0.kernel(h1e_clean, eri4_clean, ncas, (n_half, n_half), ci0=ci0_ms0, ecore=0.0)
    if not fci_ms0.converged:
        raise RuntimeError(f"C1 FCI (M_S=0) failed to converge at {label} {cas_key}")
    e_fci_ms0 = float(e_el_ms0) + ecore_f
    ss_fci_ms0, _ = fci.spin_op.spin_square0(ci_ms0, ncas, (n_half, n_half))

    fci_s0 = fci.direct_spin0.FCI()
    fci_s0.conv_tol = FCI_C1_CONV_TOL
    fci_s0.max_cycle = 200
    fci_s0.max_space = FCI_C1_MAX_SPACE
    e_el_s0, ci_s0 = fci_s0.kernel(h1e_clean, eri4_clean, ncas, (n_half, n_half), ci0=ci0_s0, ecore=0.0)
    if not fci_s0.converged:
        raise RuntimeError(f"C1 FCI (S=0 singlet) failed to converge at {label} {cas_key}")
    e_fci_s0 = float(e_el_s0) + ecore_f
    ss_fci_s0, _ = fci.spin_op.spin_square0(ci_s0, ncas, (n_half, n_half))
    if abs(float(ss_fci_s0)) > 1e-7:
        raise AssertionError(f"C1 FCI singlet spin contamination at {label} {cas_key}: <S^2>={ss_fci_s0:.3e}")

    fci_t1 = fci.direct_spin1.FCI()
    fci_t1.conv_tol = FCI_C1_CONV_TOL
    fci_t1.max_cycle = 200
    fci_t1.max_space = FCI_C1_MAX_SPACE
    e_el_t1, ci_t1 = fci_t1.kernel(h1e_clean, eri4_clean, ncas, (n_half + 1, n_half - 1), ci0=ci0_t1, ecore=0.0)
    if not fci_t1.converged:
        raise RuntimeError(f"C1 FCI (M_S=1 triplet) failed to converge at {label} {cas_key}")
    e_fci_t1 = float(e_el_t1) + ecore_f
    ss_fci_t1, _ = fci.spin_op.spin_square0(ci_t1, ncas, (n_half + 1, n_half - 1))
    if abs(float(ss_fci_t1) - 2.0) > 1e-6:
        raise AssertionError(f"C1 FCI triplet spin mismatch at {label} {cas_key}: <S^2>={ss_fci_t1:.6f}")

    return {
        "e_ms0": e_fci_ms0,
        "ss_ms0": float(ss_fci_ms0),
        "e_s0": e_fci_s0,
        "ss_s0": float(ss_fci_s0),
        "e_t1": e_fci_t1,
        "ss_t1": float(ss_fci_t1),
        "wall_time_s": time.perf_counter() - t0,
        "cpu_time_s": time.process_time() - c0,
    }


def build_active_space(
    label: str,
    f_val: float,
    mol: gto.Mole,
    mf: scf.hf.RHF,
    e_rhf: float,
    no_mo: np.ndarray,
    noons: np.ndarray,
    ncas: int,
    hamiltonians_dir: Path,
    receipt_dir: Path,
    pending_writes: list[tuple[Path, bytes]] | None = None,
) -> dict[str, Any]:
    """Compute CASCI, prepare verified FCIDUMP + JW JSON with D2h irreps, and cross-verify FCI & CCSD(T).

    When ``pending_writes`` is provided, serialized file bytes are appended only after all
    verification checks pass (so callers can flush all artifacts atomically at the end of a run).
    When ``pending_writes`` is ``None``, verified files are written directly via ``write_new_bytes``.
    """
    cas_key = f"cas{ncas}"
    nocc = mol.nelectron // 2
    act_slice = slice(nocc - ncas // 2, nocc + ncas // 2)
    act_mo = no_mo[:, act_slice]

    orbsym_pyscf = [int(x) for x in symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, act_mo)]
    irrep_labels = [symm.irrep_id2name(mol.groupname, i) for i in orbsym_pyscf]
    orbsym_molpro = [int(fcidump.ORBSYM_MAP[mol.groupname][i]) for i in orbsym_pyscf]

    mc = mcscf.CASCI(mf, ncas, ncas)
    mc.fcisolver.conv_tol = CASCI_CONV_TOL
    t_cas0 = time.perf_counter()
    c_cas0 = time.process_time()
    e_ag_raw, _, ci_ag, _, _ = mc.kernel(no_mo)
    t_cas = time.perf_counter() - t_cas0
    cpu_cas = time.process_time() - c_cas0
    if not mc.converged:
        raise RuntimeError(f"CASCI failed to converge at {label} {cas_key}")
    e_fci_ag = float(e_ag_raw)
    ss_ag, _ = fci.spin_op.spin_square0(ci_ag, ncas, (ncas // 2, ncas // 2))
    ag_max_det_sq = float(np.max(np.abs(ci_ag) ** 2))
    ag_hf_ov_sq = float(abs(ci_ag[0, 0]) ** 2)

    t_exp0 = time.perf_counter()
    c_exp0 = time.process_time()
    h1e, ecore = mc.get_h1eff(no_mo)
    eri_packed = mc.get_h2eff(no_mo)
    eri4 = ao2mo.restore(1, eri_packed, ncas)
    t_exp = time.perf_counter() - t_exp0
    cpu_exp = time.process_time() - c_exp0

    h1e_clean = np.where(np.abs(h1e) > INTEGRAL_ZERO_TOL, h1e, 0.0)
    eri4_clean = np.where(np.abs(eri4) > INTEGRAL_ZERO_TOL, eri4, 0.0)
    ecore_f = float(ecore)

    fcidump_path = hamiltonians_dir / f"cu2o2_{label}_{cas_key}.fcidump"
    fcidump_raw = format_fcidump_bytes(
        h1e_clean,
        eri4_clean,
        ncas,
        ncas,
        nuc=ecore_f,
        orbsym=orbsym_molpro,
        ms=0,
        tol=INTEGRAL_ZERO_TOL,
    )
    fcidump_sha256 = sha256_bytes(fcidump_raw)

    jw_ham = spatial_integrals_to_jw(h1e_clean, eri4_clean, ecore_f, tol=JW_TOL)
    jw_payload = {
        "schema_version": 1,
        "experiment_id": "EXP-004",
        "geometry_label": label,
        "f_coordinate": f_val,
        "active_space": f"CAS({ncas}e,{ncas}o)",
        "point_group": mol.groupname,
        "active_orbsym_molpro": orbsym_molpro,
        "active_orbsym_pyscf": orbsym_pyscf,
        "active_irrep_labels": irrep_labels,
        "fcidump_file": fcidump_path.name,
        "fcidump_sha256": fcidump_sha256,
        **jw_ham,
    }
    jw_path = hamiltonians_dir / f"cu2o2_{label}_{cas_key}_jw.json"
    jw_raw = render_canonical_json_bytes(jw_payload)
    jw_sha256 = sha256_bytes(jw_raw)

    # Verify FCI, JW, and active-space classical methods completely before queuing or writing any files.
    c1_fci = _solve_c1_fci_references(h1e_clean, eri4_clean, ecore_f, ncas, label, cas_key)
    jw_check = solve_jw_ground_state(jw_payload, ncas // 2, ncas // 2, spin_penalty=SPIN_PENALTY)

    if abs(jw_check["ms0_ground_energy"] - c1_fci["e_ms0"]) > 1e-8:
        raise AssertionError(
            f"JW M_S=0 mismatch at {label} {cas_key}: "
            f"jw={jw_check['ms0_ground_energy']:.12f} vs fci={c1_fci['e_ms0']:.12f}"
        )
    if abs(jw_check["singlet_ground_energy"] - c1_fci["e_s0"]) > 1e-8:
        raise AssertionError(
            f"JW singlet mismatch at {label} {cas_key}: "
            f"jw={jw_check['singlet_ground_energy']:.12f} vs fci={c1_fci['e_s0']:.12f}"
        )
    if abs(jw_check["singlet_s_squared"]) > 1e-7:
        raise AssertionError(
            f"JW singlet spin contamination at {label} {cas_key}: <S^2>={jw_check['singlet_s_squared']:.3e}"
        )
    if abs(jw_check["hf_energy"] - e_rhf) > 1e-9:
        raise AssertionError(
            f"JW HF mismatch at {label} {cas_key}: jw_hf={jw_check['hf_energy']:.12f} vs rhf={e_rhf:.12f}"
        )

    act_classical = run_active_space_classical_methods(
        h1e_clean, eri4_clean, ecore_f, ncas, c1_fci["e_s0"], e_fci_ag, label=label
    )

    if pending_writes is not None:
        pending_writes.append((fcidump_path, fcidump_raw))
        pending_writes.append((jw_path, jw_raw))
    else:
        write_new_bytes(fcidump_path, fcidump_raw)
        write_new_bytes(jw_path, jw_raw)

    cas_noons = [float(x) for x in noons[act_slice]]
    rel_fcidump = Path(os.path.relpath(fcidump_path, receipt_dir)).as_posix()
    rel_jw = Path(os.path.relpath(jw_path, receipt_dir)).as_posix()

    print(
        f"  [{label} {cas_key}] Ag={e_fci_ag:.6f} S0={c1_fci['e_s0']:.6f} "
        f"T1={c1_fci['e_t1']:.6f} (T-S={(c1_fci['e_t1'] - c1_fci['e_s0']) * HARTREE_TO_MHA:+.2f} mHa) "
        f"t_casci={t_cas:.3f}s terms={jw_payload['num_pauli_terms']}",
        flush=True,
    )

    return {
        "n_electrons": ncas,
        "n_spatial_orbitals": ncas,
        "n_qubits": 2 * ncas,
        "fock_sector_dim": int(jw_check["sector_dim"]),
        "point_group": mol.groupname,
        "active_orbsym_molpro": orbsym_molpro,
        "active_orbsym_pyscf": orbsym_pyscf,
        "active_irrep_labels": irrep_labels,
        "active_mp2_noons": cas_noons,
        "core_energy_ha": ecore_f,
        "nz_h1": int(np.sum(np.abs(h1e_clean) > INTEGRAL_ZERO_TOL)),
        "nz_eri4": int(np.sum(np.abs(eri4_clean) > INTEGRAL_ZERO_TOL)),
        "fci": {
            "energy_ha": c1_fci["e_s0"],
            "singlet_s_squared": c1_fci["ss_s0"],
            "d2h_ag_singlet_energy_ha": e_fci_ag,
            "d2h_ag_singlet_s_squared": float(ss_ag),
            "d2h_ag_max_det_weight_sq": ag_max_det_sq,
            "d2h_ag_hf_overlap_sq": ag_hf_ov_sq,
            "ms0_unconstrained_energy_ha": c1_fci["e_ms0"],
            "ms0_unconstrained_s_squared": c1_fci["ss_ms0"],
            "ms0_minus_singlet_mha": (c1_fci["e_ms0"] - c1_fci["e_s0"]) * HARTREE_TO_MHA,
            "triplet_energy_ha": c1_fci["e_t1"],
            "triplet_s_squared": c1_fci["ss_t1"],
            "triplet_minus_singlet_gap_mha": (c1_fci["e_t1"] - c1_fci["e_s0"]) * HARTREE_TO_MHA,
            "correlation_vs_rhf_mha": (c1_fci["e_s0"] - e_rhf) * HARTREE_TO_MHA,
            "max_det_weight_sq": float(jw_check["singlet_max_det_weight_sq"]),
            "hf_overlap_sq": float(jw_check["singlet_hf_overlap_sq"]),
            "casci_wall_time_s": t_cas,
            "casci_cpu_time_s": cpu_cas,
            "integral_export_wall_time_s": t_exp,
            "integral_export_cpu_time_s": cpu_exp,
            "fci_c1_wall_time_s": c1_fci["wall_time_s"],
            "fci_c1_cpu_time_s": c1_fci["cpu_time_s"],
        },
        "active_classical": act_classical,
        "jw_summary": {
            "num_pauli_terms": jw_payload["num_pauli_terms"],
            "identity_coeff": jw_payload["identity_coeff"],
            "one_norm_non_identity_ha": jw_payload["one_norm_non_identity"],
            "one_norm_total_ha": jw_payload["one_norm_total"],
            "max_pauli_weight": jw_payload["max_pauli_weight"],
            "jw_singlet_energy_ha": float(jw_check["singlet_ground_energy"]),
            "jw_singlet_s_squared": float(jw_check["singlet_s_squared"]),
            "jw_ms0_energy_ha": float(jw_check["ms0_ground_energy"]),
            "jw_ms0_s_squared": float(jw_check["ms0_s_squared"]),
            "jw_hf_energy_ha": float(jw_check["hf_energy"]),
            "abs_err_jw_singlet_vs_fci_ha": abs(float(jw_check["singlet_ground_energy"]) - c1_fci["e_s0"]),
            "abs_err_jw_ms0_vs_fci_ha": abs(float(jw_check["ms0_ground_energy"]) - c1_fci["e_ms0"]),
        },
        "artifacts": {
            "fcidump_path": rel_fcidump,
            "fcidump_sha256": fcidump_sha256,
            "jw_path": rel_jw,
            "jw_sha256": jw_sha256,
        },
    }


def run_geometry(
    label: str,
    f_val: float,
    description: str,
    hamiltonians_dir: Path,
    receipt_dir: Path,
    pending_writes: list[tuple[Path, bytes]] | None = None,
) -> dict[str, Any]:
    print(f"Running {label} ({description})...", flush=True)
    mol = build_mol(f_val, symmetry="D2h")
    r_cucu, r_oo = cu2o2_bond_lengths(f_val)

    # 1. Full-basis RHF (explicit conv_tol_grad eliminates cross-CPU-ISA DIIS step drift)
    t0 = time.perf_counter()
    c0 = time.process_time()
    mf = scf.RHF(mol)
    mf.conv_tol = RHF_CONV_TOL
    mf.conv_tol_grad = RHF_CONV_TOL_GRAD
    mf.max_cycle = 200
    e_rhf = float(mf.kernel())
    t_rhf = time.perf_counter() - t0
    cpu_rhf = time.process_time() - c0
    if not mf.converged:
        raise RuntimeError(f"RHF failed to converge at {label}")

    # 2. Deterministic broken-symmetry UHF
    mol_nosym = build_mol(f_val, symmetry=False)
    bs_uhf = run_bs_uhf(mol_nosym, label, e_rhf)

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
    mycc_fc.conv_tol = CCSD_FC_CONV_TOL
    mycc_fc.max_cycle = 200
    mycc_fc.kernel()
    if not mycc_fc.converged:
        raise RuntimeError(f"Frozen-core CCSD failed to converge at {label}")
    t_ccsd_fc = time.perf_counter() - t_c0
    cpu_ccsd_fc = time.process_time() - c_c0
    e_ccsd_fc = float(mycc_fc.e_tot)
    t1_fc = float(mycc_fc.get_t1_diagnostic())
    e_t_fc = float(mycc_fc.ccsd_t())
    e_ccsdt_fc = e_ccsd_fc + e_t_fc
    t_ccsdt_fc = time.perf_counter() - t_c0
    cpu_ccsdt_fc = time.process_time() - c_c0

    # 5. Active-space CASCI(ncas, ncas) + frozen FCIDUMP & JW JSON
    active_spaces: dict[str, Any] = {}
    for ncas in ACTIVE_SPACES:
        active_spaces[f"cas{ncas}"] = build_active_space(
            label=label,
            f_val=f_val,
            mol=mol,
            mf=mf,
            e_rhf=e_rhf,
            no_mo=no_mo,
            noons=noons,
            ncas=ncas,
            hamiltonians_dir=hamiltonians_dir,
            receipt_dir=receipt_dir,
            pending_writes=pending_writes,
        )

    return {
        "label": label,
        "f_coordinate": f_val,
        "description": description,
        "r_cu_cu_angstrom": r_cucu,
        "r_o_o_angstrom": r_oo,
        "atoms_angstrom": cu2o2_atoms(f_val),
        "nao": int(mol.nao),
        "nelectron_explicit": int(mol.nelectron),
        "cu_ecp_core_electrons_per_atom": int(mol.atom_nelec_core(0)),
        "full_basis": {
            "rhf": {
                "energy_ha": e_rhf,
                "converged": bool(mf.converged),
                "wall_time_s": t_rhf,
                "cpu_time_s": cpu_rhf,
            },
            "bs_uhf": bs_uhf,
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
                "wall_time_s": t_ccsd_fc,
                "cpu_time_s": cpu_ccsd_fc,
            },
            "ccsd_t_fc10": {
                "frozen_orbitals": FROZEN_CORE_ORBITALS,
                "energy_ha": e_ccsdt_fc,
                "triples_correction_mha": e_t_fc * HARTREE_TO_MHA,
                "wall_time_s": t_ccsdt_fc,
                "cpu_time_s": cpu_ccsdt_fc,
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
        fci_ag_gap = gap_entry(
            a0["fci"]["d2h_ag_singlet_energy_ha"],
            a1["fci"]["d2h_ag_singlet_energy_ha"],
        )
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
            "fci_d2h_ag": fci_ag_gap,
            "active_ccsd": {
                **ccsd_gap,
                "error_vs_fci_mha": ccsd_gap["delta_e_mha"] - fci_gap["delta_e_mha"],
                "error_vs_ag_fci_mha": ccsd_gap["delta_e_mha"] - fci_ag_gap["delta_e_mha"],
            },
            "active_ccsd_t": {
                **ccsdt_gap,
                "error_vs_fci_mha": ccsdt_gap["delta_e_mha"] - fci_gap["delta_e_mha"],
                "error_vs_ag_fci_mha": ccsdt_gap["delta_e_mha"] - fci_ag_gap["delta_e_mha"],
            },
        }
    return summary


def collect_provenance(load_start: list[float] | None) -> dict[str, Any]:
    """Capture reproducibility metadata matching the EXP-002/EXP-003 provenance pattern."""
    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "--no-replace-objects", "-C", str(EXP_DIR), *arguments],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            return done.stdout.strip() if done.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    source_files = ("build_tier0_baseline.py", "jw_utils.py", "requirements.txt")
    source_sha256: dict[str, str] = {}
    for name in source_files:
        src_path = EXP_DIR / name
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing required provenance source file: {src_path}")
        source_sha256[name] = sha256_file(src_path)

    git_status = git("status", "--porcelain")
    load_end = [round(v, 2) for v in os.getloadavg()] if hasattr(os, "getloadavg") else None
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_uncommitted_changes": None if git_status is None else bool(git_status),
        "source_sha256": source_sha256,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pyscf_version": pyscf.__version__,
        "h5py_version": h5py.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu_model_name(),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "pyscf_num_threads": int(pyscf.lib.num_threads()),
        "load_average_at_start": load_start,
        "load_average_at_end": load_end,
    }


def _flush_verified_outputs(
    hamiltonians_dir: Path,
    pending_writes: list[tuple[Path, bytes]],
    receipt_path: Path,
    receipt_raw: bytes,
) -> str:
    """Create hamiltonians_dir (if needed) and write all verified outputs, cleaning up on failure."""
    created_dir = False
    created_files: list[Path] = []
    try:
        try:
            hamiltonians_dir.mkdir(exist_ok=False)
            created_dir = True
        except FileExistsError:
            if hamiltonians_dir.is_symlink() or not hamiltonians_dir.is_dir():
                raise ValueError(f"Hamiltonians target is not a regular directory: {hamiltonians_dir}")
            if any(hamiltonians_dir.iterdir()):
                raise ValueError(f"Refusing to write into non-empty hamiltonians directory: {hamiltonians_dir}")

        for out_path, data in pending_writes:
            write_new_bytes(out_path, data)
            created_files.append(out_path)
        receipt_sha256 = write_new_bytes(receipt_path, receipt_raw)
        created_files.append(receipt_path)
        return receipt_sha256
    except BaseException:
        for created in reversed(created_files):
            try:
                created.unlink()
            except OSError:
                pass
        if created_dir:
            try:
                hamiltonians_dir.rmdir()
            except OSError:
                pass
        raise


def build_tier0_baseline(
    hamiltonians_dir: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    validate_output_targets(hamiltonians_dir, receipt_path)

    load_start = [round(v, 2) for v in os.getloadavg()] if hasattr(os, "getloadavg") else None
    t_start = time.perf_counter()

    pending_writes: list[tuple[Path, bytes]] = []
    geometries: dict[str, Any] = {}
    for label, f_val, desc in GEOMETRY_POINTS:
        geometries[label] = run_geometry(
            label, f_val, desc, hamiltonians_dir, receipt_path.parent, pending_writes=pending_writes
        )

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
            "ecp": {"Cu": "lanl2dz (10-electron [Ne] core)"},
            "geometry_reference": (
                "Cramer et al., J. Chem. Theory Comput. 2006, 2, 1397-1405; "
                "Yanai et al., J. Chem. Phys. 2010, 132, 024105 "
                "(R_CuCu = 2.8 + 0.8*f A, R_OO = 2.3 - 0.9*f A)"
            ),
            "active_orbital_source": "Canonical MP2 natural orbitals (RHF + MP2 rdm1 eigendecomposition)",
            "active_spaces": [f"CAS({n}e,{n}o)" for n in ACTIVE_SPACES],
        },
        "solver_config": {
            "rhf_conv_tol": RHF_CONV_TOL,
            "rhf_conv_tol_grad": RHF_CONV_TOL_GRAD,
            "uhf_conv_tol": UHF_CONV_TOL,
            "uhf_max_stab_cycles": UHF_MAX_STAB_CYCLES,
            "ccsd_fc_conv_tol": CCSD_FC_CONV_TOL,
            "active_ccsd_conv_tol": ACTIVE_CCSD_CONV_TOL,
            "active_ccsd_max_cycle": ACTIVE_CCSD_MAX_CYCLE,
            "casci_conv_tol": CASCI_CONV_TOL,
            "fci_c1_conv_tol": FCI_C1_CONV_TOL,
            "fci_c1_max_space": FCI_C1_MAX_SPACE,
            "integral_zero_tol": INTEGRAL_ZERO_TOL,
            "jw_tol": JW_TOL,
            "spin_penalty": SPIN_PENALTY,
            "fci_seed": FCI_SEED,
            "mo_sign_tie_tol": MO_SIGN_TIE_TOL,
        },
        "provenance": collect_provenance(load_start),
        "total_wall_time_s": total_wall,
        "geometries": geometries,
        "isomerization_summary": iso,
    }
    receipt_raw = render_canonical_json_bytes(payload)
    receipt_sha256 = _flush_verified_outputs(hamiltonians_dir, pending_writes, receipt_path, receipt_raw)
    payload["receipt_sha256"] = receipt_sha256
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--hamiltonians-dir",
        type=Path,
        required=True,
        help="new or empty directory to write the 18 frozen FCIDUMP and JW JSON files (never overwrites)",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        required=True,
        help="new JSON file path for the Tier-0 baseline receipt (never overwrites)",
    )
    args = parser.parse_args(argv)
    try:
        validate_output_targets(args.hamiltonians_dir, args.receipt)
    except ValueError as error:
        parser.error(str(error))

    summary = build_tier0_baseline(
        hamiltonians_dir=args.hamiltonians_dir,
        receipt_path=args.receipt,
    )
    print(f"\nEXP-004 Tier-0 baseline complete in {summary['total_wall_time_s']:.2f}s")
    print(f"{args.receipt} SHA-256: {summary['receipt_sha256']}")
    for label, g in summary["geometries"].items():
        fb = g["full_basis"]
        print(
            f"\n{label} ({g['description']}): RHF={fb['rhf']['energy_ha']:.6f} "
            f"BS-UHF={fb['bs_uhf']['energy_ha']:.6f} (<S^2>={fb['bs_uhf']['s_squared']:.3f}) "
            f"fc-CCSD(T)={fb['ccsd_t_fc10']['energy_ha']:.6f} "
            f"(T1={fb['ccsd_fc10']['t1_diagnostic']:.4f}, {fb['ccsd_t_fc10']['wall_time_s']:.2f}s)"
        )
        for cas_key, a in g["active_spaces"].items():
            fci_d = a["fci"]
            cc_t = a["active_classical"]["ccsd_t"]
            jw = a["jw_summary"]
            print(
                f"  {cas_key} ({a['n_qubits']}q, dim={a['fock_sector_dim']}): "
                f"S0_FCI={fci_d['energy_ha']:.6f} (Ag={fci_d['d2h_ag_singlet_energy_ha']:.6f}, "
                f"T1={fci_d['triplet_energy_ha']:.6f}, T-S={fci_d['triplet_minus_singlet_gap_mha']:+.2f} mHa, "
                f"t_casci={fci_d['casci_wall_time_s']:.3f}s, |c0|^2={fci_d['max_det_weight_sq']:.4f}), "
                f"act-CCSD(T) err={cc_t['error_vs_fci_mha']:+.2f}/{cc_t['error_vs_ag_fci_mha']:+.2f} mHa, "
                f"JW terms={jw['num_pauli_terms']}, lambda={jw['one_norm_non_identity_ha']:.2f} Ha, "
                f"JW_err={jw['abs_err_jw_singlet_vs_fci_ha']:.2e} Ha"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
