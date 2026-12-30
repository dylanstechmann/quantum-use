"""Dual-engine gate-by-gate local depolarizing and readout noise simulator for EXP-004 Tier-1.

Matches EXP-003's gate-level depolarizing model:
  - After every 2-qubit CX gate: uniform over the 15 non-identity 2-qubit Paulis with total
    error probability ``p_2q``.
  - After every 1-qubit gate (x, h, ry): uniform over {X, Y, Z} with total error probability
    ``p_1q = 0.1 * p_2q``.
  - Symmetric bit-flip readout error ``p_ro = 1e-3`` evaluated analytically both unmitigated
    (scaling every weight-w Pauli expectation by (1 - 2 * p_ro)^w) and with exact tensor-product
    confusion-matrix readout error mitigation (REM).

Two complementary engines implement this identical physical channel:
  1. ``ExactDensityMatrixEngine`` (cas4, 8 qubits, 256 x 256 real float64): exact density-matrix
     evolution with precomputed flat CX swap indices and bounded ParamGroup/segment checkpointed
     reverse-mode CPTP adjoint gradients (zero Monte Carlo error).
  2. ``BlockShortcutTrajectoryEngine`` (cas6 12q and cas8 16q; also cross-validated on cas4):
     Rao-Blackwellized gate-by-gate local Pauli trajectories on dense float64 full-2^n statevectors
     (32 KiB for 12q, 512 KiB for 16q) with exact precomputed block shortcuts on error-free blocks,
     elementary 1Q/CX unpacking only on hit blocks, full-2^n shifted CSR operators (zero Fock
     truncation), fixed Common Random Numbers (CRN) exact adjoint gradients for noisy optimization,
     and independent fresh-seed batches for evaluation and QWC variance.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix

import exp004_ansatz as ansatz
import jw_utils

__all__ = (
    "NOISE_SWEEP_P2Q",
    "ONE_QUBIT_ERROR_RATIO",
    "PRIMARY_P2Q",
    "PRIMARY_P_RO",
    "TRAJECTORY_EVAL_CAS6",
    "TRAJECTORY_EVAL_CAS8",
    "TRAJECTORY_EVAL_COUNTS",
    "TRAJECTORY_OPT_CAS6",
    "TRAJECTORY_OPT_CAS8",
    "TRAJECTORY_OPT_COUNTS",
    "BlockShortcutTrajectoryEngine",
    "ExactDensityMatrixEngine",
    "FaultPattern",
    "TrajectoryOperators",
    "apply_circuit_dense",
    "apply_gate_dense",
    "apply_primitive_dense",
    "apply_real_pauli_dense",
    "build_full_jw_csr",
    "build_full_jw_matrix",
    "build_trajectory_operators",
    "primitive_dense_table",
    "raw_readout_jw_terms",
    "sample_fault_table",
)

ONE_QUBIT_ERROR_RATIO = 0.1
NOISE_SWEEP_P2Q = (0.0, 1e-4, 3e-4, 1e-3)
PRIMARY_P2Q = 1e-4
PRIMARY_P_RO = 1e-3
# Scalar trajectory budgets so tools/check_scope_drift.py pins each limit explicitly.
TRAJECTORY_OPT_CAS6 = 16
TRAJECTORY_OPT_CAS8 = 8
TRAJECTORY_EVAL_CAS6 = 256
TRAJECTORY_EVAL_CAS8 = 128
TRAJECTORY_OPT_COUNTS = {6: TRAJECTORY_OPT_CAS6, 8: TRAJECTORY_OPT_CAS8}
TRAJECTORY_EVAL_COUNTS = {6: TRAJECTORY_EVAL_CAS6, 8: TRAJECTORY_EVAL_CAS8}

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_DM_CKPT_BUDGET_BYTES = 32 * 1024 * 1024  # 32 MiB cap before switching to sqrt(n_params) segments
_CX_SWAP_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def raw_readout_jw_terms(jw_terms: dict[str, float], p_ro: float) -> dict[str, float]:
    """Scale each weight-w non-identity Pauli coefficient by (1 - 2 * p_ro)^w for raw readout."""
    if not (0.0 <= p_ro < 0.5):
        raise ValueError(f"p_ro must lie in [0, 0.5), got {p_ro}")
    eta = 1.0 - 2.0 * float(p_ro)
    out: dict[str, float] = {}
    for pstr, coeff in jw_terms.items():
        if pstr == "I":
            out[pstr] = float(coeff)
        else:
            weight = len(pstr.split())
            out[pstr] = float(coeff) * (eta ** weight)
    return out


def build_full_jw_matrix(jw_terms: dict[str, float], n_qubits: int) -> np.ndarray:
    """Build exact dense 2^n x 2^n real symmetric matrix of a real JW Pauli operator (n_qubits <= 10)."""
    if n_qubits > 10:
        raise ValueError(f"Dense full matrix is only intended for n_qubits <= 10, got {n_qubits}")
    dim = 1 << n_qubits
    basis = np.arange(dim, dtype=np.int64)
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for pstr, coeff in jw_terms.items():
        xm, zm, yc = jw_utils.sparse_str_to_masks(pstr, n_qubits=n_qubits)
        scaled = complex(float(coeff)) * ((1j) ** (yc % 4))
        signs = ansatz.pauli_z_signs(basis, zm, n_qubits)
        mat[basis ^ xm, basis] += scaled * signs
    max_imag = float(np.max(np.abs(mat.imag)))
    if max_imag > 1e-10:
        raise RuntimeError(f"Expected real symmetric JW matrix, got max imaginary part {max_imag:.3e}")
    return np.ascontiguousarray(mat.real, dtype=np.float64)


def build_full_jw_csr(jw_terms: dict[str, float], n_qubits: int) -> csr_matrix:
    """Build exact full-2^n x 2^n real symmetric sparse CSR matrix (zero Fock truncation)."""
    if not (1 <= n_qubits <= 16):
        raise ValueError(f"build_full_jw_csr supports 1 <= n_qubits <= 16, got {n_qubits}")
    dim = 1 << n_qubits
    basis = np.arange(dim, dtype=np.int64)
    diag = np.zeros(dim, dtype=np.float64)
    off_map: dict[int, list[tuple[int, complex]]] = {}
    for pstr, coeff in jw_terms.items():
        cf = float(coeff)
        if abs(cf) <= 1e-15:
            continue
        xm, zm, yc = jw_utils.sparse_str_to_masks(pstr, n_qubits=n_qubits)
        scaled = complex(cf) * ((1j) ** (yc % 4))
        if xm == 0:
            if zm == 0:
                diag += cf
            else:
                diag += float(scaled.real) * ansatz.pauli_z_signs(basis, zm, n_qubits)
        else:
            off_map.setdefault(xm, []).append((zm, scaled))

    row_blocks: list[np.ndarray] = []
    col_blocks: list[np.ndarray] = []
    val_blocks: list[np.ndarray] = []
    diag_nz = np.abs(diag) > 1e-13
    if np.any(diag_nz):
        idx_d = basis[diag_nz]
        row_blocks.append(idx_d)
        col_blocks.append(idx_d)
        val_blocks.append(diag[diag_nz])

    for xm, terms in off_map.items():
        vals = np.zeros(dim, dtype=np.complex128)
        for zm, scaled in terms:
            if zm == 0:
                vals += scaled
            else:
                vals += scaled * ansatz.pauli_z_signs(basis, zm, n_qubits)
        max_imag = float(np.max(np.abs(vals.imag)))
        if max_imag > 1e-10:
            raise RuntimeError(f"Non-real matrix element in full-space CSR operator: {max_imag:.3e}")
        vr = vals.real
        keep = np.abs(vr) > 1e-13
        if np.any(keep):
            idx_k = basis[keep]
            row_blocks.append(idx_k ^ xm)
            col_blocks.append(idx_k)
            val_blocks.append(vr[keep])

    if not row_blocks:
        return csr_matrix((dim, dim), dtype=np.float64)
    return coo_matrix(
        (np.concatenate(val_blocks), (np.concatenate(row_blocks), np.concatenate(col_blocks))),
        shape=(dim, dim),
        dtype=np.float64,
    ).tocsr()


@dataclass(frozen=True)
class TrajectoryOperators:
    """Reusable full-2^n identity-shifted CSR operators shared across ansatze on one Hamiltonian."""

    n_qubits: int
    p_ro: float
    h_const: float
    h_raw_const: float
    s2_const: float
    h_shifted_csr: csr_matrix
    h_raw_shifted_csr: csr_matrix
    s2_shifted_csr: csr_matrix


def build_trajectory_operators(
    jw_obj: dict[str, Any], n_orb: int, p_ro: float = PRIMARY_P_RO
) -> TrajectoryOperators:
    """Build identity-shifted full-2^n CSR operators once per (geom, ncas) for worker reuse.

    Separating the constant identity terms (~ -538 Ha) eliminates diagonal floating-point
    cancellation in both expectation values and shifted L-BFGS-B adjoint gradients without
    storing a duplicate shifted objective matrix.
    """
    if isinstance(n_orb, bool) or not isinstance(n_orb, int) or n_orb < 1:
        raise ValueError(f"n_orb must be a positive int, got {n_orb!r}")
    n_q = int(jw_obj["n_qubits"])
    if n_q != 2 * n_orb:
        raise ValueError(f"Hamiltonian n_qubits={n_q} does not match 2 * n_orb={2 * n_orb}")
    h_terms = jw_obj["terms"]
    h_const = float(h_terms.get("I", 0.0))
    h_no_i = {k: v for k, v in h_terms.items() if k != "I"}
    h_raw_no_i = raw_readout_jw_terms(h_no_i, p_ro)
    s2_terms = jw_utils.build_s2_jw(n_orb)["terms"]
    s2_const = float(s2_terms.get("I", 0.0))
    s2_no_i = {k: v for k, v in s2_terms.items() if k != "I"}
    return TrajectoryOperators(
        n_qubits=n_q,
        p_ro=float(p_ro),
        h_const=h_const,
        h_raw_const=h_const,
        s2_const=s2_const,
        h_shifted_csr=build_full_jw_csr(h_no_i, n_q),
        h_raw_shifted_csr=build_full_jw_csr(h_raw_no_i, n_q),
        s2_shifted_csr=build_full_jw_csr(s2_no_i, n_q),
    )


# --- Exact 8-qubit Density Matrix Operations (flat CX swaps + 6/10-axis float64 views) --------


def _cx_swap_indices(c: int, t: int, n_q: int) -> tuple[np.ndarray, np.ndarray]:
    key = (n_q, c, t)
    cached = _CX_SWAP_CACHE.get(key)
    if cached is not None:
        return cached
    basis = np.arange(1 << n_q, dtype=np.int64)
    i0 = np.flatnonzero((((basis >> c) & 1) == 1) & (((basis >> t) & 1) == 0)).astype(np.int32)
    i1 = (i0 ^ (1 << t)).astype(np.int32)
    _CX_SWAP_CACHE[key] = (i0, i1)
    return i0, i1


def _apply_1q_gate_dm(rho: np.ndarray, gate: ansatz.Gate, n_q: int, adjoint: bool = False) -> None:
    """In-place exact real 1Q gate U rho U^T on a (2^n, 2^n) float64 density matrix."""
    kind = gate[0]
    q = int(gate[1])
    a = 1 << (n_q - 1 - q)
    b = 1 << q
    R = rho.reshape(a, 2, b, a, 2, b)
    if kind == "x":
        tmp = R[:, 0, :, :, :, :].copy()
        R[:, 0, :, :, :, :] = R[:, 1, :, :, :, :]
        R[:, 1, :, :, :, :] = tmp
        tmp_b = R[:, :, :, :, 0, :].copy()
        R[:, :, :, :, 0, :] = R[:, :, :, :, 1, :]
        R[:, :, :, :, 1, :] = tmp_b
        return
    if kind == "h":
        u00, u01, u10, u11 = _INV_SQRT2, _INV_SQRT2, _INV_SQRT2, -_INV_SQRT2
    elif kind == "ry":
        angle = -float(gate[2]) if adjoint else float(gate[2])
        c, s = math.cos(0.5 * angle), math.sin(0.5 * angle)
        u00, u01, u10, u11 = c, -s, s, c
    else:
        raise ValueError(f"Unsupported 1Q gate for DM: {gate!r}")
    k0 = R[:, 0, :, :, :, :].copy()
    k1 = R[:, 1, :, :, :, :].copy()
    R[:, 0, :, :, :, :] = u00 * k0 + u01 * k1
    R[:, 1, :, :, :, :] = u10 * k0 + u11 * k1
    b0 = R[:, :, :, :, 0, :].copy()
    b1 = R[:, :, :, :, 1, :].copy()
    R[:, :, :, :, 0, :] = u00 * b0 + u01 * b1
    R[:, :, :, :, 1, :] = u10 * b0 + u11 * b1


def _apply_cx_dm(rho: np.ndarray, c: int, t: int, n_q: int) -> None:
    """In-place exact CX(c, t) rho CX(c, t) via precomputed flat row/col swap indices."""
    i0, i1 = _cx_swap_indices(c, t, n_q)
    tmp_r = rho[i0].copy()
    rho[i0] = rho[i1]
    rho[i1] = tmp_r
    tmp_c = rho[:, i0].copy()
    rho[:, i0] = rho[:, i1]
    rho[:, i1] = tmp_c


def _depolarize_1q_dm(rho: np.ndarray, q: int, p_1q: float, n_q: int) -> None:
    if p_1q <= 0.0:
        return
    lam = 1.0 - (4.0 / 3.0) * p_1q
    w = 0.5 * (1.0 - lam)
    a = 1 << (n_q - 1 - q)
    b = 1 << q
    R = rho.reshape(a, 2, b, a, 2, b)
    tr_blk = R[:, 0, :, :, 0, :] + R[:, 1, :, :, 1, :]
    rho *= lam
    tr_blk *= w
    R[:, 0, :, :, 0, :] += tr_blk
    R[:, 1, :, :, 1, :] += tr_blk


def _depolarize_2q_dm(rho: np.ndarray, q0: int, q1: int, p_2q: float, n_q: int) -> None:
    if p_2q <= 0.0:
        return
    lam = 1.0 - (16.0 / 15.0) * p_2q
    w = 0.25 * (1.0 - lam)
    hi, lo = (q0, q1) if q0 > q1 else (q1, q0)
    a = 1 << (n_q - 1 - hi)
    m = 1 << (hi - lo - 1)
    b = 1 << lo
    R = rho.reshape(a, 2, m, 2, b, a, 2, m, 2, b)
    tr_blk = (
        R[:, 0, :, 0, :, :, 0, :, 0, :]
        + R[:, 0, :, 1, :, :, 0, :, 1, :]
        + R[:, 1, :, 0, :, :, 1, :, 0, :]
        + R[:, 1, :, 1, :, :, 1, :, 1, :]
    )
    rho *= lam
    tr_blk *= w
    R[:, 0, :, 0, :, :, 0, :, 0, :] += tr_blk
    R[:, 0, :, 1, :, :, 0, :, 1, :] += tr_blk
    R[:, 1, :, 0, :, :, 1, :, 0, :] += tr_blk
    R[:, 1, :, 1, :, :, 1, :, 1, :] += tr_blk


def _dm_ry_deriv(lam: np.ndarray, rho: np.ndarray, q: int, n_q: int) -> float:
    """Return Tr(lam * M_{Y,q} * rho) where M_Y = [[0, -1], [1, 0]] acts on ket axis of rho."""
    a = 1 << (n_q - 1 - q)
    b = 1 << q
    L = lam.reshape(a, 2, b, a, 2, b)
    R = rho.reshape(a, 2, b, a, 2, b)
    return float(
        np.sum(L[:, 1, :, :, :, :] * R[:, 0, :, :, :, :])
        - np.sum(L[:, 0, :, :, :, :] * R[:, 1, :, :, :, :])
    )


def _apply_noisy_gate_dm(rho: np.ndarray, gate: ansatz.Gate, p_2q: float, n_q: int) -> None:
    if gate[0] == "cx":
        _apply_cx_dm(rho, int(gate[1]), int(gate[2]), n_q)
        _depolarize_2q_dm(rho, int(gate[1]), int(gate[2]), p_2q, n_q)
    else:
        _apply_1q_gate_dm(rho, gate, n_q, adjoint=False)
        _depolarize_1q_dm(rho, int(gate[1]), p_2q * ONE_QUBIT_ERROR_RATIO, n_q)


def _apply_noisy_group_dm(
    rho: np.ndarray, group: ansatz.ParamGroup, theta_val: float, p_2q: float, n_q: int
) -> None:
    for prim in group.primitives:
        for gate in prim.compile_gates(theta_val):
            _apply_noisy_gate_dm(rho, gate, p_2q, n_q)


class ExactDensityMatrixEngine:
    """Exact gate-by-gate local depolarizing density-matrix simulator for cas4 (n_qubits <= 10)."""

    def __init__(self, spec: ansatz.AnsatzSpec, jw_obj: dict[str, Any], p_ro: float = PRIMARY_P_RO) -> None:
        if spec.n_qubits > 10:
            raise ValueError(f"ExactDensityMatrixEngine only supports n_qubits <= 10, got {spec.n_qubits}")
        self.spec = spec
        self.n_q = spec.n_qubits
        self.dim = 1 << self.n_q
        self.p_ro = float(p_ro)
        self.identity_coeff = float(jw_obj.get("identity_coeff", 0.0))
        self.H_full = build_full_jw_matrix(jw_obj["terms"], self.n_q)
        self.H_raw_full = build_full_jw_matrix(raw_readout_jw_terms(jw_obj["terms"], self.p_ro), self.n_q)
        self.S2_full = build_full_jw_matrix(jw_utils.build_s2_jw(spec.n_orb)["terms"], self.n_q)
        self.H_obj_full = (
            self.H_full + spec.spin_penalty * self.S2_full if spec.use_spin_penalty else self.H_full
        )
        # Precompute identity-shifted operators and traceless adjoint seed once (avoids per-call eye()
        # allocation and ~500x float64 cancellation from the ~ -538 Ha nuclear/core energy offset).
        eye_dim = np.eye(self.dim, dtype=np.float64)
        self._H_shifted = np.ascontiguousarray(self.H_full - self.identity_coeff * eye_dim, dtype=np.float64)
        self._H_raw_shifted = np.ascontiguousarray(
            self.H_raw_full - self.identity_coeff * eye_dim, dtype=np.float64
        )
        self._H_obj_shifted = np.ascontiguousarray(
            self.H_obj_full - self.identity_coeff * eye_dim, dtype=np.float64
        )
        diag_shift = float(np.trace(self.H_obj_full) / self.dim)
        self._lam_init = np.ascontiguousarray(self.H_obj_full - diag_shift * eye_dim, dtype=np.float64)

    def _init_zero_dm(self) -> np.ndarray:
        rho = np.zeros((self.dim, self.dim), dtype=np.float64)
        rho[0, 0] = 1.0
        return rho

    def evolve_density_matrix(self, theta: Sequence[float], p_2q: float) -> np.ndarray:
        """Return exact 2^n x 2^n real float64 density matrix rho(theta; p_2q)."""
        rho = self._init_zero_dm()
        for gate in self.spec.build_circuit_gates(theta):
            _apply_noisy_gate_dm(rho, gate, p_2q, self.n_q)
        return rho

    def evaluate_from_dm(self, rho: np.ndarray) -> dict[str, float]:
        # Exact infinite-shot tensor-product REM is unbiased, so energy_rem_ha equals Tr(rho H_full);
        # readout-mitigation overhead enters strictly through QWC variance inflation in exp004_metrics.
        e_rem = float(np.sum(self._H_shifted * rho)) + self.identity_coeff
        e_raw = float(np.sum(self._H_raw_shifted * rho)) + self.identity_coeff
        s2 = float(np.sum(self.S2_full * rho))
        obj = e_rem + (self.spec.spin_penalty * s2 if self.spec.use_spin_penalty else 0.0)
        return {
            "energy_rem_ha": e_rem,
            "energy_raw_ha": e_raw,
            "readout_bias_mha": (e_raw - e_rem) * 1000.0,
            "s_squared": s2,
            "objective_ha": obj,
            "trace": float(np.trace(rho)),
        }

    def evaluate_noisy(self, theta: Sequence[float], p_2q: float) -> tuple[dict[str, float], np.ndarray]:
        rho = self.evolve_density_matrix(theta, p_2q)
        return self.evaluate_from_dm(rho), rho

    def _backprop_gate_specs(
        self,
        lam: np.ndarray,
        rho_start: np.ndarray,
        gate_specs: Iterable[ansatz.GateSpec],
        theta_val: float,
        p_2q: float,
    ) -> float:
        """Replay a slice of GateSpecs (one group or one primitive) and backprop lam through it."""
        p_1q = p_2q * ONE_QUBIT_ERROR_RATIO
        specs_list = tuple(gate_specs)
        last_ry = max((idx for idx, s in enumerate(specs_list) if s[0] == "ry"), default=-1)
        rho = rho_start.copy() if last_ry >= 0 else None
        gate_trace: list[tuple[ansatz.Gate, float, np.ndarray | None]] = []
        for idx, spec in enumerate(specs_list):
            if spec[0] == "ry":
                if rho is None:
                    raise RuntimeError("Missing replay density matrix during DM backprop")
                q = int(spec[1])
                coeff = float(spec[2])
                gate: ansatz.Gate = ("ry", q, coeff * theta_val)
                _apply_1q_gate_dm(rho, gate, self.n_q, adjoint=False)
                if idx < last_ry:
                    rho_after_u: np.ndarray | None = rho.copy()
                    _depolarize_1q_dm(rho, q, p_1q, self.n_q)
                else:
                    # rho is never read again after the final RY gate in this slice.
                    rho_after_u = rho
                gate_trace.append((gate, coeff, rho_after_u))
            else:
                if rho is not None and idx < last_ry:
                    _apply_noisy_gate_dm(rho, spec, p_2q, self.n_q)
                gate_trace.append((spec, 0.0, None))

        g_acc = 0.0
        for gate, coeff, rho_after_u in reversed(gate_trace):
            if gate[0] == "cx":
                _depolarize_2q_dm(lam, int(gate[1]), int(gate[2]), p_2q, self.n_q)
                _apply_cx_dm(lam, int(gate[1]), int(gate[2]), self.n_q)
            else:
                _depolarize_1q_dm(lam, int(gate[1]), p_1q, self.n_q)
                if gate[0] == "ry" and coeff != 0.0:
                    if rho_after_u is None:
                        raise RuntimeError("Missing post-unitary RY snapshot during DM backprop")
                    g_acc += coeff * _dm_ry_deriv(lam, rho_after_u, int(gate[1]), self.n_q)
                _apply_1q_gate_dm(lam, gate, self.n_q, adjoint=True)
        return g_acc

    def shifted_energy_and_grad(self, theta: Sequence[float], p_2q: float) -> tuple[float, np.ndarray]:
        """Exact shifted noisy objective (Tr(rho (H_obj - c_I I))) and checkpointed CPTP adjoint gradient.

        Checkpoints rho at ParamGroup boundaries when total checkpoint RAM fits in 32 MiB
        (cas4 8q, replaying one full group at a time with <= 24 RY snapshots), or at
        O(sqrt(n_params)) segment boundaries otherwise (replaying one primitive at a time with
        <= 8 RY snapshots to prevent OOM at 9-10 qubits).
        """
        n_params = self.spec.n_params
        rho = self._init_zero_dm()
        for gate in self.spec.hf_prep_gates:
            _apply_noisy_gate_dm(rho, gate, p_2q, self.n_q)

        rho_bytes = self.dim * self.dim * 8
        stride = 1 if (n_params * rho_bytes <= _DM_CKPT_BUDGET_BYTES) else max(1, math.isqrt(n_params))

        seg_ckpts: dict[int, np.ndarray] = {}
        for p_idx, (val, group) in enumerate(zip(theta, self.spec.param_groups)):
            if p_idx % stride == 0:
                seg_ckpts[p_idx] = rho.copy()
            _apply_noisy_group_dm(rho, group, float(val), p_2q, self.n_q)

        val_shifted = float(np.sum(self._H_obj_shifted * rho))
        lam = self._lam_init.copy()
        grad = np.zeros(n_params, dtype=np.float64)

        seg_starts = sorted(seg_ckpts.keys(), reverse=True)
        for seg_start in seg_starts:
            seg_end = min(n_params, seg_start + stride)
            rho_seg = seg_ckpts.pop(seg_start)
            if stride == 1:
                group_starts = [rho_seg]
            else:
                group_starts = []
                cur_seg = rho_seg
                for p_idx in range(seg_start, seg_end):
                    group_starts.append(cur_seg.copy())
                    if p_idx + 1 < seg_end:
                        _apply_noisy_group_dm(
                            cur_seg, self.spec.param_groups[p_idx], float(theta[p_idx]), p_2q, self.n_q
                        )

            for offset in range(seg_end - seg_start - 1, -1, -1):
                p_idx = seg_start + offset
                group = self.spec.param_groups[p_idx]
                th = float(theta[p_idx])
                rho_g = group_starts[offset]
                if stride == 1:
                    # Single replay per group (no extra primitive-start replay); <= 12 MiB on cas4.
                    grad[p_idx] = self._backprop_gate_specs(
                        lam,
                        rho_g,
                        (spec for prim in group.primitives for spec in prim.gate_specs),
                        th,
                        p_2q,
                    )
                    continue
                # For large n_qubits (e.g., 10q), replay primitive-by-primitive to cap peak RY snapshots at 8.
                prim_starts: list[np.ndarray] = [rho_g]
                if len(group.primitives) > 1:
                    cur_g = rho_g.copy()
                    for prim in group.primitives[:-1]:
                        for gate_i in prim.compile_gates(th):
                            _apply_noisy_gate_dm(cur_g, gate_i, p_2q, self.n_q)
                        prim_starts.append(cur_g.copy())

                g_acc = 0.0
                for prim, rho_p in zip(reversed(group.primitives), reversed(prim_starts)):
                    g_acc += self._backprop_gate_specs(lam, rho_p, prim.gate_specs, th, p_2q)
                grad[p_idx] = g_acc
        return val_shifted, grad

    def energy_and_grad(self, theta: Sequence[float], p_2q: float) -> tuple[float, np.ndarray]:
        val_shifted, grad = self.shifted_energy_and_grad(theta, p_2q)
        return val_shifted + self.identity_coeff, grad

    def optimize_noisy(
        self, theta0: np.ndarray, p_2q: float = PRIMARY_P2Q, maxiter: int = 60
    ) -> dict[str, Any]:
        t_wall0 = time.perf_counter()
        t_cpu0 = time.process_time()

        # Optimize pre-shifted objective directly so L-BFGS-B ftol checks avoid -538 Ha cancellation.
        def _shifted_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            return self.shifted_energy_and_grad(x, p_2q)

        res = minimize(
            _shifted_obj,
            np.asarray(theta0, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-4, "ftol": 1e-8, "maxiter": maxiter},
        )
        t_wall = time.perf_counter() - t_wall0
        t_cpu = time.process_time() - t_cpu0
        metrics, rho = self.evaluate_noisy(res.x, p_2q)
        grad_inf = float(np.max(np.abs(res.jac))) if res.jac is not None and len(res.jac) > 0 else 0.0
        return {
            "theta": [float(x) for x in res.x],
            "metrics": metrics,
            "rho": rho,
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "status": int(res.status),
            "grad_inf_norm": grad_inf,
            "converged": bool(res.success),
            "message": str(res.message),
            "wall_time_s": float(t_wall),
            "cpu_time_s": float(t_cpu),
        }


# --- Dense Real float64 Full-2^n Gate & Primitive Kernels (single full-space execution path) --


def apply_gate_dense(psi: np.ndarray, gate: ansatz.Gate, n_q: int, adjoint: bool = False) -> None:
    """In-place exact real elementary gate ('x', 'h', 'ry', 'cx') on dense 2^n float64 vector."""
    kind = gate[0]
    if kind == "cx":
        c, t = int(gate[1]), int(gate[2])
        hi, lo = (c, t) if c > t else (t, c)
        a = 1 << (n_q - 1 - hi)
        m = 1 << (hi - lo - 1)
        b = 1 << lo
        V = psi.reshape(a, 2, m, 2, b)
        if c > t:
            tmp = V[:, 1, :, 0, :].copy()
            V[:, 1, :, 0, :] = V[:, 1, :, 1, :]
            V[:, 1, :, 1, :] = tmp
        else:
            tmp = V[:, 0, :, 1, :].copy()
            V[:, 0, :, 1, :] = V[:, 1, :, 1, :]
            V[:, 1, :, 1, :] = tmp
        return
    q = int(gate[1])
    a = 1 << (n_q - 1 - q)
    b = 1 << q
    V = psi.reshape(a, 2, b)
    if kind == "x":
        tmp = V[:, 0, :].copy()
        V[:, 0, :] = V[:, 1, :]
        V[:, 1, :] = tmp
        return
    if kind == "h":
        v0 = V[:, 0, :].copy()
        v1 = V[:, 1, :].copy()
        V[:, 0, :] = _INV_SQRT2 * (v0 + v1)
        V[:, 1, :] = _INV_SQRT2 * (v0 - v1)
        return
    if kind == "ry":
        angle = -float(gate[2]) if adjoint else float(gate[2])
        c, s = math.cos(0.5 * angle), math.sin(0.5 * angle)
        v0 = V[:, 0, :].copy()
        v1 = V[:, 1, :].copy()
        V[:, 0, :] = c * v0 - s * v1
        V[:, 1, :] = s * v0 + c * v1
        return
    raise ValueError(f"Unsupported dense gate: {gate!r}")


def apply_circuit_dense(psi: np.ndarray, gates: Sequence[ansatz.Gate], n_q: int) -> np.ndarray:
    """Apply a gate sequence in place on a copy of dense 2^n float64 statevector psi."""
    out = np.asarray(psi, dtype=np.float64).copy()
    for gate in gates:
        apply_gate_dense(out, gate, n_q, adjoint=False)
    return out


def _ry_deriv_dot_dense(lam: np.ndarray, psi_after: np.ndarray, q: int, n_q: int) -> float:
    """Return <lam | d(RY(a))/da | psi_before> = 0.5 * <lam | M_{Y,q} | psi_after>."""
    a = 1 << (n_q - 1 - q)
    b = 1 << q
    L = lam.reshape(a, 2, b)
    P = psi_after.reshape(a, 2, b)
    return 0.5 * float(np.sum(L[:, 1, :] * P[:, 0, :]) - np.sum(L[:, 0, :] * P[:, 1, :]))


def apply_real_pauli_dense(
    psi: np.ndarray, qubits: Sequence[int], code: int, n_q: int, adjoint: bool = False
) -> None:
    """In-place exact real Pauli factor R(P) = (-i)^y_count * P (and R(P)^T when adjoint=True).

    Because every circuit gate is real orthogonal, dropping the scalar global phase i^y_count
    keeps every trajectory strictly real float64 while preserving every Hermitian expectation
    <psi|O|psi> and exact adjoint backpropagation (with R(P)^T = (-1)^y_count * R(P)).
    """
    c = int(code)
    y_count = 0
    for q in reversed(qubits):
        c, digit = divmod(c, 4)
        if digit == 0:
            continue
        a = 1 << (n_q - 1 - q)
        b = 1 << q
        V = psi.reshape(a, 2, b)
        if digit in (2, 3):  # Z or Y: negate |1> before flipping bit
            V[:, 1, :] *= -1.0
        if digit in (1, 2):  # X or Y: swap |0> and |1>
            tmp = V[:, 0, :].copy()
            V[:, 0, :] = V[:, 1, :]
            V[:, 1, :] = tmp
        if digit == 2:
            y_count += 1
    if adjoint and (y_count & 1):
        psi *= -1.0


def primitive_dense_table(
    prim: ansatz.ExcitationPrimitive, basis: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, float | np.ndarray]:
    """Precompute active dense pairs (ia, ib, eff_sgn) for one ExcitationPrimitive across 2^n."""
    if basis is None:
        basis = np.arange(1 << prim.n_qubits, dtype=np.int64)
    ia = np.flatnonzero(
        ((basis & prim.src_mask) == prim.src_mask) & ((basis & prim.dst_mask) == 0)
    ).astype(np.int32)
    ib = (ia ^ prim.flip_mask).astype(np.int32)
    if prim.parity_mask == 0:
        sgn: float | np.ndarray = float(prim.sign)
    else:
        sgn = float(prim.sign) * ansatz.pauli_z_signs(ia.astype(np.int64), prim.parity_mask, prim.n_qubits)
    return ia, ib, sgn


def apply_primitive_dense(
    psi: np.ndarray, ia: np.ndarray, ib: np.ndarray, sgn: float | np.ndarray, phi: float
) -> None:
    """In-place exact dense 2^n excitation shortcut on precomputed active pairs (ia, ib, sgn)."""
    c, s = math.cos(phi), math.sin(phi)
    if abs(s) <= 1e-15 and c > 0.0:
        return
    # Fancy indexing on 1D NumPy arrays always returns fresh copies (no redundant .copy()).
    va = psi[ia]
    vb = psi[ib]
    psi[ia] = c * va - s * sgn * vb
    psi[ib] = s * sgn * va + c * vb


def _primitive_deriv_and_reverse_dense(
    cur: np.ndarray,
    lam: np.ndarray,
    ia: np.ndarray,
    ib: np.ndarray,
    sgn: float | np.ndarray,
    scale: float,
    theta_val: float,
) -> float:
    """Fused adjoint derivative and in-place inverse primitive rotation on (cur, lam)."""
    va_c = cur[ia]
    vb_c = cur[ib]
    va_l = lam[ia]
    vb_l = lam[ib]
    if isinstance(sgn, float):
        grad_contrib = float(scale * sgn * (float(np.dot(vb_l, va_c)) - float(np.dot(va_l, vb_c))))
    else:
        grad_contrib = float(scale * np.sum(sgn * (vb_l * va_c - va_l * vb_c)))
    neg_phi = -scale * theta_val
    c, s = math.cos(neg_phi), math.sin(neg_phi)
    if abs(s) > 1e-15 or c <= 0.0:
        s_sgn = s * sgn
        cur[ia] = c * va_c - s_sgn * vb_c
        cur[ib] = s_sgn * va_c + c * vb_c
        lam[ia] = c * va_l - s_sgn * vb_l
        lam[ib] = s_sgn * va_l + c * vb_l
    return grad_contrib


# --- Zero-Truncated Conditioned Gate-Error Sampler --------------------------------------------


def _sample_pos_binomial(n: int, p: float, count: int, rng: np.random.Generator) -> np.ndarray:
    """Exact draws from Binomial(n, p) conditioned on k >= 1 (zero rejection loops)."""
    if n <= 0 or p <= 0.0:
        raise ValueError(f"Cannot sample positive binomial with n={n}, p={p}")
    if p >= 1.0:
        return np.full(count, n, dtype=np.int64)
    denom = -math.expm1(n * math.log1p(-p))
    pmf: list[float] = []
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_n_fact = math.lgamma(n + 1)
    cum = 0.0
    k = 1
    while k <= n:
        log_pk = log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q
        pk = math.exp(log_pk) / denom
        pmf.append(pk)
        cum += pk
        if cum >= 1.0 - 1e-15 and k >= max(10, int(n * p + 12.0 * math.sqrt(max(1.0, n * p)))):
            break
        k += 1
    cdf = np.cumsum(np.asarray(pmf, dtype=np.float64))
    cdf[-1] = 1.0
    u = rng.random(size=count)
    return (np.searchsorted(cdf, u, side="right") + 1).astype(np.int64)


@dataclass(frozen=True)
class FaultPattern:
    """One conditioned-on-error Pauli fault assignment across elementary gates."""

    errors: dict[int, int]  # global_gate_index -> pauli_code (1..15 for cx, 1..3 for 1Q)
    first_block: int


def sample_fault_table(
    two_gate_ids: Sequence[int],
    one_gate_ids: Sequence[int],
    block_begins: Sequence[int],
    p_2q: float,
    count: int,
    rng: np.random.Generator,
) -> tuple[float, list[FaultPattern]]:
    """Sample ``count`` exact conditioned-on-error fault patterns and return (p_0, patterns)."""
    n2 = len(two_gate_ids)
    n1 = len(one_gate_ids)
    p1 = float(p_2q) * ONE_QUBIT_ERROR_RATIO
    if p_2q <= 0.0 or (n2 == 0 and n1 == 0):
        return 1.0, []
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive int when p_2q > 0, got {count!r}")

    log_p0_2 = n2 * math.log1p(-p_2q)
    log_p0_1 = n1 * math.log1p(-p1)
    p0 = math.exp(log_p0_2 + log_p0_1)
    q_any = -math.expm1(log_p0_2 + log_p0_1)
    q_two = -math.expm1(log_p0_2)
    prob_two_pos = q_two / q_any if q_any > 0.0 else 0.0

    has_two = rng.random(size=count) < prob_two_pos
    n_with_two = int(np.sum(has_two))
    n_only_one = count - n_with_two

    k2_arr = np.zeros(count, dtype=np.int64)
    k1_arr = np.zeros(count, dtype=np.int64)
    if n_with_two > 0:
        k2_arr[has_two] = _sample_pos_binomial(n2, p_2q, n_with_two, rng)
        k1_arr[has_two] = rng.binomial(n1, p1, size=n_with_two)
    if n_only_one > 0:
        k1_arr[~has_two] = _sample_pos_binomial(n1, p1, n_only_one, rng)

    two_arr = np.asarray(two_gate_ids, dtype=np.int64)
    one_arr = np.asarray(one_gate_ids, dtype=np.int64)
    patterns: list[FaultPattern] = []
    for k2, k1 in zip(k2_arr.tolist(), k1_arr.tolist()):
        errors: dict[int, int] = {}
        if k2 > 0:
            chosen2 = rng.choice(n2, size=k2, replace=False)
            codes2 = rng.integers(1, 16, size=k2).tolist()
            for idx_g, code in zip(chosen2.tolist(), codes2):
                errors[int(two_arr[idx_g])] = int(code)
        if k1 > 0:
            chosen1 = rng.choice(n1, size=k1, replace=False)
            codes1 = rng.integers(1, 4, size=k1).tolist()
            for idx_g, code in zip(chosen1.tolist(), codes1):
                errors[int(one_arr[idx_g])] = int(code)
        first_gate = min(errors)
        first_block = bisect_right(block_begins, first_gate) - 1
        patterns.append(FaultPattern(errors=errors, first_block=first_block))
    return p0, patterns


# --- Rao-Blackwellized Block-Shortcut Dense Trajectory Engine (cas6 / cas8 & cas4 xcheck) -----


@dataclass(frozen=True)
class _CircuitBlock:
    param_idx: int  # -1 for HF prep block, 0..n_params-1 for excitation primitives
    primitive: ansatz.ExcitationPrimitive | None
    dense_table: tuple[np.ndarray, np.ndarray, float | np.ndarray] | None
    gate_specs: tuple[ansatz.GateSpec, ...]
    begin_gate: int
    end_gate: int


def _gate_qubits(gate: ansatz.Gate) -> tuple[int, ...]:
    return (int(gate[1]), int(gate[2])) if gate[0] == "cx" else (int(gate[1]),)


class BlockShortcutTrajectoryEngine:
    """Rao-Blackwellized gate-by-gate local depolarizing trajectory engine on dense 2^n float64."""

    def __init__(
        self,
        spec: ansatz.AnsatzSpec,
        jw_obj: dict[str, Any],
        p_ro: float = PRIMARY_P_RO,
        operators: TrajectoryOperators | None = None,
    ) -> None:
        self.spec = spec
        self.n_q = spec.n_qubits
        self.dim = 1 << self.n_q
        self.p_ro = float(p_ro)

        ops = (
            build_trajectory_operators(jw_obj, spec.n_orb, p_ro=self.p_ro)
            if operators is None
            else operators
        )
        if ops.n_qubits != self.n_q or ops.h_shifted_csr.shape != (self.dim, self.dim):
            raise ValueError(
                f"Injected TrajectoryOperators dimension mismatch: expected n_qubits={self.n_q} "
                f"(shape {(self.dim, self.dim)}), got n_qubits={ops.n_qubits} (shape {ops.h_shifted_csr.shape})"
            )
        if not math.isclose(ops.p_ro, self.p_ro, rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(
                f"Injected TrajectoryOperators p_ro mismatch: expected {self.p_ro}, got {ops.p_ro}"
            )
        self._h_const = ops.h_const
        self._h_raw_const = ops.h_raw_const
        self._s2_const = ops.s2_const
        self._h_shifted_csr = ops.h_shifted_csr
        self._h_raw_shifted_csr = ops.h_raw_shifted_csr
        self._s2_shifted_csr = ops.s2_shifted_csr
        self._obj_const = self._h_const + (
            spec.spin_penalty * self._s2_const if spec.use_spin_penalty else 0.0
        )

        # Precompute unique dense (ia, ib, sgn) tables once per distinct (src, dst) excitation.
        basis = np.arange(self.dim, dtype=np.int64)
        dense_tables: dict[
            tuple[tuple[int, ...], tuple[int, ...]], tuple[np.ndarray, np.ndarray, float | np.ndarray]
        ] = {}

        blocks: list[_CircuitBlock] = []
        two_ids: list[int] = []
        one_ids: list[int] = []
        cursor = 0

        def _register(
            param_idx: int, prim: ansatz.ExcitationPrimitive | None, gspecs: tuple[ansatz.GateSpec, ...]
        ) -> None:
            nonlocal cursor
            begin = cursor
            for g in gspecs:
                if g[0] == "cx":
                    two_ids.append(cursor)
                else:
                    one_ids.append(cursor)
                cursor += 1
            dtable: tuple[np.ndarray, np.ndarray, float | np.ndarray] | None = None
            if prim is not None:
                dkey = (prim.src, prim.dst)
                dtable = dense_tables.get(dkey)
                if dtable is None:
                    dtable = primitive_dense_table(prim, basis=basis)
                    dense_tables[dkey] = dtable
            blocks.append(
                _CircuitBlock(
                    param_idx=param_idx,
                    primitive=prim,
                    dense_table=dtable,
                    gate_specs=gspecs,
                    begin_gate=begin,
                    end_gate=cursor,
                )
            )

        _register(-1, None, spec.hf_prep_gates)
        for p_idx, group in enumerate(spec.param_groups):
            for prim in group.primitives:
                _register(p_idx, prim, prim.gate_specs)

        self.blocks = tuple(blocks)
        self.block_begins = tuple(b.begin_gate for b in self.blocks)
        self.two_gate_ids = tuple(two_ids)
        self.one_gate_ids = tuple(one_ids)
        self.zero_vec = np.zeros(self.dim, dtype=np.float64)
        self.zero_vec[0] = 1.0

    def _apply_obj_shifted(self, vec: np.ndarray) -> np.ndarray:
        out = self._h_shifted_csr @ vec
        if self.spec.use_spin_penalty:
            out = out + self.spec.spin_penalty * (self._s2_shifted_csr @ vec)
        return out

    def _expect_all(self, vec: np.ndarray) -> tuple[float, float, float]:
        e_rem = self._h_const + float(np.dot(vec, self._h_shifted_csr @ vec))
        e_raw = self._h_raw_const + float(np.dot(vec, self._h_raw_shifted_csr @ vec))
        s2 = self._s2_const + float(np.dot(vec, self._s2_shifted_csr @ vec))
        return e_rem, e_raw, s2

    def _forward_ideal_checkpoints(
        self, theta: Sequence[float], needed_blocks: set[int]
    ) -> tuple[dict[int, np.ndarray], np.ndarray]:
        """Run one forward ideal pass, saving copies ONLY at requested first_block indices."""
        saved: dict[int, np.ndarray] = {}
        cur = self.zero_vec.copy()
        for b_idx, blk in enumerate(self.blocks):
            if b_idx in needed_blocks:
                saved[b_idx] = cur.copy()
            if blk.primitive is not None and blk.dense_table is not None:
                ia, ib, sgn = blk.dense_table
                apply_primitive_dense(cur, ia, ib, sgn, blk.primitive.scale * float(theta[blk.param_idx]))
            else:
                for gate in blk.gate_specs:
                    apply_gate_dense(cur, gate, self.n_q, adjoint=False)
        return saved, cur

    def _evolve_fault_trajectory(
        self,
        theta: Sequence[float],
        saved_ideal: dict[int, np.ndarray],
        pattern: FaultPattern,
    ) -> np.ndarray:
        """Evolve one conditioned-on-error trajectory starting from its first hit block."""
        cur = saved_ideal[pattern.first_block].copy()
        errors = pattern.errors
        for b_idx in range(pattern.first_block, len(self.blocks)):
            blk = self.blocks[b_idx]
            has_err = any(blk.begin_gate <= g < blk.end_gate for g in errors)
            if not has_err and blk.primitive is not None and blk.dense_table is not None:
                ia, ib, sgn = blk.dense_table
                apply_primitive_dense(cur, ia, ib, sgn, blk.primitive.scale * float(theta[blk.param_idx]))
            else:
                th = 0.0 if blk.param_idx < 0 else float(theta[blk.param_idx])
                gates = (
                    blk.gate_specs
                    if blk.primitive is None
                    else ansatz.instantiate_gate_specs(blk.gate_specs, th)
                )
                for g_num, gate in enumerate(gates, blk.begin_gate):
                    apply_gate_dense(cur, gate, self.n_q, adjoint=False)
                    if g_num in errors:
                        apply_real_pauli_dense(cur, _gate_qubits(gate), errors[g_num], self.n_q, adjoint=False)
        return cur

    def evaluate_noisy(
        self,
        theta: Sequence[float],
        p_2q: float,
        seed: int,
        n_traj: int,
        qwc_callback: Callable[[np.ndarray], None] | None = None,
    ) -> tuple[dict[str, float], np.ndarray]:
        """Evaluate Rao-Blackwellized local depolarizing expectations and Monte Carlo SEs.

        If ``qwc_callback`` is provided, calls ``qwc_callback(psi)`` on each error trajectory
        so QWC ensemble expectations accumulate on the fly.
        """
        if p_2q <= 0.0:
            _, ideal_vec = self._forward_ideal_checkpoints(theta, set())
            e_id, e_raw_id, s2_id = self._expect_all(ideal_vec)
            obj_id = e_id + (self.spec.spin_penalty * s2_id if self.spec.use_spin_penalty else 0.0)
            return (
                {
                    "p_zero_error": 1.0,
                    "n_error_trajectories": 0,
                    "energy_rem_ha": e_id,
                    "energy_rem_se_ha": 0.0,
                    "energy_raw_ha": e_raw_id,
                    "energy_raw_se_ha": 0.0,
                    "readout_bias_mha": (e_raw_id - e_id) * 1000.0,
                    "s_squared": s2_id,
                    "s_squared_se": 0.0,
                    "objective_ha": obj_id,
                },
                ideal_vec,
            )

        if isinstance(n_traj, bool) or not isinstance(n_traj, int) or n_traj < 1:
            raise ValueError(f"n_traj must be a positive int when p_2q > 0, got {n_traj!r}")

        rng = np.random.default_rng(int(seed))
        p0, patterns = sample_fault_table(
            self.two_gate_ids, self.one_gate_ids, self.block_begins, p_2q, n_traj, rng
        )
        needed = {pat.first_block for pat in patterns}
        saved_ideal, ideal_vec = self._forward_ideal_checkpoints(theta, needed)
        e_id, e_raw_id, s2_id = self._expect_all(ideal_vec)

        e_err = np.empty(n_traj, dtype=np.float64)
        e_raw_err = np.empty(n_traj, dtype=np.float64)
        s2_err = np.empty(n_traj, dtype=np.float64)

        for idx, pat in enumerate(patterns):
            vec = self._evolve_fault_trajectory(theta, saved_ideal, pat)
            e_err[idx], e_raw_err[idx], s2_err[idx] = self._expect_all(vec)
            if qwc_callback is not None:
                qwc_callback(vec)

        w_err = 1.0 - p0
        inv_sqrt_m = 1.0 / math.sqrt(n_traj)
        e_rem = p0 * e_id + w_err * float(np.mean(e_err))
        e_rem_se = w_err * float(np.std(e_err, ddof=1)) * inv_sqrt_m if n_traj > 1 else 0.0
        e_raw = p0 * e_raw_id + w_err * float(np.mean(e_raw_err))
        e_raw_se = w_err * float(np.std(e_raw_err, ddof=1)) * inv_sqrt_m if n_traj > 1 else 0.0
        s2 = p0 * s2_id + w_err * float(np.mean(s2_err))
        s2_se = w_err * float(np.std(s2_err, ddof=1)) * inv_sqrt_m if n_traj > 1 else 0.0
        obj = e_rem + (self.spec.spin_penalty * s2 if self.spec.use_spin_penalty else 0.0)

        return (
            {
                "p_zero_error": float(p0),
                "n_error_trajectories": int(n_traj),
                "energy_rem_ha": float(e_rem),
                "energy_rem_se_ha": float(e_rem_se),
                "energy_raw_ha": float(e_raw),
                "energy_raw_se_ha": float(e_raw_se),
                "readout_bias_mha": float((e_raw - e_rem) * 1000.0),
                "s_squared": float(s2),
                "s_squared_se": float(s2_se),
                "objective_ha": float(obj),
            },
            ideal_vec,
        )

    def crn_shifted_energy_and_grad(
        self,
        theta: Sequence[float],
        p0: float,
        patterns: Sequence[FaultPattern],
    ) -> tuple[float, np.ndarray]:
        """Exact shifted value (<H_obj - _obj_const I>) and reverse-mode adjoint gradient of CRN objective."""
        if p0 < 1.0 and not patterns:
            raise ValueError("patterns must be non-empty when p0 < 1.0")
        n_blocks = len(self.blocks)
        needed = {pat.first_block for pat in patterns} if (patterns and p0 < 1.0) else set()
        saved_ideal, ideal_vec = self._forward_ideal_checkpoints(theta, needed)

        H_id = self._apply_obj_shifted(ideal_vec)
        e_id = float(np.dot(ideal_vec, H_id))
        val_shifted = p0 * e_id
        grad = np.zeros(self.spec.n_params, dtype=np.float64)

        prefix_adjoints: dict[int, np.ndarray] = {n_blocks: (2.0 * p0) * H_id}

        if patterns and p0 < 1.0:
            w_m = (1.0 - p0) / len(patterns)
            for pat in patterns:
                errors = pat.errors
                cur = saved_ideal[pat.first_block].copy()
                hit_blocks: set[int] = set()
                for b_idx in range(pat.first_block, n_blocks):
                    blk = self.blocks[b_idx]
                    has_err = any(blk.begin_gate <= g < blk.end_gate for g in errors)
                    if not has_err and blk.primitive is not None and blk.dense_table is not None:
                        ia, ib, sgn = blk.dense_table
                        apply_primitive_dense(cur, ia, ib, sgn, blk.primitive.scale * float(theta[blk.param_idx]))
                    else:
                        hit_blocks.add(b_idx)
                        th = 0.0 if blk.param_idx < 0 else float(theta[blk.param_idx])
                        gates = (
                            blk.gate_specs
                            if blk.primitive is None
                            else ansatz.instantiate_gate_specs(blk.gate_specs, th)
                        )
                        for g_num, gate in enumerate(gates, blk.begin_gate):
                            apply_gate_dense(cur, gate, self.n_q, adjoint=False)
                            if g_num in errors:
                                apply_real_pauli_dense(
                                    cur, _gate_qubits(gate), errors[g_num], self.n_q, adjoint=False
                                )

                H_m = self._apply_obj_shifted(cur)
                val_shifted += w_m * float(np.dot(cur, H_m))
                lam = (2.0 * w_m) * H_m

                for b_idx in range(n_blocks - 1, pat.first_block - 1, -1):
                    blk = self.blocks[b_idx]
                    if b_idx not in hit_blocks and blk.primitive is not None and blk.dense_table is not None:
                        ia, ib, sgn = blk.dense_table
                        grad[blk.param_idx] += _primitive_deriv_and_reverse_dense(
                            cur, lam, ia, ib, sgn, blk.primitive.scale, float(theta[blk.param_idx])
                        )
                    else:
                        th = 0.0 if blk.param_idx < 0 else float(theta[blk.param_idx])
                        for offset in range(len(blk.gate_specs) - 1, -1, -1):
                            spec = blk.gate_specs[offset]
                            g_num = blk.begin_gate + offset
                            if spec[0] == "ry":
                                coeff = float(spec[2])
                                gate = ("ry", int(spec[1]), coeff * th)
                            else:
                                coeff = 0.0
                                gate = spec
                            if g_num in errors:
                                apply_real_pauli_dense(
                                    cur, _gate_qubits(gate), errors[g_num], self.n_q, adjoint=True
                                )
                                apply_real_pauli_dense(
                                    lam, _gate_qubits(gate), errors[g_num], self.n_q, adjoint=True
                                )
                            if gate[0] == "ry" and coeff != 0.0:
                                # Reversing the error Pauli restores cur to the exact post-RY state.
                                grad[blk.param_idx] += coeff * _ry_deriv_dot_dense(
                                    lam, cur, int(gate[1]), self.n_q
                                )
                            apply_gate_dense(cur, gate, self.n_q, adjoint=True)
                            apply_gate_dense(lam, gate, self.n_q, adjoint=True)

                if pat.first_block in prefix_adjoints:
                    prefix_adjoints[pat.first_block] += lam
                else:
                    prefix_adjoints[pat.first_block] = lam

        # Single shared error-free backward sweep reversing ideal_vec and lam_acc in lockstep (O(1) RAM).
        lam_acc = prefix_adjoints.pop(n_blocks)
        ideal_rev = ideal_vec
        for b_idx in range(n_blocks - 1, -1, -1):
            blk = self.blocks[b_idx]
            if blk.primitive is not None and blk.dense_table is not None:
                ia, ib, sgn = blk.dense_table
                grad[blk.param_idx] += _primitive_deriv_and_reverse_dense(
                    ideal_rev, lam_acc, ia, ib, sgn, blk.primitive.scale, float(theta[blk.param_idx])
                )
            else:
                for gate in reversed(blk.gate_specs):
                    apply_gate_dense(ideal_rev, gate, self.n_q, adjoint=True)
                    apply_gate_dense(lam_acc, gate, self.n_q, adjoint=True)
            if b_idx in prefix_adjoints:
                lam_acc += prefix_adjoints[b_idx]

        return float(val_shifted), grad

    def crn_energy_and_grad(
        self,
        theta: Sequence[float],
        p0: float,
        patterns: Sequence[FaultPattern],
    ) -> tuple[float, np.ndarray]:
        """Exact value and reverse-mode adjoint gradient of the Rao-Blackwellized CRN objective."""
        val_shifted, grad = self.crn_shifted_energy_and_grad(theta, p0, patterns)
        return val_shifted + self._obj_const, grad

    def optimize_noisy_crn(
        self,
        theta0: np.ndarray,
        p_2q: float,
        crn_seed: int,
        eval_seed: int,
        n_opt_traj: int,
        n_eval_traj: int,
        maxiter: int = 40,
        qwc_callback: Callable[[np.ndarray], None] | None = None,
    ) -> dict[str, Any]:
        """Optimize with fixed CRN fault patterns, then verify on an independent trajectory batch."""
        t_wall0 = time.perf_counter()
        t_cpu0 = time.process_time()
        rng = np.random.default_rng(int(crn_seed))
        p0, patterns = sample_fault_table(
            self.two_gate_ids, self.one_gate_ids, self.block_begins, p_2q, n_opt_traj, rng
        )

        # Optimize pre-shifted CRN objective directly to avoid ~ -538 Ha cancellation in L-BFGS-B.
        def _shifted_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            return self.crn_shifted_energy_and_grad(x, p0, patterns)

        res = minimize(
            _shifted_obj,
            np.asarray(theta0, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-4, "ftol": 1e-8, "maxiter": maxiter},
        )
        t_opt_wall = time.perf_counter() - t_wall0
        t_opt_cpu = time.process_time() - t_cpu0

        metrics, ideal_vec = self.evaluate_noisy(
            res.x, p_2q, seed=eval_seed, n_traj=n_eval_traj, qwc_callback=qwc_callback
        )
        t_wall = time.perf_counter() - t_wall0
        t_cpu = time.process_time() - t_cpu0
        grad_inf = float(np.max(np.abs(res.jac))) if res.jac is not None and len(res.jac) > 0 else 0.0
        return {
            "theta": [float(x) for x in res.x],
            "metrics": metrics,
            "ideal_vec": ideal_vec,
            "crn_objective_ha": float(res.fun + self._obj_const),
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "status": int(res.status),
            "grad_inf_norm": grad_inf,
            "converged": bool(res.success),
            "message": str(res.message),
            "opt_wall_time_s": float(t_opt_wall),
            "opt_cpu_time_s": float(t_opt_cpu),
            "wall_time_s": float(t_wall),
            "cpu_time_s": float(t_cpu),
        }
