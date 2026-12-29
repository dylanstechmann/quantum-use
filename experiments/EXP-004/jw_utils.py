#!/usr/bin/env python3
"""Exact Jordan-Wigner fermion-to-qubit conversion and Fock-sector Pauli verification.

Uses blocked spin-orbital ordering:
  - qubits 0 .. n_orb - 1       : alpha spin-orbitals (spatial orbitals 0 .. n_orb - 1)
  - qubits n_orb .. 2*n_orb - 1 : beta  spin-orbitals (spatial orbitals 0 .. n_orb - 1)

Bit convention for basis integer z in 0 .. 2^(2*n_orb) - 1:
  - qubit q occupies bit q: occ_q = (z >> q) & 1.
  - Pauli-Z eigenvalue on |0> is +1 and on |1> is -1, so n_q = (I - Z_q) / 2.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

# Pauli multiplication table: (a, b) -> (phase, product)
# Encoded as 0=I, 1=X, 2=Y, 3=Z
_PAULI_CHARS = ("I", "X", "Y", "Z")
_CHAR_TO_INT = {"I": 0, "X": 1, "Y": 2, "Z": 3}

# For two single-qubit Paulis a, b in {0,1,2,3}: a * b = phase * c
_PAULI_MUL: dict[tuple[int, int], tuple[complex, int]] = {
    (0, 0): (1.0 + 0.0j, 0),
    (0, 1): (1.0 + 0.0j, 1),
    (0, 2): (1.0 + 0.0j, 2),
    (0, 3): (1.0 + 0.0j, 3),
    (1, 0): (1.0 + 0.0j, 1),
    (1, 1): (1.0 + 0.0j, 0),
    (1, 2): (1.0j, 3),
    (1, 3): (-1.0j, 2),
    (2, 0): (1.0 + 0.0j, 2),
    (2, 1): (-1.0j, 3),
    (2, 2): (1.0 + 0.0j, 0),
    (2, 3): (1.0j, 1),
    (3, 0): (1.0 + 0.0j, 3),
    (3, 1): (1.0j, 2),
    (3, 2): (-1.0j, 1),
    (3, 3): (1.0 + 0.0j, 0),
}


def _mul_pauli_words(
    w1: tuple[int, ...],
    w2: tuple[int, ...],
) -> tuple[complex, tuple[int, ...]]:
    phase = 1.0 + 0.0j
    out = [0] * len(w1)
    for i, (a, b) in enumerate(zip(w1, w2)):
        if a == 0:
            out[i] = b
        elif b == 0:
            out[i] = a
        else:
            p, c = _PAULI_MUL[(a, b)]
            phase *= p
            out[i] = c
    return phase, tuple(out)


def _mul_pauli_sums(
    s1: dict[tuple[int, ...], complex],
    s2: dict[tuple[int, ...], complex],
    tol: float = 1e-14,
) -> dict[tuple[int, ...], complex]:
    out: dict[tuple[int, ...], complex] = {}
    for w1, c1 in s1.items():
        if abs(c1) <= tol:
            continue
        for w2, c2 in s2.items():
            if abs(c2) <= tol:
                continue
            phase, w = _mul_pauli_words(w1, w2)
            out[w] = out.get(w, 0.0j) + c1 * c2 * phase
    return {w: c for w, c in out.items() if abs(c) > tol}


def _jw_ladder(n_qubits: int, q: int, creation: bool) -> dict[tuple[int, ...], complex]:
    """Return Jordan-Wigner Pauli sum for a_q^dagger (creation=True) or a_q."""
    wx = [0] * n_qubits
    wy = [0] * n_qubits
    for k in range(q):
        wx[k] = 3
        wy[k] = 3
    wx[q] = 1
    wy[q] = 2
    return {
        tuple(wx): 0.5 + 0.0j,
        tuple(wy): (-0.5j if creation else 0.5j),
    }


def word_to_sparse_str(word: tuple[int, ...]) -> str:
    """Serialize Pauli word as canonical sparse string (e.g. 'X0 Z1 X2') or 'I'."""
    parts = [f"{_PAULI_CHARS[p]}{q}" for q, p in enumerate(word) if p != 0]
    return " ".join(parts) if parts else "I"


def sparse_str_to_masks(pauli_str: str) -> tuple[int, int, int]:
    """Convert canonical sparse Pauli string to (x_mask, z_mask, y_count).

    Action on basis state |z>:
      P |z> = (-i)^(y_count) * (-1)^(popcount((z & z_mask))) * (i)^(y_bits_in_z... )
    Explicitly, with P = prod_q P_q:
      I|b> = |b>, X|b> = |1-b>, Z|b> = (-1)^b |b>, Y|b> = i * (-1)^b |1-b>.
    So P|z> = (i)^(y_count) * (-1)^(popcount(z & z_mask)) |z ^ x_mask>,
    where x_mask has 1s on X and Y qubits, and z_mask has 1s on Z and Y qubits.
    """
    if pauli_str == "I":
        return 0, 0, 0
    x_mask = 0
    z_mask = 0
    y_count = 0
    for token in pauli_str.split():
        op = token[0]
        q = int(token[1:])
        bit = 1 << q
        if op == "X":
            x_mask |= bit
        elif op == "Z":
            z_mask |= bit
        elif op == "Y":
            x_mask |= bit
            z_mask |= bit
            y_count += 1
        elif op != "I":
            raise ValueError(f"Unexpected Pauli token: {token!r}")
    return x_mask, z_mask, y_count


def spatial_integrals_to_jw(
    h1e: np.ndarray,
    eri_chem: np.ndarray,
    ecore: float,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Convert real spatial-orbital (h1e, chemist-notation eri, ecore) to Jordan-Wigner Pauli sum.

    Hamiltonian:
      H = ecore
          + sum_{p,q,sigma} h1e[p,q] a_{p,sigma}^dag a_{q,sigma}
          + 0.5 * sum_{p,q,r,s,sigma,tau} eri[p,r,q,s] a_{p,sigma}^dag a_{q,tau}^dag a_{s,tau} a_{r,sigma}
    """
    n_orb = int(h1e.shape[0])
    n_qubits = 2 * n_orb

    cre = [_jw_ladder(n_qubits, q, creation=True) for q in range(n_qubits)]
    ann = [_jw_ladder(n_qubits, q, creation=False) for q in range(n_qubits)]

    # Precompute all non-zero single-excitation products a_p^dag a_q
    one_body_ops: dict[tuple[int, int], dict[tuple[int, int] | tuple[int, ...], complex]] = {}
    for p in range(n_qubits):
        for q in range(n_qubits):
            one_body_ops[(p, q)] = _mul_pauli_sums(cre[p], ann[q])

    identity_word = (0,) * n_qubits
    accum: dict[tuple[int, ...], complex] = {identity_word: complex(ecore)}

    # One-body terms (both alpha and beta spins)
    for p in range(n_orb):
        for q in range(n_orb):
            val = float(h1e[p, q])
            if abs(val) <= tol:
                continue
            for spin_off in (0, n_orb):
                op = one_body_ops[(p + spin_off, q + spin_off)]
                for w, c in op.items():
                    accum[w] = accum.get(w, 0.0j) + val * c

    # Two-body terms:
    # 0.5 * sum_{p,q,r,s} eri[p,r,q,s] * (a_{p,s1}^dag a_{q,s2}^dag a_{s,s2} a_{r,s1})
    # Note: a_p^dag a_q^dag a_s a_r = (a_p^dag a_r)(a_q^dag a_s) - delta_{q,r} (a_p^dag a_s)
    # Using the normal-ordered identity reuses precomputed one_body_ops and avoids 4-way products.
    nz_indices = np.argwhere(np.abs(eri_chem) > tol)
    for p, r, q, s in nz_indices:
        coeff = 0.5 * float(eri_chem[p, r, q, s])
        p_i, r_i, q_i, s_i = int(p), int(r), int(q), int(s)
        for s1 in (0, n_orb):
            ps = p_i + s1
            rs = r_i + s1
            op_pr = one_body_ops[(ps, rs)]
            for s2 in (0, n_orb):
                qs = q_i + s2
                ss = s_i + s2
                if ps == qs or rs == ss:
                    continue
                prod = _mul_pauli_sums(op_pr, one_body_ops[(qs, ss)])
                for w, c in prod.items():
                    accum[w] = accum.get(w, 0.0j) + coeff * c
                if qs == rs:
                    for w, c in one_body_ops[(ps, ss)].items():
                        accum[w] = accum.get(w, 0.0j) - coeff * c

    # Keep only real coefficients (Hermitian real-integral Hamiltonian must have zero imaginary part).
    terms: list[list[Any]] = []
    max_imag = 0.0
    for w, c in accum.items():
        max_imag = max(max_imag, abs(c.imag))
        if abs(c.real) > tol:
            terms.append([word_to_sparse_str(w), float(c.real)])

    if max_imag > 1e-10:
        raise RuntimeError(f"Non-Hermitian imaginary residue in JW Hamiltonian: {max_imag:.3e}")

    terms.sort(key=lambda item: (0 if item[0] == "I" else 1, item[0]))
    identity_coeff = next((c for pstr, c in terms if pstr == "I"), 0.0)
    non_id_l1 = sum(abs(c) for pstr, c in terms if pstr != "I")
    total_l1 = sum(abs(c) for _, c in terms)

    return {
        "encoding": "jordan-wigner",
        "spin_orbital_ordering": "blocked_alpha_then_beta",
        "n_spatial_orbitals": n_orb,
        "n_qubits": n_qubits,
        "num_pauli_terms": len(terms),
        "identity_coeff": identity_coeff,
        "one_norm_non_identity": non_id_l1,
        "one_norm_total": total_l1,
        "max_pauli_weight": max((0 if pstr == "I" else len(pstr.split()) for pstr, _ in terms), default=0),
        "terms": terms,
    }


def fock_sector_basis(n_orb: int, n_alpha: int, n_beta: int) -> np.ndarray:
    """Return sorted computational-basis integers spanning the (n_alpha, n_beta) Fock sector."""
    alpha_masks = [sum(1 << q for q in comb) for comb in itertools.combinations(range(n_orb), n_alpha)]
    beta_masks = [sum(1 << (n_orb + q) for q in comb) for comb in itertools.combinations(range(n_orb), n_beta)]
    basis = [a | b for a in alpha_masks for b in beta_masks]
    basis.sort()
    return np.array(basis, dtype=np.int64)


def hf_bitstring_index(n_orb: int, n_alpha: int, n_beta: int) -> int:
    """Return computational-basis integer for the HF determinant (lowest n_alpha, n_beta orbitals occupied)."""
    z = 0
    for q in range(n_alpha):
        z |= 1 << q
    for q in range(n_beta):
        z |= 1 << (n_orb + q)
    return z


def build_fock_sector_matrix(
    jw_hamiltonian: dict[str, Any],
    n_alpha: int,
    n_beta: int,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble the exact sparse Hermitian matrix of a JW qubit Hamiltonian in the (n_alpha, n_beta) sector."""
    n_orb = int(jw_hamiltonian["n_spatial_orbitals"])
    basis = fock_sector_basis(n_orb, n_alpha, n_beta)
    dim = len(basis)
    basis_map = {int(z): i for i, z in enumerate(basis)}

    entries: dict[tuple[int, int], complex] = {}
    for pauli_str, coeff in jw_hamiltonian["terms"]:
        x_mask, z_mask, y_count = sparse_str_to_masks(pauli_str)
        # Global phase factor i^(y_count)
        y_phase = (1j) ** (y_count % 4)
        scaled = complex(coeff) * y_phase
        if x_mask == 0:
            # Purely diagonal term
            for col_idx, z in enumerate(basis):
                parity = (int(z) & z_mask).bit_count() & 1
                val = -scaled if parity else scaled
                key = (col_idx, col_idx)
                entries[key] = entries.get(key, 0.0j) + val
        else:
            for col_idx, z in enumerate(basis):
                z_int = int(z)
                target = z_int ^ x_mask
                row_idx = basis_map.get(target)
                if row_idx is None:
                    continue
                parity = (z_int & z_mask).bit_count() & 1
                val = -scaled if parity else scaled
                key = (row_idx, col_idx)
                entries[key] = entries.get(key, 0.0j) + val

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    max_imag = 0.0
    for (r, c), val in entries.items():
        max_imag = max(max_imag, abs(val.imag))
        if abs(val.real) > 1e-13:
            rows.append(r)
            cols.append(c)
            data.append(float(val.real))

    if max_imag > 1e-10:
        raise RuntimeError(f"Non-real matrix element in Fock-sector projection: {max_imag:.3e}")

    mat = csr_matrix((np.array(data, dtype=np.float64), (rows, cols)), shape=(dim, dim))
    return mat, basis


def build_s2_jw(n_orb: int, tol: float = 1e-12) -> dict[str, Any]:
    """Build exact total-spin squared operator S^2 = S_- S_+ + S_z(S_z + 1) in Jordan-Wigner form.

    Uses blocked spin-orbital ordering: alpha = 0..n_orb-1, beta = n_orb..2*n_orb-1.
    """
    n_qubits = 2 * n_orb
    cre = [_jw_ladder(n_qubits, q, creation=True) for q in range(n_qubits)]
    ann = [_jw_ladder(n_qubits, q, creation=False) for q in range(n_qubits)]

    s_plus: dict[tuple[int, ...], complex] = {}
    s_minus: dict[tuple[int, ...], complex] = {}
    s_z: dict[tuple[int, ...], complex] = {}
    for p in range(n_orb):
        for w, c in _mul_pauli_sums(cre[p], ann[p + n_orb]).items():
            s_plus[w] = s_plus.get(w, 0.0j) + c
        for w, c in _mul_pauli_sums(cre[p + n_orb], ann[p]).items():
            s_minus[w] = s_minus.get(w, 0.0j) + c
        for w, c in _mul_pauli_sums(cre[p], ann[p]).items():
            s_z[w] = s_z.get(w, 0.0j) + 0.5 * c
        for w, c in _mul_pauli_sums(cre[p + n_orb], ann[p + n_orb]).items():
            s_z[w] = s_z.get(w, 0.0j) - 0.5 * c

    accum = _mul_pauli_sums(s_minus, s_plus, tol=tol)
    sz_sq = _mul_pauli_sums(s_z, s_z, tol=tol)
    for w, c in sz_sq.items():
        accum[w] = accum.get(w, 0.0j) + c
    for w, c in s_z.items():
        accum[w] = accum.get(w, 0.0j) + c

    terms = [
        [word_to_sparse_str(w), float(c.real)]
        for w, c in accum.items()
        if abs(c.real) > tol
    ]
    terms.sort(key=lambda item: (0 if item[0] == "I" else 1, item[0]))
    return {
        "encoding": "jordan-wigner",
        "spin_orbital_ordering": "blocked_alpha_then_beta",
        "n_spatial_orbitals": n_orb,
        "n_qubits": n_qubits,
        "num_pauli_terms": len(terms),
        "terms": terms,
    }


def solve_jw_ground_state(
    jw_hamiltonian: dict[str, Any],
    n_alpha: int,
    n_beta: int,
    spin_penalty: float = 2.0,
) -> dict[str, float]:
    """Compute HF energy, unconstrained M_S ground state (+ <S^2>), and singlet (S=0) ground state."""
    mat, basis = build_fock_sector_matrix(jw_hamiltonian, n_alpha, n_beta)
    n_orb = int(jw_hamiltonian["n_spatial_orbitals"])
    s2_mat, _ = build_fock_sector_matrix(build_s2_jw(n_orb), n_alpha, n_beta)

    hf_z = hf_bitstring_index(n_orb, n_alpha, n_beta)
    hf_idx = int(np.searchsorted(basis, hf_z))
    if basis[hf_idx] != hf_z:
        raise RuntimeError("HF determinant not found in Fock sector basis")
    e_hf = float(mat[hf_idx, hf_idx])

    dim = mat.shape[0]
    if dim <= 512:
        evals, evecs = np.linalg.eigh(mat.toarray())
        e_ms0 = float(evals[0])
        v_ms0 = evecs[:, 0]
    else:
        evals, evecs = eigsh(mat, k=1, which="SA", tol=1e-11)
        e_ms0 = float(evals[0])
        v_ms0 = evecs[:, 0]
    s2_ms0 = float(v_ms0 @ (s2_mat @ v_ms0))

    # Singlet (S=0) ground state via exact spin-penalized Hamiltonian H + spin_penalty * S^2
    if n_alpha == n_beta:
        penalized = mat + float(spin_penalty) * s2_mat
        if dim <= 512:
            pevals, pevecs = np.linalg.eigh(penalized.toarray())
            v_s0 = pevecs[:, 0]
        else:
            pevals, pevecs = eigsh(penalized, k=1, which="SA", tol=1e-11)
            v_s0 = pevecs[:, 0]
        s2_s0 = float(v_s0 @ (s2_mat @ v_s0))
        e_s0 = float(v_s0 @ (mat @ v_s0))
        c0_sq = float(np.max(np.abs(v_s0) ** 2))
        hf_overlap_sq = float(abs(v_s0[hf_idx]) ** 2)
    else:
        s2_s0 = s2_ms0
        e_s0 = e_ms0
        c0_sq = float(np.max(np.abs(v_ms0) ** 2))
        hf_overlap_sq = float(abs(v_ms0[hf_idx]) ** 2)

    return {
        "sector_dim": int(dim),
        "hf_energy": e_hf,
        "ms0_ground_energy": e_ms0,
        "ms0_s_squared": s2_ms0,
        "singlet_ground_energy": e_s0,
        "singlet_s_squared": s2_s0,
        "singlet_max_det_weight_sq": c0_sq,
        "singlet_hf_overlap_sq": hf_overlap_sq,
    }


def estimate_qpe_resources(
    one_norm_non_identity: float,
    num_pauli_terms: int,
    n_qubits: int,
    target_accuracy_ha: float = 0.0016,
) -> dict[str, Any]:
    """Compute transparent order-of-magnitude QPE/qubitization resource estimates.

    Uses standard qubitization walk-operator scaling (Babbush et al., PRX 2018):
      - Required walk-operator calls for error eps: ceil(pi * lambda / (2 * eps))
      - Ancilla qubits for LCU index register + QPE phase register:
          ceil(log2(L)) + ceil(log2(pi * lambda / (2 * eps))) + 2
      - Rough SELECT/PREPARE Toffoli cost per walk call (sparse Pauli LCU): ~ 4 * L
    These are transparent analytical resource estimates, not compiled fault-tolerant circuits.
    """
    lam = float(one_norm_non_identity)
    calls = int(math.ceil(math.pi * lam / (2.0 * target_accuracy_ha)))
    lcu_ancilla = int(math.ceil(math.log2(max(num_pauli_terms, 2))))
    phase_bits = int(math.ceil(math.log2(max(calls, 2))))
    # Single-shot variance upper bound for independent Pauli-term measurement allocation:
    # Var(H) <= (sum_{k!=I} |c_k|)^2 = lambda^2 => N_shots <= ceil((lambda / eps)^2)
    naive_l1_shots = int(math.ceil((lam / target_accuracy_ha) ** 2))
    return {
        "target_accuracy_ha": target_accuracy_ha,
        "one_norm_non_identity_ha": lam,
        "num_pauli_terms": int(num_pauli_terms),
        "system_qubits": int(n_qubits),
        "estimated_logical_qubits_qubitization": int(n_qubits + lcu_ancilla + phase_bits + 2),
        "estimated_walk_operator_calls": calls,
        "estimated_toffoli_lower_scale": int(calls * 4 * max(num_pauli_terms, 1)),
        "vqe_unoptimized_l1_shot_bound_per_eval": naive_l1_shots,
    }
