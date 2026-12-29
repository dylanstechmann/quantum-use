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
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

__all__ = (
    "build_fock_sector_matrix",
    "build_s2_jw",
    "fock_sector_basis",
    "solve_jw_ground_state",
    "sparse_str_to_masks",
    "spatial_integrals_to_jw",
)

PauliWord = tuple[int, ...]
PauliSum = dict[PauliWord, complex]

# 2 * 31 = 62 qubits fits strictly inside signed 64-bit integer bitmasks.
_MAX_SPATIAL_ORBITALS = 31
_MAX_QUBITS = 2 * _MAX_SPATIAL_ORBITALS
_MAX_FOCK_SECTOR_DIM = 200_000
_EIGH_MAX_DIM = 512

# Pauli multiplication table: (a, b) -> (phase, product)
# Encoded as 0=I, 1=X, 2=Y, 3=Z
_PAULI_CHARS = ("I", "X", "Y", "Z")
_POPCOUNT_16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)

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


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _validate_n_orb(n_orb: Any) -> int:
    n_orb_i = _require_int(n_orb, "n_orb")
    if not (1 <= n_orb_i <= _MAX_SPATIAL_ORBITALS):
        raise ValueError(f"n_orb must be in [1, {_MAX_SPATIAL_ORBITALS}], got {n_orb_i}")
    return n_orb_i


def _validate_sector(n_orb: int, n_alpha: Any, n_beta: Any) -> tuple[int, int]:
    na = _require_int(n_alpha, "n_alpha")
    nb = _require_int(n_beta, "n_beta")
    if not (0 <= na <= n_orb and 0 <= nb <= n_orb):
        raise ValueError(f"Invalid Fock sector ({na}, {nb}) for n_orb={n_orb}")
    return na, nb


def _bit_parity(values: np.ndarray, n_qubits: int) -> np.ndarray:
    """Return popcount(values) & 1 for an int64 array of non-negative bitmasks."""
    if n_qubits <= 16:
        return _POPCOUNT_16[values] & 1
    count = (
        _POPCOUNT_16[values & 0xFFFF]
        + _POPCOUNT_16[(values >> 16) & 0xFFFF]
        + _POPCOUNT_16[(values >> 32) & 0xFFFF]
        + _POPCOUNT_16[(values >> 48) & 0xFFFF]
    )
    return count & 1


def mul_pauli_words(w1: PauliWord, w2: PauliWord) -> tuple[complex, PauliWord]:
    """Multiply two Pauli words of equal length, returning (phase, product_word)."""
    if len(w1) != len(w2):
        raise ValueError(f"Pauli word length mismatch: {len(w1)} vs {len(w2)}")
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


def mul_pauli_sums(s1: PauliSum, s2: PauliSum, tol: float = 1e-14) -> PauliSum:
    """Multiply two Pauli sums and prune terms with |coeff| <= tol."""
    out: PauliSum = {}
    for w1, c1 in s1.items():
        if abs(c1) <= tol:
            continue
        for w2, c2 in s2.items():
            if abs(c2) <= tol:
                continue
            phase, w = mul_pauli_words(w1, w2)
            out[w] = out.get(w, 0.0j) + c1 * c2 * phase
    return {w: c for w, c in out.items() if abs(c) > tol}


def jw_ladder(n_qubits: int, q: int, creation: bool) -> PauliSum:
    """Return Jordan-Wigner Pauli sum for a_q^dagger (creation=True) or a_q."""
    n_q = _require_int(n_qubits, "n_qubits")
    q_i = _require_int(q, "q")
    if not (1 <= n_q <= _MAX_QUBITS):
        raise ValueError(f"n_qubits must be in [1, {_MAX_QUBITS}], got {n_q}")
    if not (0 <= q_i < n_q):
        raise ValueError(f"Qubit index {q_i} out of range for n_qubits={n_q}")
    wx = [0] * n_q
    wy = [0] * n_q
    for k in range(q_i):
        wx[k] = 3
        wy[k] = 3
    wx[q_i] = 1
    wy[q_i] = 2
    return {
        tuple(wx): 0.5 + 0.0j,
        tuple(wy): (-0.5j if creation else 0.5j),
    }


def word_to_sparse_str(word: PauliWord) -> str:
    """Serialize Pauli word as canonical sparse string (e.g. 'X0 Z1 X2') or 'I'."""
    parts = [f"{_PAULI_CHARS[p]}{q}" for q, p in enumerate(word) if p != 0]
    return " ".join(parts) if parts else "I"


def sparse_str_to_masks(pauli_str: str, n_qubits: int | None = None) -> tuple[int, int, int]:
    """Convert canonical sparse Pauli string to (x_mask, z_mask, y_count).

    Explicitly, with P = prod_q P_q acting on computational basis state |z>:
      I|b> = |b>, X|b> = |1-b>, Z|b> = (-1)^b |b>, Y|b> = i * (-1)^b |1-b>.
    Therefore P|z> = (i)^(y_count) * (-1)^(popcount(z & z_mask)) |z ^ x_mask>,
    where x_mask has 1s on X and Y qubits, and z_mask has 1s on Z and Y qubits.
    """
    if not isinstance(pauli_str, str) or not pauli_str.strip():
        raise ValueError(f"Pauli string must be non-empty, got {pauli_str!r}")
    if n_qubits is not None:
        max_q = _require_int(n_qubits, "n_qubits")
        if not (1 <= max_q <= _MAX_QUBITS):
            raise ValueError(f"n_qubits must be in [1, {_MAX_QUBITS}], got {max_q}")
    else:
        max_q = _MAX_QUBITS

    if pauli_str == "I":
        return 0, 0, 0

    x_mask = 0
    z_mask = 0
    seen_mask = 0
    y_count = 0
    for token in pauli_str.split():
        idx_part = token[1:]
        if len(token) < 2 or not (idx_part.isascii() and idx_part.isdigit()):
            raise ValueError(f"Malformed Pauli token: {token!r}")
        op = token[0]
        q = int(idx_part)
        if not (0 <= q < max_q):
            raise ValueError(f"Qubit index {q} out of bounds for n_qubits={max_q} in {pauli_str!r}")
        bit = 1 << q
        if seen_mask & bit:
            raise ValueError(f"Duplicate qubit index {q} in Pauli string: {pauli_str!r}")
        seen_mask |= bit
        if op == "X":
            x_mask |= bit
        elif op == "Z":
            z_mask |= bit
        elif op == "Y":
            x_mask |= bit
            z_mask |= bit
            y_count += 1
        else:
            raise ValueError(f"Unexpected Pauli operator in token: {token!r}")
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
    h1e_arr = np.asarray(h1e, dtype=np.float64)
    eri_arr = np.asarray(eri_chem, dtype=np.float64)
    if h1e_arr.ndim != 2 or h1e_arr.shape[0] != h1e_arr.shape[1]:
        raise ValueError(f"h1e must be square 2D, got shape {h1e_arr.shape}")
    n_orb = _validate_n_orb(int(h1e_arr.shape[0]))
    if eri_arr.shape != (n_orb, n_orb, n_orb, n_orb):
        raise ValueError(f"eri_chem must have shape {(n_orb,) * 4}, got {eri_arr.shape}")
    if not (math.isfinite(float(ecore)) and np.all(np.isfinite(h1e_arr)) and np.all(np.isfinite(eri_arr))):
        raise ValueError("Non-finite integral or core energy supplied to spatial_integrals_to_jw")
    n_qubits = 2 * n_orb

    cre = [jw_ladder(n_qubits, q, creation=True) for q in range(n_qubits)]
    ann = [jw_ladder(n_qubits, q, creation=False) for q in range(n_qubits)]

    # Precompute all non-zero single-excitation products a_p^dag a_q
    one_body_ops: dict[tuple[int, int], PauliSum] = {}
    for p in range(n_qubits):
        for q in range(n_qubits):
            one_body_ops[(p, q)] = mul_pauli_sums(cre[p], ann[q])

    identity_word: PauliWord = (0,) * n_qubits
    accum: PauliSum = {identity_word: complex(ecore)}

    # One-body terms (both alpha and beta spins)
    for p in range(n_orb):
        for q in range(n_orb):
            val = float(h1e_arr[p, q])
            if abs(val) <= tol:
                continue
            for spin_off in (0, n_orb):
                op = one_body_ops[(p + spin_off, q + spin_off)]
                for w, c in op.items():
                    accum[w] = accum.get(w, 0.0j) + val * c

    # Two-body terms using normal-ordering identity:
    # a_p^dag a_q^dag a_s a_r = (a_p^dag a_r)(a_q^dag a_s) - delta_{q,r} (a_p^dag a_s)
    nz_indices = np.argwhere(np.abs(eri_arr) > tol)
    for p, r, q, s in nz_indices:
        coeff = 0.5 * float(eri_arr[p, r, q, s])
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
                prod = mul_pauli_sums(op_pr, one_body_ops[(qs, ss)])
                for w, c in prod.items():
                    accum[w] = accum.get(w, 0.0j) + coeff * c
                if qs == rs:
                    for w, c in one_body_ops[(ps, ss)].items():
                        accum[w] = accum.get(w, 0.0j) - coeff * c

    # Keep only real coefficients (Hermitian real-integral Hamiltonian must have zero imaginary part).
    term_items: list[tuple[str, float]] = []
    max_imag = 0.0
    for w, c in accum.items():
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise RuntimeError("Non-finite coefficient generated during JW conversion")
        max_imag = max(max_imag, abs(c.imag))
        if abs(c.real) > tol:
            term_items.append((word_to_sparse_str(w), float(c.real)))

    if max_imag > 1e-10:
        raise RuntimeError(f"Non-Hermitian imaginary residue in JW Hamiltonian: {max_imag:.3e}")

    term_items.sort(key=lambda item: (0 if item[0] == "I" else 1, item[0]))
    terms = {pstr: val for pstr, val in term_items}
    identity_coeff = terms.get("I", 0.0)
    non_id_l1 = sum(abs(c) for pstr, c in terms.items() if pstr != "I")
    total_l1 = sum(abs(c) for c in terms.values())

    return {
        "encoding": "jordan-wigner",
        "spin_orbital_ordering": "blocked_alpha_then_beta",
        "n_spatial_orbitals": n_orb,
        "n_qubits": n_qubits,
        "num_pauli_terms": len(terms),
        "identity_coeff": identity_coeff,
        "one_norm_non_identity": non_id_l1,
        "one_norm_total": total_l1,
        "max_pauli_weight": max((0 if pstr == "I" else len(pstr.split()) for pstr in terms), default=0),
        "terms": terms,
    }


def fock_sector_basis(
    n_orb: int,
    n_alpha: int,
    n_beta: int,
    *,
    max_dim: int = _MAX_FOCK_SECTOR_DIM,
) -> np.ndarray:
    """Return sorted computational-basis integers spanning the (n_alpha, n_beta) Fock sector."""
    n_orb_i = _validate_n_orb(n_orb)
    na, nb = _validate_sector(n_orb_i, n_alpha, n_beta)
    max_dim_i = _require_int(max_dim, "max_dim")
    if max_dim_i < 1:
        raise ValueError(f"max_dim must be positive, got {max_dim_i}")
    sector_dim = math.comb(n_orb_i, na) * math.comb(n_orb_i, nb)
    if sector_dim > max_dim_i:
        raise ValueError(
            f"Fock sector ({na}, {nb}) over {n_orb_i} orbitals has dimension {sector_dim}, "
            f"exceeding max_dim={max_dim_i}"
        )
    alpha_masks = [sum(1 << q for q in comb) for comb in itertools.combinations(range(n_orb_i), na)]
    beta_masks = [sum(1 << (n_orb_i + q) for q in comb) for comb in itertools.combinations(range(n_orb_i), nb)]
    basis = [a | b for a in alpha_masks for b in beta_masks]
    basis.sort()
    return np.array(basis, dtype=np.int64)


def hf_bitstring_index(n_orb: int, n_alpha: int, n_beta: int) -> int:
    """Return computational-basis integer for the HF determinant (lowest n_alpha, n_beta orbitals occupied)."""
    n_orb_i = _validate_n_orb(n_orb)
    na, nb = _validate_sector(n_orb_i, n_alpha, n_beta)
    z = 0
    for q in range(na):
        z |= 1 << q
    for q in range(nb):
        z |= 1 << (n_orb_i + q)
    return z


def build_fock_sector_matrix(
    jw_hamiltonian: dict[str, Any],
    n_alpha: int,
    n_beta: int,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble the real sparse matrix of a blocked-order JW operator in the (n_alpha, n_beta) sector.

    Expects a mapping containing ``n_spatial_orbitals`` and ``terms`` (``{pauli_str: coeff}``),
    and validates optional metadata (``schema_version == 1``, ``encoding == 'jordan-wigner'``,
    ``spin_orbital_ordering == 'blocked_alpha_then_beta'``, ``n_qubits == 2 * n_orb``).
    Returns ``(matrix, basis)`` where ``matrix`` is the projected float64 ``csr_matrix`` ``P O P``
    and ``basis`` is the sorted int64 array of occupied-qubit bitstrings. Off-sector transitions
    are truncated, so the matrix is exact for particle-number- and S_z-conserving operators (such
    as ``H`` and ``S^2``) but must not be squared to compute full-Hilbert variances of individual
    Pauli terms or QWC groups. Raises ``RuntimeError`` if projected matrix elements have imaginary
    residue exceeding ``1e-10`` or non-finite values.
    """
    if not isinstance(jw_hamiltonian, dict):
        raise TypeError(f"Expected JW operator mapping, got {type(jw_hamiltonian).__name__}")
    if "schema_version" in jw_hamiltonian and (
        type(jw_hamiltonian["schema_version"]) is not int or jw_hamiltonian["schema_version"] != 1
    ):
        raise ValueError(f"Unsupported JW schema_version: {jw_hamiltonian['schema_version']!r}")
    if "encoding" in jw_hamiltonian and jw_hamiltonian["encoding"] != "jordan-wigner":
        raise ValueError(f"Unsupported JW encoding: {jw_hamiltonian['encoding']!r}")
    if (
        "spin_orbital_ordering" in jw_hamiltonian
        and jw_hamiltonian["spin_orbital_ordering"] != "blocked_alpha_then_beta"
    ):
        raise ValueError(f"Unsupported spin_orbital_ordering: {jw_hamiltonian['spin_orbital_ordering']!r}")

    n_orb = _validate_n_orb(jw_hamiltonian["n_spatial_orbitals"])
    na, nb = _validate_sector(n_orb, n_alpha, n_beta)
    n_qubits = _require_int(jw_hamiltonian.get("n_qubits", 2 * n_orb), "n_qubits")
    if n_qubits != 2 * n_orb:
        raise ValueError(f"Expected n_qubits={2 * n_orb} for n_orb={n_orb}, got {n_qubits}")

    terms = jw_hamiltonian["terms"]
    if not isinstance(terms, dict):
        raise TypeError(f"Expected JW terms mapping {{pauli_str: coeff}}, got {type(terms).__name__}")

    basis = fock_sector_basis(n_orb, na, nb)
    dim = len(basis)
    col_indices = np.arange(dim, dtype=np.int64)

    # Group terms by x_mask: distinct x_mask values map any column to strictly distinct rows,
    # avoiding duplicate COO entries and redundant np.searchsorted calls.
    diag = np.zeros(dim, dtype=np.complex128)
    offdiag_groups: dict[int, list[tuple[int, complex]]] = {}

    for pauli_str, coeff in terms.items():
        if isinstance(coeff, bool) or not isinstance(coeff, (int, float)):
            raise ValueError(f"JW coefficient for {pauli_str!r} must be a real number, got {coeff!r}")
        coeff_f = float(coeff)
        if not math.isfinite(coeff_f):
            raise ValueError(f"Non-finite JW coefficient for {pauli_str!r}: {coeff!r}")
        x_mask, z_mask, y_count = sparse_str_to_masks(pauli_str, n_qubits=n_qubits)
        scaled = complex(coeff_f) * ((1j) ** (y_count % 4))
        if x_mask == 0:
            if z_mask == 0:
                diag += scaled
            else:
                signs = 1.0 - 2.0 * _bit_parity(basis & z_mask, n_qubits).astype(np.float64)
                diag += scaled * signs
        else:
            offdiag_groups.setdefault(x_mask, []).append((z_mask, scaled))

    if not np.all(np.isfinite(diag)):
        raise RuntimeError("Non-finite diagonal element in Fock-sector projection")
    max_diag_imag = float(np.max(np.abs(diag.imag))) if dim else 0.0
    if max_diag_imag > 1e-10:
        raise RuntimeError(f"Non-real diagonal matrix element in Fock-sector projection: {max_diag_imag:.3e}")

    row_blocks: list[np.ndarray] = []
    col_blocks: list[np.ndarray] = []
    val_blocks: list[np.ndarray] = []

    diag_real = diag.real
    diag_nz = np.abs(diag_real) > 1e-13
    if np.any(diag_nz):
        diag_idx = col_indices[diag_nz]
        row_blocks.append(diag_idx)
        col_blocks.append(diag_idx)
        val_blocks.append(diag_real[diag_nz])

    for x_mask, group_terms in offdiag_groups.items():
        targets = basis ^ x_mask
        row_idx = np.searchsorted(basis, targets)
        in_range = row_idx < dim
        safe_idx = np.where(in_range, row_idx, 0)
        valid = in_range & (basis[safe_idx] == targets)
        if not np.any(valid):
            continue
        valid_basis = basis[valid]
        valid_rows = row_idx[valid]
        valid_cols = col_indices[valid]
        vals = np.zeros(valid_basis.shape[0], dtype=np.complex128)
        for z_mask, scaled in group_terms:
            if z_mask == 0:
                vals += scaled
            else:
                signs = 1.0 - 2.0 * _bit_parity(valid_basis & z_mask, n_qubits).astype(np.float64)
                vals += scaled * signs

        if not np.all(np.isfinite(vals)):
            raise RuntimeError("Non-finite off-diagonal element in Fock-sector projection")
        max_imag = float(np.max(np.abs(vals.imag)))
        if max_imag > 1e-10:
            raise RuntimeError(f"Non-real matrix element in Fock-sector projection: {max_imag:.3e}")

        vals_real = vals.real
        keep = np.abs(vals_real) > 1e-13
        if np.any(keep):
            row_blocks.append(valid_rows[keep])
            col_blocks.append(valid_cols[keep])
            val_blocks.append(vals_real[keep])

    if not row_blocks:
        return csr_matrix((dim, dim), dtype=np.float64), basis

    rows = np.concatenate(row_blocks)
    cols = np.concatenate(col_blocks)
    data = np.concatenate(val_blocks)
    mat = coo_matrix((data, (rows, cols)), shape=(dim, dim), dtype=np.float64).tocsr()
    return mat, basis


def build_s2_jw(n_orb: int, tol: float = 1e-12) -> dict[str, Any]:
    """Build exact total-spin squared operator S^2 = S_- S_+ + S_z(S_z + 1) in Jordan-Wigner form.

    Uses blocked spin-orbital ordering: alpha = 0..n_orb-1, beta = n_orb..2*n_orb-1.
    """
    n_orb_i = _validate_n_orb(n_orb)
    n_qubits = 2 * n_orb_i
    cre = [jw_ladder(n_qubits, q, creation=True) for q in range(n_qubits)]
    ann = [jw_ladder(n_qubits, q, creation=False) for q in range(n_qubits)]

    s_plus: PauliSum = {}
    s_minus: PauliSum = {}
    s_z: PauliSum = {}
    for p in range(n_orb_i):
        for w, c in mul_pauli_sums(cre[p], ann[p + n_orb_i]).items():
            s_plus[w] = s_plus.get(w, 0.0j) + c
        for w, c in mul_pauli_sums(cre[p + n_orb_i], ann[p]).items():
            s_minus[w] = s_minus.get(w, 0.0j) + c
        for w, c in mul_pauli_sums(cre[p], ann[p]).items():
            s_z[w] = s_z.get(w, 0.0j) + 0.5 * c
        for w, c in mul_pauli_sums(cre[p + n_orb_i], ann[p + n_orb_i]).items():
            s_z[w] = s_z.get(w, 0.0j) - 0.5 * c

    accum = mul_pauli_sums(s_minus, s_plus, tol=tol)
    sz_sq = mul_pauli_sums(s_z, s_z, tol=tol)
    for w, c in sz_sq.items():
        accum[w] = accum.get(w, 0.0j) + c
    for w, c in s_z.items():
        accum[w] = accum.get(w, 0.0j) + c

    max_imag = 0.0
    term_items: list[tuple[str, float]] = []
    for w, c in accum.items():
        max_imag = max(max_imag, abs(c.imag))
        if abs(c.real) > tol:
            term_items.append((word_to_sparse_str(w), float(c.real)))
    if max_imag > 1e-10:
        raise RuntimeError(f"Non-Hermitian imaginary residue in JW S^2 operator: {max_imag:.3e}")

    term_items.sort(key=lambda item: (0 if item[0] == "I" else 1, item[0]))
    terms = {pstr: val for pstr, val in term_items}
    return {
        "encoding": "jordan-wigner",
        "spin_orbital_ordering": "blocked_alpha_then_beta",
        "n_spatial_orbitals": n_orb_i,
        "n_qubits": n_qubits,
        "num_pauli_terms": len(terms),
        "terms": terms,
    }


@lru_cache(maxsize=32)
def _cached_s2_matrix(n_orb: int, n_alpha: int, n_beta: int) -> csr_matrix:
    s2_mat, _ = build_fock_sector_matrix(build_s2_jw(n_orb), n_alpha, n_beta)
    return s2_mat


def _lowest_eigenpair(mat: csr_matrix) -> tuple[float, np.ndarray]:
    """Return deterministic lowest (eigenvalue, eigenvector) via dense eigh or shifted ARPACK eigsh."""
    dim = mat.shape[0]
    if dim <= _EIGH_MAX_DIM:
        evals, evecs = np.linalg.eigh(mat.toarray())
        return float(evals[0]), evecs[:, 0]
    # Shift by the mean diagonal to prevent large constant offsets (e.g. ~ -531 Ha) from relaxing
    # ARPACK's relative stopping tolerance.
    shift = float(mat.diagonal().mean())
    shifted_op = LinearOperator(
        shape=(dim, dim),
        dtype=np.float64,
        matvec=lambda x: mat @ x - shift * x,
    )
    v0 = np.random.default_rng(0).standard_normal(dim)
    ncv = min(dim, 32)
    evals, evecs = eigsh(shifted_op, k=1, which="SA", tol=1e-11, v0=v0, ncv=ncv)
    return float(evals[0]) + shift, evecs[:, 0]


def solve_jw_ground_state(
    jw_hamiltonian: dict[str, Any],
    n_alpha: int,
    n_beta: int,
    spin_penalty: float = 2.0,
) -> dict[str, int | float]:
    """Compute HF, unconstrained M_S=0, and spin-pure singlet (S=0) ground-state properties.

    Requires an M_S = 0 sector (``n_alpha == n_beta``) and ``spin_penalty > 0``. When the
    unconstrained M_S = 0 ground state is not a pure singlet (``abs(<S^2>) > 1e-7``), solves
    ``H + spin_penalty * S^2`` and verifies that the penalized eigenstate satisfies
    ``abs(<S^2>) <= 1e-7`` (callers must choose ``spin_penalty`` larger than half the
    singlet-to-non-singlet inversion gap).
    """
    na = _require_int(n_alpha, "n_alpha")
    nb = _require_int(n_beta, "n_beta")
    if na != nb:
        raise ValueError(f"solve_jw_ground_state requires an M_S=0 sector (n_alpha == n_beta), got ({na}, {nb})")
    if isinstance(spin_penalty, bool) or not isinstance(spin_penalty, (int, float)):
        raise ValueError(f"spin_penalty must be a positive finite number, got {spin_penalty!r}")
    penalty = float(spin_penalty)
    if not (math.isfinite(penalty) and penalty > 0.0):
        raise ValueError(f"spin_penalty must be a positive finite number, got {spin_penalty!r}")

    mat, basis = build_fock_sector_matrix(jw_hamiltonian, na, nb)
    n_orb = _validate_n_orb(jw_hamiltonian["n_spatial_orbitals"])
    s2_mat = _cached_s2_matrix(n_orb, na, nb)

    hf_z = hf_bitstring_index(n_orb, na, nb)
    hf_idx = int(np.searchsorted(basis, hf_z))
    if hf_idx >= len(basis) or int(basis[hf_idx]) != hf_z:
        raise RuntimeError("HF determinant not found in Fock sector basis")
    e_hf = float(mat[hf_idx, hf_idx])

    dim = mat.shape[0]
    e_ms0, v_ms0 = _lowest_eigenpair(mat)
    s2_ms0 = float(v_ms0 @ (s2_mat @ v_ms0))

    if abs(s2_ms0) > 1e-7:
        penalized = mat + penalty * s2_mat
        _, v_s0 = _lowest_eigenpair(penalized)
        s2_s0 = float(v_s0 @ (s2_mat @ v_s0))
        if abs(s2_s0) > 1e-7:
            raise RuntimeError(
                f"Spin-penalized ground state failed to converge to a pure singlet "
                f"(<S^2>={s2_s0:.3e} with spin_penalty={penalty})"
            )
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
