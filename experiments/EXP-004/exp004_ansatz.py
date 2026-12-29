"""Ansatze, exact 1Q/CX gate compilations, and fast block shortcuts for EXP-004 Tier-1.

Implements the three preregistered VQE ansatze on the frozen [Cu2O2]2+ Jordan-Wigner
Hamiltonians (blocked alpha-then-beta spin-orbital ordering inherited from jw_utils.py):
  1. ``uccsd``   : k = 1 D2h-symmetric spin-flip-symmetric UCCSD targeting the D2h ^1 Ag singlet.
  2. ``uccgsd2`` : k = 2 D2h-symmetric generalized spin-flip-symmetric UCCGSD targeting D2h ^1 Ag.
  3. ``qnp_hea`` : Anselmetti et al. (New J. Phys. 23, 113010, 2021) local nearest-neighbor
                   particle-conserving QNP brickwall HEA (|S| = 0, 18 CX/block, 100% real)
                   optimized on H + 2.0 * S^2 targeting the lowest C1 singlet.

Every fermionic single excitation compiles to an exact (2 + 2|S|) CX gate sequence and every
fermionic double excitation compiles to the exact Yordanov et al. (PRA 102, 062612, 2020)
(14 + 2|S|) CX gate sequence, matching the fast analytical block shortcuts to < 1e-13 across
the entire 2^n Hilbert space (including error-shifted particle sectors).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

import jw_utils

__all__ = (
    "AMPLITUDE_PRUNE_TOL",
    "ANSATZ_NAMES",
    "HEA_LAYERS",
    "SPIN_PENALTY",
    "UCC_GSD_LAYERS",
    "AnsatzSpec",
    "ExcitationPrimitive",
    "Gate",
    "GateSpec",
    "ParamGroup",
    "SparseState",
    "SubspaceVQE",
    "apply_circuit_sparse",
    "apply_gate_adjoint_sparse",
    "apply_gate_sparse",
    "apply_pauli_sparse",
    "apply_primitive_deriv_dot_sparse",
    "apply_primitive_sparse",
    "apply_ry_deriv_sparse",
    "build_ansatz",
    "build_qnp_hea",
    "build_uccgsd2",
    "build_uccsd",
    "compute_cx_depth",
    "double_excitation_gate_specs",
    "excitation_parity_spec",
    "hf_sparse_state",
    "make_place_buffer",
    "single_excitation_gate_specs",
    "sparse_inner_real",
)

Gate = tuple[Any, ...]
# GateSpec encodes either a static gate ("x", q), ("h", q), ("cx", c, t) or a
# parameterized rotation ("ry", q, coeff) whose angle is coeff * theta.
GateSpec = tuple[Any, ...]
SparseState = tuple[np.ndarray, np.ndarray]

ANSATZ_NAMES = ("uccsd", "uccgsd2", "qnp_hea")
SPIN_PENALTY = 2.0
UCC_GSD_LAYERS = 2
HEA_LAYERS = {4: 6, 6: 8, 8: 8}
AMPLITUDE_PRUNE_TOL = 1e-13
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def excitation_parity_spec(
    src: tuple[int, ...], dst: tuple[int, ...], n_qubits: int
) -> tuple[int, tuple[int, ...], int]:
    """Return (parity_mask, parity_qubits, sign) for fermionic excitation a_dst^dag ... a_src - h.c.

    For single excitation (p -> q): operator is a_q^dag a_p - h.c.
    For double excitation (p, q -> r, s): operator is a_r^dag a_s^dag a_q a_p - h.c.
    Works for arbitrary ordering of distinct qubit indices in [0, n_qubits).
    """
    if len(src) != len(dst) or len(src) not in (1, 2):
        raise ValueError(f"Expected 1- or 2-body excitation, got src={src}, dst={dst}")
    all_q = src + dst
    if len(set(all_q)) != len(all_q):
        raise ValueError(f"Excitation qubits must be distinct, got src={src}, dst={dst}")
    for q in all_q:
        if not (0 <= q < n_qubits):
            raise ValueError(f"Qubit {q} out of range for n_qubits={n_qubits}")

    active_mask = 0
    xor_prefix = 0
    for q in all_q:
        active_mask |= 1 << q
        xor_prefix ^= (1 << q) - 1
    parity_mask = xor_prefix & ~active_mask
    parity_qubits = tuple(q for q in range(n_qubits) if (parity_mask >> q) & 1)

    # Compute exact constant JW sign on minimal occupied state z0 = sum(1 << q for q in src)
    # applying operators right-to-left: a_src[0], (a_src[1]), (a_dst[1]^dag), a_dst[0]^dag.
    cur = sum(1 << q for q in src)
    sign = 1
    for op_q in (*src, *reversed(dst)):
        if (cur & ((1 << op_q) - 1)).bit_count() & 1:
            sign = -sign
        cur ^= 1 << op_q
    return parity_mask, parity_qubits, sign


def single_excitation_gate_specs(
    p: int, q: int, parity_qubits: tuple[int, ...], sign: int, scale: float
) -> tuple[GateSpec, ...]:
    """Exact (2 + 2|S|) CX gate template for exp(scale * theta * (a_q^dag a_p - a_p^dag a_q))."""
    specs: list[GateSpec] = []
    if parity_qubits:
        for idx in range(len(parity_qubits) - 1):
            specs.append(("cx", parity_qubits[idx], parity_qubits[idx + 1]))
        plast = parity_qubits[-1]
        specs.extend((("h", p), ("cx", plast, p), ("h", p)))

    coeff = float(sign) * float(scale)
    specs.extend(
        (
            ("h", p),
            ("cx", p, q),
            ("ry", p, coeff),
            ("ry", q, coeff),
            ("cx", p, q),
            ("h", p),
        )
    )

    if parity_qubits:
        plast = parity_qubits[-1]
        specs.extend((("h", p), ("cx", plast, p), ("h", p)))
        for idx in range(len(parity_qubits) - 2, -1, -1):
            specs.append(("cx", parity_qubits[idx], parity_qubits[idx + 1]))
    return tuple(specs)


def double_excitation_gate_specs(
    p: int, q: int, r: int, s: int, parity_qubits: tuple[int, ...], sign: int, scale: float
) -> tuple[GateSpec, ...]:
    """Exact Yordanov (PRA 2020) (14 + 2|S|) CX gate template for a_r^dag a_s^dag a_q a_p - h.c."""
    specs: list[GateSpec] = []
    if parity_qubits:
        for idx in range(len(parity_qubits) - 1):
            specs.append(("cx", parity_qubits[idx], parity_qubits[idx + 1]))
        plast = parity_qubits[-1]
        specs.extend((("h", p), ("cx", plast, p), ("h", p)))

    # Disentangle {|p=1,q=1,r=0,s=0>, |p=0,q=0,r=1,s=1>} -> target p controlled on (q=0, r=1, s=0).
    a8 = -0.25 * float(sign) * float(scale)
    specs.extend(
        (
            ("cx", p, q),
            ("cx", r, s),
            ("cx", p, r),
            ("ry", p, +a8),
            ("cx", q, p),
            ("ry", p, +a8),
            ("cx", r, p),
            ("ry", p, -a8),
            ("cx", q, p),
            ("ry", p, -a8),
            ("cx", s, p),
            ("ry", p, -a8),
            ("cx", q, p),
            ("ry", p, -a8),
            ("cx", r, p),
            ("ry", p, +a8),
            ("cx", q, p),
            ("ry", p, +a8),
            ("cx", s, p),
            ("cx", p, r),
            ("cx", r, s),
            ("cx", p, q),
        )
    )

    if parity_qubits:
        plast = parity_qubits[-1]
        specs.extend((("h", p), ("cx", plast, p), ("h", p)))
        for idx in range(len(parity_qubits) - 2, -1, -1):
            specs.append(("cx", parity_qubits[idx], parity_qubits[idx + 1]))
    return tuple(specs)


def instantiate_gate_specs(gate_specs: tuple[GateSpec, ...], theta: float) -> tuple[Gate, ...]:
    """Instantiate concrete gates from GateSpecs at parameter value theta."""
    th = float(theta)
    out: list[Gate] = []
    for spec in gate_specs:
        if spec[0] == "ry":
            out.append(("ry", spec[1], spec[2] * th))
        else:
            out.append(spec)
    return tuple(out)


@dataclass(frozen=True)
class ExcitationPrimitive:
    """One elementary 1-body or 2-body fermionic excitation block."""

    src: tuple[int, ...]
    dst: tuple[int, ...]
    scale: float
    n_qubits: int
    parity_mask: int
    parity_qubits: tuple[int, ...]
    sign: int
    src_mask: int
    dst_mask: int
    flip_mask: int
    gate_specs: tuple[GateSpec, ...]
    n_1q: int
    n_2q: int

    @classmethod
    def make(
        cls,
        src: tuple[int, ...],
        dst: tuple[int, ...],
        scale: float,
        n_qubits: int,
    ) -> ExcitationPrimitive:
        parity_mask, parity_qubits, sign = excitation_parity_spec(src, dst, n_qubits)
        if len(src) == 1:
            gate_specs = single_excitation_gate_specs(src[0], dst[0], parity_qubits, sign, scale)
        else:
            gate_specs = double_excitation_gate_specs(
                src[0], src[1], dst[0], dst[1], parity_qubits, sign, scale
            )
        n_2q = sum(1 for g in gate_specs if g[0] == "cx")
        n_1q = len(gate_specs) - n_2q
        src_mask = sum(1 << q for q in src)
        dst_mask = sum(1 << q for q in dst)
        return cls(
            src=src,
            dst=dst,
            scale=float(scale),
            n_qubits=n_qubits,
            parity_mask=parity_mask,
            parity_qubits=parity_qubits,
            sign=sign,
            src_mask=src_mask,
            dst_mask=dst_mask,
            flip_mask=src_mask | dst_mask,
            gate_specs=gate_specs,
            n_1q=n_1q,
            n_2q=n_2q,
        )

    def compile_gates(self, theta: float) -> tuple[Gate, ...]:
        return instantiate_gate_specs(self.gate_specs, theta)


@dataclass(frozen=True)
class ParamGroup:
    """One variational parameter controlling 1..3 elementary ExcitationPrimitives."""

    label: str
    primitives: tuple[ExcitationPrimitive, ...]
    n_1q: int
    n_2q: int

    @classmethod
    def make(cls, label: str, primitives: Sequence[ExcitationPrimitive]) -> ParamGroup:
        prims = tuple(primitives)
        return cls(
            label=label,
            primitives=prims,
            n_1q=sum(p.n_1q for p in prims),
            n_2q=sum(p.n_2q for p in prims),
        )


def compute_cx_depth(gates: Sequence[Gate], n_qubits: int) -> int:
    """Return ASAP critical-path 2-qubit (CX) depth across all qubits."""
    layers = [0] * n_qubits
    for gate in gates:
        if gate[0] == "cx":
            c, t = gate[1], gate[2]
            nxt = max(layers[c], layers[t]) + 1
            layers[c] = nxt
            layers[t] = nxt
    return max(layers, default=0)


@dataclass(frozen=True)
class AnsatzSpec:
    """Immutable specification of an EXP-004 VQE ansatz for one frozen Hamiltonian."""

    name: str
    target_symmetry: str
    use_spin_penalty: bool
    spin_penalty: float
    n_orb: int
    n_qubits: int
    n_occ: int
    active_orbsym_pyscf: tuple[int, ...]
    hf_prep_gates: tuple[Gate, ...]
    param_groups: tuple[ParamGroup, ...]
    n_params: int
    n_1q_gates: int
    n_2q_gates: int
    cx_depth: int

    def build_circuit_gates(self, theta: Sequence[float]) -> tuple[Gate, ...]:
        if len(theta) != self.n_params:
            raise ValueError(f"Expected {self.n_params} parameters for {self.name}, got {len(theta)}")
        gates: list[Gate] = list(self.hf_prep_gates)
        for val, group in zip(theta, self.param_groups):
            for prim in group.primitives:
                gates.extend(prim.compile_gates(float(val)))
        return tuple(gates)


def _hf_prep_gates(n_orb: int, n_occ: int) -> tuple[Gate, ...]:
    gates: list[Gate] = [("x", q) for q in range(n_occ)]
    gates.extend(("x", n_orb + q) for q in range(n_occ))
    return tuple(gates)


def _finalize_ansatz(
    name: str,
    target_symmetry: str,
    use_spin_penalty: bool,
    jw_obj: dict[str, Any],
    n_occ: int,
    groups: list[ParamGroup],
) -> AnsatzSpec:
    n_orb = int(jw_obj["n_spatial_orbitals"])
    n_qubits = int(jw_obj["n_qubits"])
    if n_qubits != 2 * n_orb:
        raise ValueError(f"Inconsistent n_qubits={n_qubits} vs n_orb={n_orb}")
    orbsym = tuple(int(x) for x in jw_obj["active_orbsym_pyscf"])
    if len(orbsym) != n_orb:
        raise ValueError(f"Expected {n_orb} active_orbsym_pyscf entries, got {len(orbsym)}")
    hf_gates = _hf_prep_gates(n_orb, n_occ)
    pg_tuple = tuple(groups)
    n_1q = len(hf_gates) + sum(g.n_1q for g in pg_tuple)
    n_2q = sum(g.n_2q for g in pg_tuple)
    sample_gates = list(hf_gates)
    for g in pg_tuple:
        for prim in g.primitives:
            sample_gates.extend(prim.gate_specs)
    cx_depth = compute_cx_depth(sample_gates, n_qubits)
    return AnsatzSpec(
        name=name,
        target_symmetry=target_symmetry,
        use_spin_penalty=use_spin_penalty,
        spin_penalty=SPIN_PENALTY if use_spin_penalty else 0.0,
        n_orb=n_orb,
        n_qubits=n_qubits,
        n_occ=n_occ,
        active_orbsym_pyscf=orbsym,
        hf_prep_gates=hf_gates,
        param_groups=pg_tuple,
        n_params=len(pg_tuple),
        n_1q_gates=n_1q,
        n_2q_gates=n_2q,
        cx_depth=cx_depth,
    )


def build_uccsd(jw_obj: dict[str, Any], n_occ: int) -> AnsatzSpec:
    """Build k = 1 D2h-symmetric spin-flip-symmetric UCCSD targeting D2h ^1 Ag."""
    n_orb = int(jw_obj["n_spatial_orbitals"])
    n_q = 2 * n_orb
    orbsym = [int(x) for x in jw_obj["active_orbsym_pyscf"]]
    groups: list[ParamGroup] = []

    # D2h-allowed spin-adapted singles: (i -> a) for alpha and beta.
    for i in range(n_occ):
        for va in range(n_occ, n_orb):
            if orbsym[i] == orbsym[va]:
                groups.append(
                    ParamGroup.make(
                        f"S_{i}_{va}",
                        (
                            ExcitationPrimitive.make((i,), (va,), 1.0, n_q),
                            ExcitationPrimitive.make((i + n_orb,), (va + n_orb,), 1.0, n_q),
                        ),
                    )
                )

    # D2h-allowed spin-flip-symmetric doubles (paired, semi-diagonal, and distinct).
    for i in range(n_occ):
        for j in range(i, n_occ):
            for va in range(n_occ, n_orb):
                for vb in range(va, n_orb):
                    if (orbsym[i] ^ orbsym[j] ^ orbsym[va] ^ orbsym[vb]) != 0:
                        continue
                    if i == j and va == vb:
                        groups.append(
                            ParamGroup.make(
                                f"Dp_{i}_{va}",
                                (ExcitationPrimitive.make((i, i + n_orb), (va, va + n_orb), 1.0, n_q),),
                            )
                        )
                    elif i == j and va < vb:
                        groups.append(
                            ParamGroup.make(
                                f"Ds_{i}_{va}_{vb}",
                                (
                                    ExcitationPrimitive.make((i, i + n_orb), (va, vb + n_orb), 0.5, n_q),
                                    ExcitationPrimitive.make((i, i + n_orb), (vb, va + n_orb), 1.0, n_q),
                                    ExcitationPrimitive.make((i, i + n_orb), (va, vb + n_orb), 0.5, n_q),
                                ),
                            )
                        )
                    elif i < j and va == vb:
                        groups.append(
                            ParamGroup.make(
                                f"Ds_{i}_{j}_{va}",
                                (
                                    ExcitationPrimitive.make((i, j + n_orb), (va, va + n_orb), 0.5, n_q),
                                    ExcitationPrimitive.make((j, i + n_orb), (va, va + n_orb), 1.0, n_q),
                                    ExcitationPrimitive.make((i, j + n_orb), (va, va + n_orb), 0.5, n_q),
                                ),
                            )
                        )
                    else:
                        groups.append(
                            ParamGroup.make(
                                f"Dab1_{i}_{j}_{va}_{vb}",
                                (
                                    ExcitationPrimitive.make((i, j + n_orb), (va, vb + n_orb), 0.5, n_q),
                                    ExcitationPrimitive.make((j, i + n_orb), (vb, va + n_orb), 1.0, n_q),
                                    ExcitationPrimitive.make((i, j + n_orb), (va, vb + n_orb), 0.5, n_q),
                                ),
                            )
                        )
                        groups.append(
                            ParamGroup.make(
                                f"Dab2_{i}_{j}_{va}_{vb}",
                                (
                                    ExcitationPrimitive.make((i, j + n_orb), (vb, va + n_orb), 0.5, n_q),
                                    ExcitationPrimitive.make((j, i + n_orb), (va, vb + n_orb), 1.0, n_q),
                                    ExcitationPrimitive.make((i, j + n_orb), (vb, va + n_orb), 0.5, n_q),
                                ),
                            )
                        )
                        groups.append(
                            ParamGroup.make(
                                f"Daa_{i}_{j}_{va}_{vb}",
                                (
                                    ExcitationPrimitive.make((i, j), (va, vb), 1.0, n_q),
                                    ExcitationPrimitive.make(
                                        (i + n_orb, j + n_orb), (va + n_orb, vb + n_orb), 1.0, n_q
                                    ),
                                ),
                            )
                        )

    return _finalize_ansatz("uccsd", "d2h_ag", False, jw_obj, n_occ, groups)


def build_uccgsd2(jw_obj: dict[str, Any], n_occ: int, k: int = UCC_GSD_LAYERS) -> AnsatzSpec:
    """Build k-layer (default k = 2) D2h-symmetric generalized spin-flip-symmetric UCCGSD."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    n_orb = int(jw_obj["n_spatial_orbitals"])
    n_q = 2 * n_orb
    orbsym = [int(x) for x in jw_obj["active_orbsym_pyscf"]]
    groups: list[ParamGroup] = []

    for layer in range(k):
        # Generalized singles p < q with same D2h irrep.
        for p in range(n_orb):
            for q in range(p + 1, n_orb):
                if orbsym[p] == orbsym[q]:
                    groups.append(
                        ParamGroup.make(
                            f"L{layer}_GS_{p}_{q}",
                            (
                                ExcitationPrimitive.make((p,), (q,), 1.0, n_q),
                                ExcitationPrimitive.make((p + n_orb,), (q + n_orb,), 1.0, n_q),
                            ),
                        )
                    )

        # Generalized paired doubles p < q.
        for p in range(n_orb):
            for q in range(p + 1, n_orb):
                groups.append(
                    ParamGroup.make(
                        f"L{layer}_GDp_{p}_{q}",
                        (ExcitationPrimitive.make((p, p + n_orb), (q, q + n_orb), 1.0, n_q),),
                    )
                )

        # Generalized non-paired opposite-spin D2h doubles (excluding 1-body p==r or q==s).
        seen_ab: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        for p in range(n_orb):
            for q in range(n_orb):
                for r in range(n_orb):
                    for s in range(n_orb):
                        if (p, q) == (r, s) or (p == q and r == s) or p == r or q == s:
                            continue
                        if (orbsym[p] ^ orbsym[q] ^ orbsym[r] ^ orbsym[s]) != 0:
                            continue
                        canon = min(
                            ((p, q), (r, s)),
                            ((r, s), (p, q)),
                            ((q, p), (s, r)),
                            ((s, r), (q, p)),
                        )
                        if canon in seen_ab:
                            continue
                        seen_ab.add(canon)
                        (p0, q0), (r0, s0) = canon
                        groups.append(
                            ParamGroup.make(
                                f"L{layer}_GDab_{p0}_{q0}_{r0}_{s0}",
                                (
                                    ExcitationPrimitive.make((p0, q0 + n_orb), (r0, s0 + n_orb), 0.5, n_q),
                                    ExcitationPrimitive.make((q0, p0 + n_orb), (s0, r0 + n_orb), 1.0, n_q),
                                    ExcitationPrimitive.make((p0, q0 + n_orb), (r0, s0 + n_orb), 0.5, n_q),
                                ),
                            )
                        )

        # Generalized disjoint same-spin D2h doubles (p < q) -> (r < s).
        pairs_lt = [(p, q) for p in range(n_orb) for q in range(p + 1, n_orb)]
        for idx1, (p, q) in enumerate(pairs_lt):
            for r, s in pairs_lt[idx1 + 1 :]:
                if p in (r, s) or q in (r, s):
                    continue
                if (orbsym[p] ^ orbsym[q] ^ orbsym[r] ^ orbsym[s]) == 0:
                    groups.append(
                        ParamGroup.make(
                            f"L{layer}_GDaa_{p}_{q}_{r}_{s}",
                            (
                                ExcitationPrimitive.make((p, q), (r, s), 1.0, n_q),
                                ExcitationPrimitive.make(
                                    (p + n_orb, q + n_orb), (r + n_orb, s + n_orb), 1.0, n_q
                                ),
                            ),
                        )
                    )

    return _finalize_ansatz("uccgsd2", "d2h_ag", False, jw_obj, n_occ, groups)


def build_qnp_hea(
    jw_obj: dict[str, Any], n_occ: int, n_layers: int | None = None
) -> AnsatzSpec:
    """Build local nearest-neighbor particle-conserving QNP brickwall HEA (H + 2.0 * S^2).

    Follows Anselmetti et al. (New J. Phys. 23, 113010, 2021) on adjacent spatial orbitals
    (p, p + 1) with independent alpha and beta Givens angles so C1 non-Ag singlets are reachable.
    In blocked spin-orbital ordering, every block has empty JW parity string |S| = 0 (18 CX/block).
    """
    n_orb = int(jw_obj["n_spatial_orbitals"])
    n_q = 2 * n_orb
    layers = HEA_LAYERS[n_orb] if n_layers is None else int(n_layers)
    if layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {layers}")

    edges = [(p, p + 1) for p in range(0, n_orb - 1, 2)] + [(p, p + 1) for p in range(1, n_orb - 1, 2)]
    groups: list[ParamGroup] = []
    for layer in range(layers):
        for p, q in edges:
            groups.append(
                ParamGroup.make(
                    f"L{layer}_QNP_D_{p}_{q}",
                    (ExcitationPrimitive.make((p, p + n_orb), (q, q + n_orb), 1.0, n_q),),
                )
            )
            groups.append(
                ParamGroup.make(
                    f"L{layer}_QNP_Ga_{p}_{q}",
                    (ExcitationPrimitive.make((p,), (q,), 1.0, n_q),),
                )
            )
            groups.append(
                ParamGroup.make(
                    f"L{layer}_QNP_Gb_{p}_{q}",
                    (ExcitationPrimitive.make((p + n_orb,), (q + n_orb,), 1.0, n_q),),
                )
            )

    return _finalize_ansatz("qnp_hea", "c1_singlet", True, jw_obj, n_occ, groups)


def build_ansatz(name: str, jw_obj: dict[str, Any], n_occ: int) -> AnsatzSpec:
    if name == "uccsd":
        return build_uccsd(jw_obj, n_occ)
    if name == "uccgsd2":
        return build_uccgsd2(jw_obj, n_occ, k=UCC_GSD_LAYERS)
    if name == "qnp_hea":
        return build_qnp_hea(jw_obj, n_occ)
    raise ValueError(f"Unknown ansatz name: {name!r}")


# --- Fast noiseless subspace VQE with exact reverse-mode adjoint gradient ---------------------


class SubspaceVQE:
    """Exact noiseless statevector VQE inside D2h ^1 Ag (UCCSD/2-UCCGSD) or (n_occ, n_occ) (HEA)."""

    def __init__(self, spec: AnsatzSpec, jw_obj: dict[str, Any]) -> None:
        self.spec = spec
        self.identity_coeff = float(jw_obj.get("identity_coeff", 0.0))
        n_orb = spec.n_orb
        n_occ = spec.n_occ
        H_fock, full_basis = jw_utils.build_fock_sector_matrix(jw_obj, n_occ, n_occ)
        S2_fock, _ = jw_utils.build_fock_sector_matrix(jw_utils.build_s2_jw(n_orb), n_occ, n_occ)
        self.full_basis = full_basis

        if spec.target_symmetry == "d2h_ag":
            sym = np.zeros(len(full_basis), dtype=np.int64)
            for p, irrep in enumerate(spec.active_orbsym_pyscf):
                occ_diff = ((full_basis >> p) & 1) ^ ((full_basis >> (n_orb + p)) & 1)
                sym ^= np.where(occ_diff == 1, irrep, 0)
            sub_idx = np.flatnonzero(sym == 0)
            self.sub_basis = full_basis[sub_idx]
            self.H_sub: csr_matrix = H_fock[sub_idx][:, sub_idx].tocsr()
            self.S2_sub: csr_matrix = S2_fock[sub_idx][:, sub_idx].tocsr()
        else:
            self.sub_basis = full_basis
            self.H_sub = H_fock
            self.S2_sub = S2_fock

        self.H_obj_sub: csr_matrix = (
            (self.H_sub + spec.spin_penalty * self.S2_sub).tocsr() if spec.use_spin_penalty else self.H_sub
        )
        hf_z = jw_utils.hf_bitstring_index(n_orb, n_occ, n_occ)
        self.hf_sub_idx = int(np.searchsorted(self.sub_basis, hf_z))
        if self.hf_sub_idx >= len(self.sub_basis) or int(self.sub_basis[self.hf_sub_idx]) != hf_z:
            raise RuntimeError("HF determinant missing from VQE subspace")

        self.psi_init = np.zeros(len(self.sub_basis), dtype=np.float64)
        self.psi_init[self.hf_sub_idx] = 1.0

        # Precompute (ia, ib, eff_signs, scale) inside sub_basis for every primitive.
        self._group_ops: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = []
        sub_dim = len(self.sub_basis)
        for group in spec.param_groups:
            ops: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
            for prim in group.primitives:
                valid = ((self.sub_basis & prim.src_mask) == prim.src_mask) & (
                    (self.sub_basis & prim.dst_mask) == 0
                )
                ia = np.flatnonzero(valid)
                if len(ia) == 0:
                    ops.append(
                        (
                            np.empty(0, dtype=np.int64),
                            np.empty(0, dtype=np.int64),
                            np.empty(0, dtype=np.float64),
                            prim.scale,
                        )
                    )
                    continue
                za = self.sub_basis[ia]
                zb = za ^ prim.flip_mask
                ib = np.searchsorted(self.sub_basis, zb)
                in_rng = ib < sub_dim
                safe = np.where(in_rng, ib, 0)
                ok = in_rng & (self.sub_basis[safe] == zb)
                ia = ia[ok]
                ib = ib[ok]
                za_ok = za[ok]
                if prim.parity_mask == 0:
                    sgn = np.full(len(ia), float(prim.sign), dtype=np.float64)
                else:
                    par = jw_utils._bit_parity(za_ok & prim.parity_mask, spec.n_qubits)
                    sgn = float(prim.sign) * (1.0 - 2.0 * par.astype(np.float64))
                ops.append((ia, ib, sgn, prim.scale))
            self._group_ops.append(ops)

    @staticmethod
    def _apply_op(
        psi: np.ndarray, ia: np.ndarray, ib: np.ndarray, sgn: np.ndarray, phi: float
    ) -> np.ndarray:
        if len(ia) == 0:
            return psi
        c, s = math.cos(phi), math.sin(phi)
        out = psi.copy()
        va = psi[ia]
        vb = psi[ib]
        out[ia] = c * va - s * sgn * vb
        out[ib] = s * sgn * va + c * vb
        return out

    def statevector(self, theta: Sequence[float]) -> np.ndarray:
        psi = self.psi_init
        for val, ops in zip(theta, self._group_ops):
            th = float(val)
            for ia, ib, sgn, sc in ops:
                psi = self._apply_op(psi, ia, ib, sgn, sc * th)
        return psi

    def sparse_state(self, theta: Sequence[float]) -> SparseState:
        psi = self.statevector(theta)
        keep = np.abs(psi) > AMPLITUDE_PRUNE_TOL
        return self.sub_basis[keep].astype(np.int64, copy=True), psi[keep].astype(np.complex128, copy=True)

    def evaluate_ideal(self, theta: Sequence[float]) -> dict[str, float]:
        psi = self.statevector(theta)
        energy = float(np.dot(psi, self.H_sub @ psi))
        s2 = float(np.dot(psi, self.S2_sub @ psi))
        obj = energy + (self.spec.spin_penalty * s2 if self.spec.use_spin_penalty else 0.0)
        return {"energy_ha": energy, "s_squared": s2, "objective_ha": obj}

    def energy_and_grad(self, theta: Sequence[float]) -> tuple[float, np.ndarray]:
        states: list[np.ndarray] = [self.psi_init]
        psi = self.psi_init
        for val, ops in zip(theta, self._group_ops):
            th = float(val)
            for ia, ib, sgn, sc in ops:
                psi = self._apply_op(psi, ia, ib, sgn, sc * th)
                states.append(psi)

        Hpsi = self.H_obj_sub @ psi
        val_obj = float(np.dot(psi, Hpsi))
        lam = 2.0 * Hpsi
        grad = np.zeros(self.spec.n_params, dtype=np.float64)
        step = len(states) - 1
        for p_idx in range(self.spec.n_params - 1, -1, -1):
            ops = self._group_ops[p_idx]
            th = float(theta[p_idx])
            g_acc = 0.0
            for ia, ib, sgn, sc in reversed(ops):
                psi_after = states[step]
                if len(ia) > 0:
                    g_acc += sc * float(
                        np.sum(lam[ib] * sgn * psi_after[ia] - lam[ia] * sgn * psi_after[ib])
                    )
                    lam = self._apply_op(lam, ia, ib, sgn, -sc * th)
                step -= 1
            grad[p_idx] = g_acc
        return val_obj, grad

    def optimize_ideal(self, theta0: np.ndarray, maxiter: int = 600) -> dict[str, Any]:
        t_wall0 = time.perf_counter()
        t_cpu0 = time.process_time()

        def _shifted_obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            val, grad = self.energy_and_grad(x)
            return val - self.identity_coeff, grad

        res = minimize(
            _shifted_obj,
            np.asarray(theta0, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-8, "ftol": 1e-13, "maxiter": maxiter},
        )
        t_wall = time.perf_counter() - t_wall0
        t_cpu = time.process_time() - t_cpu0
        metrics = self.evaluate_ideal(res.x)
        return {
            "theta": [float(x) for x in res.x],
            "energy_ha": metrics["energy_ha"],
            "s_squared": metrics["s_squared"],
            "objective_ha": metrics["objective_ha"],
            "nit": int(res.nit),
            "nfev": int(res.nfev),
            "converged": bool(res.success),
            "message": str(res.message),
            "wall_time_s": float(t_wall),
            "cpu_time_s": float(t_cpu),
        }


# --- Sparse full-2^n statevector operations (O(1) lookup table for n_qubits <= 16) ------------


def make_place_buffer(n_qubits: int) -> np.ndarray:
    if not (1 <= n_qubits <= 16):
        raise ValueError(f"Sparse lookup buffer supports 1 <= n_qubits <= 16, got {n_qubits}")
    return np.full(1 << n_qubits, -1, dtype=np.int32)


def hf_sparse_state(n_orb: int, n_occ: int) -> SparseState:
    hf_z = jw_utils.hf_bitstring_index(n_orb, n_occ, n_occ)
    return np.array([hf_z], dtype=np.int64), np.array([1.0 + 0.0j], dtype=np.complex128)


def _prune_sparse(keys: np.ndarray, amps: np.ndarray) -> SparseState:
    if len(keys) <= 64:
        return keys, amps
    keep = (amps.real * amps.real + amps.imag * amps.imag) > (AMPLITUDE_PRUNE_TOL * AMPLITUDE_PRUNE_TOL)
    if np.all(keep):
        return keys, amps
    return keys[keep], amps[keep]


def _mix_sparse_1q(
    state: SparseState,
    q: int,
    m00: complex,
    m01: complex,
    m10: complex,
    m11: complex,
    place: np.ndarray,
) -> SparseState:
    keys, amps = state
    if len(keys) == 0:
        return keys, amps
    bit = (keys >> q) & 1
    partners = keys ^ (1 << q)
    place[keys] = np.arange(len(keys), dtype=np.int32)
    ppos = place[partners]
    place[keys] = -1

    absent = np.flatnonzero(ppos < 0)
    partner_amp = np.where(ppos >= 0, amps[np.maximum(ppos, 0)], 0.0j)
    own = np.where(bit == 0, m00, m11)
    across = np.where(bit == 0, m01, m10)
    mixed = own * amps + across * partner_amp

    if len(absent) == 0:
        return _prune_sparse(keys, mixed)

    new_factor = np.where(bit[absent] == 0, m10, m01)
    added_amps = new_factor * amps[absent]
    out_keys = np.concatenate((keys, partners[absent]))
    out_amps = np.concatenate((mixed, added_amps))
    return _prune_sparse(out_keys, out_amps)


def apply_gate_sparse(state: SparseState, gate: Gate, place: np.ndarray) -> SparseState:
    """Apply an elementary gate ('x', 'h', 'ry', 'cx') to a full-2^n SparseState."""
    kind = gate[0]
    keys, amps = state
    if kind == "x":
        return keys ^ (1 << gate[1]), amps
    if kind == "cx":
        c, t = gate[1], gate[2]
        return keys ^ (((keys >> c) & 1) << t), amps
    if kind == "h":
        return _mix_sparse_1q(
            state, gate[1], _INV_SQRT2, _INV_SQRT2, _INV_SQRT2, -_INV_SQRT2, place
        )
    if kind == "ry":
        half = 0.5 * float(gate[2])
        c, s = math.cos(half), math.sin(half)
        return _mix_sparse_1q(state, gate[1], c, -s, s, c, place)
    raise ValueError(f"Unsupported gate: {gate!r}")


def apply_gate_adjoint_sparse(state: SparseState, gate: Gate, place: np.ndarray) -> SparseState:
    """Apply the exact adjoint U^dag of an elementary gate to a SparseState."""
    if gate[0] == "ry":
        return apply_gate_sparse(state, ("ry", gate[1], -float(gate[2])), place)
    return apply_gate_sparse(state, gate, place)


def apply_ry_deriv_sparse(state: SparseState, q: int, place: np.ndarray) -> SparseState:
    """Apply d(RY(a))/da * RY(-a) = (1/2) * [[0, -1], [1, 0]] on qubit q."""
    return _mix_sparse_1q(state, q, 0.0, -0.5, 0.5, 0.0, place)


def apply_pauli_sparse(state: SparseState, qubits: Sequence[int], code: int) -> SparseState:
    """Apply exact Hermitian 1Q or 2Q Pauli operator encoded in base 4 (0=I, 1=X, 2=Y, 3=Z)."""
    keys, amps = state
    x_mask = 0
    z_mask = 0
    y_count = 0
    c = int(code)
    for q in reversed(qubits):
        c, digit = divmod(c, 4)
        if digit in (1, 2):
            x_mask |= 1 << q
        if digit in (2, 3):
            z_mask |= 1 << q
        if digit == 2:
            y_count += 1
    phase = (1j) ** (y_count % 4)
    if z_mask:
        parity = np.zeros(len(keys), dtype=np.int64)
        rem = z_mask
        while rem:
            lsb = rem & -rem
            q = lsb.bit_length() - 1
            parity ^= (keys >> q) & 1
            rem ^= lsb
        amps = amps * (phase * (1.0 - 2.0 * parity))
    elif phase != 1.0:
        amps = amps * phase
    if x_mask:
        keys = keys ^ x_mask
    return keys, amps


def apply_primitive_sparse(
    state: SparseState, prim: ExcitationPrimitive, theta: float, place: np.ndarray
) -> SparseState:
    """Exact full-2^n analytical block shortcut for one ExcitationPrimitive."""
    keys, amps = state
    if len(keys) == 0:
        return keys, amps
    phi = prim.scale * float(theta)
    c, s = math.cos(phi), math.sin(phi)
    if abs(s) <= 1e-15 and c > 0.0:
        return keys, amps

    is_a = ((keys & prim.src_mask) == prim.src_mask) & ((keys & prim.dst_mask) == 0)
    is_b = ((keys & prim.dst_mask) == prim.dst_mask) & ((keys & prim.src_mask) == 0)
    active_idx = np.flatnonzero(is_a | is_b)
    if len(active_idx) == 0:
        return keys, amps

    active_keys = keys[active_idx]
    partners = active_keys ^ prim.flip_mask
    place[keys] = np.arange(len(keys), dtype=np.int32)
    ppos = place[partners]
    place[keys] = -1

    absent_local = np.flatnonzero(ppos < 0)
    partner_amp = np.where(ppos >= 0, amps[np.maximum(ppos, 0)], 0.0j)
    if prim.parity_mask == 0:
        eff_sign = np.full(len(active_idx), float(prim.sign), dtype=np.float64)
    else:
        par = jw_utils._bit_parity(active_keys & prim.parity_mask, prim.n_qubits)
        eff_sign = float(prim.sign) * (1.0 - 2.0 * par.astype(np.float64))

    dir_sign = np.where(is_a[active_idx], -1.0, 1.0) * eff_sign
    out_amps = amps.copy()
    out_amps[active_idx] = c * amps[active_idx] + s * dir_sign * partner_amp

    if len(absent_local) == 0:
        return _prune_sparse(keys, out_amps)

    added_keys = partners[absent_local]
    added_amps = (-dir_sign[absent_local] * s) * amps[active_idx[absent_local]]
    out_keys = np.concatenate((keys, added_keys))
    out_amps = np.concatenate((out_amps, added_amps))
    return _prune_sparse(out_keys, out_amps)


def apply_primitive_deriv_dot_sparse(
    lam: SparseState, psi_after: SparseState, prim: ExcitationPrimitive, place: np.ndarray
) -> float:
    """Return Re(<lam | (scale * G_prim) | psi_after>) for exact sparse adjoint differentiation."""
    p_keys, p_amps = psi_after
    l_keys, l_amps = lam
    if len(p_keys) == 0 or len(l_keys) == 0:
        return 0.0

    is_a = ((p_keys & prim.src_mask) == prim.src_mask) & ((p_keys & prim.dst_mask) == 0)
    is_b = ((p_keys & prim.dst_mask) == prim.dst_mask) & ((p_keys & prim.src_mask) == 0)
    active_idx = np.flatnonzero(is_a | is_b)
    if len(active_idx) == 0:
        return 0.0

    active_keys = p_keys[active_idx]
    target_keys = active_keys ^ prim.flip_mask
    place[l_keys] = np.arange(len(l_keys), dtype=np.int32)
    lpos = place[target_keys]
    place[l_keys] = -1

    hit = lpos >= 0
    if not np.any(hit):
        return 0.0

    hit_idx = active_idx[hit]
    hit_keys = active_keys[hit]
    if prim.parity_mask == 0:
        eff_sign = float(prim.sign)
    else:
        par = jw_utils._bit_parity(hit_keys & prim.parity_mask, prim.n_qubits)
        eff_sign = float(prim.sign) * (1.0 - 2.0 * par.astype(np.float64))

    # G |a> = +eff_sign |b>, G |b> = -eff_sign |a>.
    sgn_to_target = np.where(is_a[hit_idx], 1.0, -1.0) * eff_sign
    dot = np.sum(l_amps[lpos[hit]].conj() * (sgn_to_target * p_amps[hit_idx]))
    return float(prim.scale * np.real(dot))


def sparse_inner_real(a: SparseState, b: SparseState, place: np.ndarray) -> float:
    """Return Re(<a | b>) between two full-2^n SparseStates."""
    ak, aa = a
    bk, ba = b
    if len(ak) == 0 or len(bk) == 0:
        return 0.0
    place[ak] = np.arange(len(ak), dtype=np.int32)
    pos = place[bk]
    place[ak] = -1
    hit = pos >= 0
    if not np.any(hit):
        return 0.0
    return float(np.real(np.sum(aa[pos[hit]].conj() * ba[hit])))


def apply_circuit_sparse(
    state: SparseState, gates: Sequence[Gate], place: np.ndarray
) -> SparseState:
    cur = state
    for gate in gates:
        cur = apply_gate_sparse(cur, gate, place)
    return cur
