"""Exact full-Hilbert QWC shot accounting, analytical QPE scaling, and Rule 2-7 scorer for EXP-004."""

from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np

import exp004_ansatz as ansatz
import jw_utils

__all__ = (
    "CHEMICAL_ACCURACY_HA",
    "CHEMICAL_ACCURACY_MHA",
    "COST_LIMIT_USD",
    "PREREGISTERED_TARGET_SYMMETRY",
    "QWC_SHOT_CAPS",
    "QWC_SHOT_CAP_CAS4",
    "QWC_SHOT_CAP_CAS6",
    "QWC_SHOT_CAP_CAS8",
    "REQUIRED_ACTIVE_SPACES",
    "REQUIRED_GEOMETRIES",
    "REQUIRED_SEEDS",
    "SEED_STD_LIMIT_MHA",
    "SPIN_PURITY_LIMIT",
    "WALL_TIME_LIMIT_S",
    "DenseQWCEnsembleAccumulator",
    "QWCGroup",
    "compute_qwc_shots_dm",
    "compute_qwc_shots_pure",
    "estimate_qpe_resources",
    "partition_qwc_groups",
    "score_exp004",
)

CHEMICAL_ACCURACY_MHA = 1.6
CHEMICAL_ACCURACY_HA = CHEMICAL_ACCURACY_MHA * 1e-3
SEED_STD_LIMIT_MHA = 0.5
SPIN_PURITY_LIMIT = 0.05
# Scalar per-space caps and tuple symmetry table so tools/check_scope_drift.py pins every threshold.
QWC_SHOT_CAP_CAS4 = 1_000_000
QWC_SHOT_CAP_CAS6 = 2_000_000
QWC_SHOT_CAP_CAS8 = 5_000_000
QWC_SHOT_CAPS = {4: QWC_SHOT_CAP_CAS4, 6: QWC_SHOT_CAP_CAS6, 8: QWC_SHOT_CAP_CAS8}
PREREGISTERED_TARGET_SYMMETRY = (
    ("uccsd", "d2h_ag"),
    ("uccgsd2", "d2h_ag"),
    ("qnp_hea", "c1_singlet"),
)
COST_LIMIT_USD = 0.0
WALL_TIME_LIMIT_S = 600.0
# Tuple literals so tools/check_scope_drift.py pins all scoring-domain invariants.
REQUIRED_GEOMETRIES = ("f00", "f05", "f10")
REQUIRED_ACTIVE_SPACES = (4, 6, 8)
REQUIRED_SEEDS = (0, 1, 2, 3, 4)

QWCGroup = tuple[dict[int, str], list[tuple[str, float, dict[int, str], int, int, int]]]


def _parse_pauli_ops(pauli_str: str) -> dict[int, str]:
    if pauli_str == "I":
        return {}
    return {int(tok[1:]): tok[0] for tok in pauli_str.split()}


def _qwc_product_masks(ops_a: dict[int, str], ops_b: dict[int, str]) -> tuple[int, int, int]:
    """Return (x_mask, z_mask, y_count) of P_a * P_b for two QWC Pauli strings.

    Because P_a and P_b commute qubit-wise, on every shared qubit their Pauli factors are identical
    (squaring to I with phase +1), so P_a * P_b is Hermitian with support equal to the symmetric
    difference of ops_a and ops_b.
    """
    xm = 0
    zm = 0
    yc = 0
    for q in set(ops_a) ^ set(ops_b):
        op = ops_a[q] if q in ops_a else ops_b[q]
        bit = 1 << q
        if op == "X":
            xm |= bit
        elif op == "Z":
            zm |= bit
        elif op == "Y":
            xm |= bit
            zm |= bit
            yc += 1
        else:
            raise ValueError(f"Unexpected Pauli operator {op!r}")
    return xm, zm, yc


def partition_qwc_groups(jw_terms: dict[str, float], n_qubits: int) -> list[QWCGroup]:
    """Partition non-identity Pauli terms via deterministic largest-coefficient-first QWC coloring."""
    non_id = [(pstr, float(c)) for pstr, c in jw_terms.items() if pstr != "I" and abs(float(c)) > 0.0]
    non_id.sort(key=lambda kv: (-abs(kv[1]), kv[0]))

    groups: list[QWCGroup] = []
    for pstr, coeff in non_id:
        ops = _parse_pauli_ops(pstr)
        xm, zm, yc = jw_utils.sparse_str_to_masks(pstr, n_qubits=n_qubits)
        item = (pstr, coeff, ops, xm, zm, yc)
        placed = False
        for g_ops, g_items in groups:
            if all(g_ops.get(q, op) == op for q, op in ops.items()):
                g_ops.update(ops)
                g_items.append(item)
                placed = True
                break
        if not placed:
            groups.append((dict(ops), [item]))
    return groups


def _dm_pauli_expectation(rho: np.ndarray, xm: int, zm: int, yc: int, n_qubits: int) -> float:
    """Exact full-Hilbert Tr(rho * P) on a dense 2^n x 2^n density matrix."""
    dim = rho.shape[0]
    basis = np.arange(dim, dtype=np.int64)
    phase = (1j) ** (yc % 4)
    signs = ansatz.pauli_z_signs(basis, zm, n_qubits)
    # Tr(rho * P) = sum_z <z | rho P | z> = sum_z phase * signs[z] * rho[z, z ^ xm]
    val = phase * np.sum(signs * rho[basis, basis ^ xm])
    return float(val.real)


def _assemble_qwc_metrics(
    groups: list[QWCGroup],
    exp_lookup: dict[tuple[int, int, int], float],
    one_norm_non_identity: float,
    p_ro: float,
    eps_ha: float = CHEMICAL_ACCURACY_HA,
) -> dict[str, Any]:
    """Assemble exact Rule 4 QWC shot count for given p_ro from precomputed <P> expectations."""
    if not (0.0 <= p_ro < 0.5):
        raise ValueError(f"p_ro must lie in [0, 0.5), got {p_ro}")
    inv_eta2 = (1.0 - 2.0 * float(p_ro)) ** (-2)

    sum_sigma = 0.0
    for _, g_items in groups:
        var_g = 0.0
        for idx_a, (_, ca, ops_a, xma, zma, yca) in enumerate(g_items):
            ea = exp_lookup[(xma, zma, yca % 4)]
            wt_a = len(ops_a)
            var_g += ca * ca * ((inv_eta2 ** wt_a) - ea * ea)
            for idx_b in range(idx_a + 1, len(g_items)):
                _, cb, ops_b, xmb, zmb, ycb = g_items[idx_b]
                eb = exp_lookup[(xmb, zmb, ycb % 4)]
                xmp, zmp, ycp = _qwc_product_masks(ops_a, ops_b)
                eab = exp_lookup[(xmp, zmp, ycp % 4)]
                overlap = len(ops_a.keys() & ops_b.keys())
                var_g += 2.0 * ca * cb * ((inv_eta2 ** overlap) * eab - ea * eb)
        sum_sigma += math.sqrt(max(0.0, var_g))

    n_qwc = int(math.ceil((sum_sigma / eps_ha) ** 2))
    naive_l1 = int(math.ceil((one_norm_non_identity / eps_ha) ** 2))
    return {
        "num_qwc_groups": len(groups),
        "p_ro": float(p_ro),
        "sum_sigma_ha": float(sum_sigma),
        "n_qwc_shots": n_qwc,
        "naive_l1_shots": naive_l1,
    }


def _collect_required_masks(groups: list[QWCGroup]) -> list[tuple[int, int, int]]:
    required: set[tuple[int, int, int]] = set()
    for _, g_items in groups:
        for idx_a, (_, _, ops_a, xma, zma, yca) in enumerate(g_items):
            required.add((xma, zma, yca % 4))
            for idx_b in range(idx_a + 1, len(g_items)):
                _, _, ops_b, _, _, _ = g_items[idx_b]
                xmp, zmp, ycp = _qwc_product_masks(ops_a, ops_b)
                required.add((xmp, zmp, ycp % 4))
    return sorted(required)


def _group_masks_by_xm(required: list[tuple[int, int, int]]) -> dict[int, list[tuple[int, int]]]:
    by_xm: dict[int, list[tuple[int, int]]] = {}
    for xm, zm, yc in required:
        by_xm.setdefault(xm, []).append((zm, yc))
    return by_xm


def _fwht_inplace(a: np.ndarray) -> np.ndarray:
    """In-place exact Fast Walsh-Hadamard Transform: a[z] <- sum_b (-1)^popcount(b & z) a[b]."""
    n = a.shape[0]
    h = 1
    while h < n:
        r = a.reshape(-1, 2, h)
        x = r[:, 0, :].copy()
        y = r[:, 1, :]
        r[:, 0, :] = x + y
        r[:, 1, :] = x - y
        h <<= 1
    return a


def _batch_dense_real_pauli_expectations(
    psi: np.ndarray,
    required_by_xm: dict[int, list[tuple[int, int]]],
    basis: np.ndarray,
) -> dict[tuple[int, int, int], float]:
    """Compute exact full-Hilbert <psi | P | psi> on a real float64 2^n statevector via FWHT.

    For real statevectors, any Pauli string with odd y_count is purely imaginary antisymmetric
    and has expectation 0.0 identically.
    """
    out: dict[tuple[int, int, int], float] = {}
    nz = np.flatnonzero(np.abs(psi) > 1e-15)
    p_nz = psi[nz] if len(nz) <= (len(psi) // 2) else None
    prod = np.empty_like(psi, dtype=np.float64)
    for xm, items in required_by_xm.items():
        even_items = [(zm, yc) for zm, yc in items if (yc & 1) == 0]
        for zm, yc in items:
            if yc & 1:
                out[(xm, zm, yc)] = 0.0
        if not even_items:
            continue
        if xm == 0:
            np.multiply(psi, psi, out=prod)
        elif p_nz is not None:
            prod.fill(0.0)
            prod[nz] = psi[nz ^ xm] * p_nz
        else:
            np.multiply(psi[basis ^ xm], psi, out=prod)
        _fwht_inplace(prod)
        for zm, yc in even_items:
            phase = 1.0 if (yc % 4) == 0 else -1.0
            out[(xm, zm, yc)] = phase * float(prod[zm])
    return out


def compute_qwc_shots_pure(
    psi: np.ndarray,
    jw_obj: dict[str, Any],
    p_ro: float = 0.0,
    groups: list[QWCGroup] | None = None,
) -> dict[str, Any]:
    """Compute exact full-Hilbert QWC shot budget on a dense real float64 2^n pure statevector."""
    n_qubits = int(jw_obj["n_qubits"])
    vec = np.asarray(psi, dtype=np.float64)
    if vec.ndim != 1 or vec.shape[0] != (1 << n_qubits):
        raise ValueError(f"Expected 1D statevector of length {1 << n_qubits}, got shape {vec.shape}")
    grp = partition_qwc_groups(jw_obj["terms"], n_qubits) if groups is None else groups
    by_xm = _group_masks_by_xm(_collect_required_masks(grp))
    basis = np.arange(1 << n_qubits, dtype=np.int64)
    exp_map = _batch_dense_real_pauli_expectations(vec, by_xm, basis)
    return _assemble_qwc_metrics(grp, exp_map, float(jw_obj["one_norm_non_identity"]), p_ro)


def compute_qwc_shots_dm(
    rho: np.ndarray,
    jw_obj: dict[str, Any],
    p_ro: float,
    groups: list[QWCGroup] | None = None,
) -> dict[str, Any]:
    """Compute exact full-Hilbert QWC shot budget on an exact 2^n x 2^n density matrix."""
    n_qubits = int(jw_obj["n_qubits"])
    grp = partition_qwc_groups(jw_obj["terms"], n_qubits) if groups is None else groups
    required = _collect_required_masks(grp)
    exp_map = {key: _dm_pauli_expectation(rho, key[0], key[1], key[2], n_qubits) for key in required}
    return _assemble_qwc_metrics(grp, exp_map, float(jw_obj["one_norm_non_identity"]), p_ro)


class DenseQWCEnsembleAccumulator:
    """Fold-buffered single-buffer FWHT QWC Pauli accumulator for dense float64 trajectories.

    Buffers one sequential fold of trajectories (e.g., 32 x 512 KiB = 16 MiB on cas8, allocated
    lazily only when trajectories arrive — zero idle RAM during CRN optimization), then loops
    ``xm`` in the outer loop using ONE reusable 2^n float64 buffer (512 KiB on cas8) that stays
    cache-local during trajectory accumulation and in-place FWHT before freeing the fold vectors.
    """

    def __init__(self, jw_obj: dict[str, Any], p_ro: float, n_traj: int) -> None:
        self.jw_obj = jw_obj
        self.n_qubits = int(jw_obj["n_qubits"])
        self.dim = 1 << self.n_qubits
        self.p_ro = float(p_ro)
        if isinstance(n_traj, bool) or not isinstance(n_traj, int) or n_traj < 0:
            raise ValueError(f"n_traj must be a non-negative int, got {n_traj!r}")
        self.n_traj = int(n_traj)
        self.groups = partition_qwc_groups(jw_obj["terms"], self.n_qubits)
        self.required = _collect_required_masks(self.groups)
        self.by_xm = _group_masks_by_xm(self.required)
        self.even_by_xm: dict[int, list[tuple[int, int]]] = {
            xm: [(zm, yc) for zm, yc in items if (yc & 1) == 0]
            for xm, items in self.by_xm.items()
            if any((yc & 1) == 0 for _, yc in items)
        }
        self.basis = np.arange(self.dim, dtype=np.int64)
        self.n_folds = 4 if self.n_traj >= 8 else 1
        base_sz, rem = divmod(self.n_traj, self.n_folds)
        self._chunk_sizes = [base_sz + (1 if f < rem else 0) for f in range(self.n_folds)]
        self._chunk_idx = 0
        self._fold_vecs: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        self.fold_sums: list[dict[tuple[int, int, int], float]] = []
        self.fold_counts: list[int] = []
        self.total_count = 0

    def _flush_chunk(self) -> None:
        if not self._fold_vecs:
            return
        exps: dict[tuple[int, int, int], float] = {key: 0.0 for key in self.required}
        prod_buf = np.empty(self.dim, dtype=np.float64)
        basis = self.basis
        for xm, even_items in self.even_by_xm.items():
            prod_buf.fill(0.0)
            if xm == 0:
                for psi, nz, p_nz in self._fold_vecs:
                    if nz is not None and p_nz is not None:
                        prod_buf[nz] += p_nz * p_nz
                    else:
                        prod_buf += psi * psi
            else:
                for psi, nz, p_nz in self._fold_vecs:
                    if nz is not None and p_nz is not None:
                        prod_buf[nz] += psi[nz ^ xm] * p_nz
                    else:
                        prod_buf += psi[basis ^ xm] * psi
            _fwht_inplace(prod_buf)
            for zm, yc in even_items:
                phase = 1.0 if (yc % 4) == 0 else -1.0
                exps[(xm, zm, yc)] = phase * float(prod_buf[zm])
        self.fold_sums.append(exps)
        self.fold_counts.append(len(self._fold_vecs))
        self._fold_vecs.clear()
        self._chunk_idx += 1

    def add_trajectory(self, psi: np.ndarray) -> None:
        if self.total_count >= self.n_traj:
            raise ValueError(
                f"DenseQWCEnsembleAccumulator received more trajectories than configured n_traj={self.n_traj}"
            )
        vec = np.asarray(psi, dtype=np.float64)
        if vec.ndim != 1 or vec.shape[0] != self.dim:
            raise ValueError(f"Expected 1D trajectory vector of length {self.dim}, got shape {vec.shape}")
        vec = vec.copy()
        nz = np.flatnonzero(np.abs(vec) > 1e-15)
        if len(nz) <= (self.dim // 2):
            self._fold_vecs.append((vec, nz, vec[nz]))
        else:
            self._fold_vecs.append((vec, None, None))
        self.total_count += 1
        if self._chunk_idx < self.n_folds and len(self._fold_vecs) >= self._chunk_sizes[self._chunk_idx]:
            self._flush_chunk()

    def finalize(self, ideal_vec: np.ndarray, p_zero_error: float) -> dict[str, Any]:
        ideal_arr = np.asarray(ideal_vec, dtype=np.float64)
        if ideal_arr.ndim != 1 or ideal_arr.shape[0] != self.dim:
            raise ValueError(
                f"Expected 1D ideal statevector of length {self.dim}, got shape {ideal_arr.shape}"
            )
        if p_zero_error < 1.0 and (self.n_traj == 0 or self.total_count != self.n_traj):
            raise ValueError(
                f"DenseQWCEnsembleAccumulator expected {self.n_traj} (> 0) trajectories before finalize(), "
                f"got {self.total_count}"
            )
        if self._fold_vecs:
            self._flush_chunk()
        ideal_exps = _batch_dense_real_pauli_expectations(ideal_arr, self.by_xm, self.basis)
        if self.total_count == 0 or p_zero_error >= 1.0:
            res = _assemble_qwc_metrics(
                self.groups, ideal_exps, float(self.jw_obj["one_norm_non_identity"]), self.p_ro
            )
            res["n_qwc_shots_se"] = 0.0
            return res

        w_err = 1.0 - float(p_zero_error)
        m = float(self.total_count)
        mean_exps = {
            key: float(p_zero_error) * ideal_exps[key]
            + w_err * (sum(fd[key] for fd in self.fold_sums) / m)
            for key in self.required
        }
        res = _assemble_qwc_metrics(
            self.groups, mean_exps, float(self.jw_obj["one_norm_non_identity"]), self.p_ro
        )
        if len(self.fold_sums) >= 4:
            fold_shots: list[float] = []
            for f_idx, f_sum in enumerate(self.fold_sums):
                fc = float(self.fold_counts[f_idx])
                f_exp = {
                    key: float(p_zero_error) * ideal_exps[key] + w_err * (f_sum[key] / fc)
                    for key in self.required
                }
                fold_shots.append(
                    float(
                        _assemble_qwc_metrics(
                            self.groups, f_exp, float(self.jw_obj["one_norm_non_identity"]), self.p_ro
                        )["n_qwc_shots"]
                    )
                )
            res["n_qwc_shots_se"] = float(statistics.stdev(fold_shots) / math.sqrt(len(fold_shots)))
        else:
            res["n_qwc_shots_se"] = 0.0
        return res


# --- Analytical Qubitization / QPE Resource Estimates -----------------------------------------


def estimate_qpe_resources(
    jw_obj: dict[str, Any], fci_info: dict[str, Any], eps_ha: float = CHEMICAL_ACCURACY_HA
) -> dict[str, Any]:
    """Analytical qubitization/QPE walk-operator and Pauli-LCU QROM scaling from frozen JW data."""
    n_qubits = int(jw_obj["n_qubits"])
    lam = float(jw_obj["one_norm_non_identity"])
    num_non_id_terms = int(jw_obj["num_pauli_terms"]) - (1 if "I" in jw_obj["terms"] else 0)
    walk_queries = int(math.ceil(math.pi * lam / (2.0 * eps_ha)))
    phase_ancillas = int(math.ceil(math.log2(max(2, walk_queries))))
    index_ancillas = int(math.ceil(math.log2(max(2, num_non_id_terms))))
    # Unoptimized Pauli-LCU QROM SELECT+PREPARE upper bound (~4 * L Toffolis per walk step;
    # 4 T gates per Toffoli via Gidney/Jones). Per single QPE run (before 1 / |c_HF|^2 repetitions).
    toffoli_per_walk = 4 * num_non_id_terms
    total_toffoli = walk_queries * toffoli_per_walk
    total_t_gates = 4 * total_toffoli
    # Logical qubits: system + LCU index + QPE phase + QROM elbow ancillas (~index_ancillas).
    logical_qubits_pauli_lcu = n_qubits + 2 * index_ancillas + phase_ancillas

    hf_ov_ag = float(fci_info["d2h_ag_hf_overlap_sq"])
    hf_ov_c1 = float(fci_info["hf_overlap_sq"])
    return {
        "n_system_qubits": n_qubits,
        "num_non_identity_terms": num_non_id_terms,
        "one_norm_non_identity_ha": lam,
        "target_precision_ha": float(eps_ha),
        "walk_operator_queries": walk_queries,
        "phase_ancilla_qubits": phase_ancillas,
        "index_ancilla_qubits": index_ancillas,
        "logical_qubits_pauli_lcu": logical_qubits_pauli_lcu,
        "toffoli_per_walk_pauli_lcu_upper": toffoli_per_walk,
        "total_toffoli_pauli_lcu_upper": total_toffoli,
        "total_t_gates_pauli_lcu_upper": total_t_gates,
        "hf_overlap_sq_d2h_ag": hf_ov_ag,
        "hf_overlap_sq_c1": hf_ov_c1,
        "hf_repetition_factor_d2h_ag": (1.0 / hf_ov_ag) if hf_ov_ag > 1e-12 else None,
        "hf_repetition_factor_c1": (1.0 / hf_ov_c1) if hf_ov_c1 > 1e-12 else None,
    }


# --- Deterministic Preregistered Rule 2-7 Scorer ----------------------------------------------


def _require_finite_float(value: Any, label: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric {label}, got {type(value).__name__}: {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"Out-of-range numeric {label}: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"Non-finite {label}: {value!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {out}")
    return out


def _require_strict_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer {label}, got {type(value).__name__}: {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be >= {min_value}, got {value}")
    return value


def _ref_energy(fci_info: dict[str, Any], target_symmetry: str) -> float:
    if target_symmetry == "d2h_ag":
        return _require_finite_float(fci_info["d2h_ag_singlet_energy_ha"], "d2h_ag_singlet_energy_ha")
    if target_symmetry == "c1_singlet":
        return _require_finite_float(fci_info["energy_ha"], "c1_singlet energy_ha")
    raise ValueError(f"Unknown target_symmetry: {target_symmetry!r}")


def _score_regime_space(
    cas_key: str,
    ncas: int,
    ansatz_name: str,
    target_symmetry: str,
    geom_runs: dict[str, dict[str, Any]],
    tier0_geoms: dict[str, Any],
    regime: str,
) -> dict[str, Any]:
    """Score one (ansatz, active_space, regime) block across f00, f05, f10 against Rules 2-7."""
    shot_cap = QWC_SHOT_CAPS[ncas]
    per_geom: dict[str, Any] = {}
    all_acc_pass = True
    all_spin_pass = True
    all_seed_5_of_5_pass = True
    all_seed_std_pass = True
    all_qwc_5_of_5_pass = True

    mean_energies: dict[str, float] = {}
    best_energies: dict[str, float] = {}
    ref_energies: dict[str, float] = {}

    required_seed_set = frozenset(REQUIRED_SEEDS)
    n_required_seeds = len(REQUIRED_SEEDS)

    for geom in REQUIRED_GEOMETRIES:
        fci_info = tier0_geoms[geom]["active_spaces"][cas_key]["fci"]
        e_ref = _ref_energy(fci_info, target_symmetry)
        e_ag = _require_finite_float(fci_info["d2h_ag_singlet_energy_ha"], "d2h_ag_singlet_energy_ha")
        ref_energies[geom] = e_ref

        seeds = geom_runs[geom][regime]["seeds"]
        if not isinstance(seeds, list) or len(seeds) != n_required_seeds:
            raise ValueError(
                f"Expected {n_required_seeds} seeds for {ansatz_name} {cas_key} {geom} {regime}, "
                f"got {len(seeds) if isinstance(seeds, list) else type(seeds).__name__}"
            )
        seed_ids = {_require_strict_int(s["seed"], f"{ansatz_name} {cas_key} {geom} {regime} seed") for s in seeds}
        if seed_ids != required_seed_set:
            raise ValueError(
                f"Expected distinct seed IDs {sorted(required_seed_set)} for "
                f"{ansatz_name} {cas_key} {geom} {regime}, got {sorted(seed_ids)}"
            )

        energies = [
            _require_finite_float(s["energy_ha"], f"{ansatz_name} {cas_key} {geom} {regime} energy_ha")
            for s in seeds
        ]
        s2_vals = [
            _require_finite_float(s["s_squared"], f"{ansatz_name} {cas_key} {geom} {regime} s_squared")
            for s in seeds
        ]
        se_mha_vals: list[float] = []
        for s in seeds:
            if regime == "primary_noisy" and "energy_se_ha" not in s:
                raise ValueError(
                    f"Missing energy_se_ha for {ansatz_name} {cas_key} {geom} {regime} seed {s['seed']}"
                )
            se_mha_vals.append(
                _require_finite_float(
                    s.get("energy_se_ha", 0.0),
                    f"{ansatz_name} {cas_key} {geom} {regime} energy_se_ha",
                    min_value=0.0,
                )
                * 1000.0
            )
        qwc_shots = [
            _require_strict_int(
                s["qwc"]["n_qwc_shots"],
                f"{ansatz_name} {cas_key} {geom} {regime} n_qwc_shots",
                min_value=1,
            )
            for s in seeds
        ]
        for s in seeds:
            if not isinstance(s.get("converged"), bool):
                raise ValueError(
                    f"Expected boolean converged flag for {ansatz_name} {cas_key} {geom} {regime} "
                    f"seed {s['seed']}, got {s.get('converged')!r}"
                )
        seeds_converged = sum(1 for s in seeds if s["converged"])

        abs_errs_mha = [abs(e - e_ref) * 1000.0 for e in energies]
        signed_errs_mha = [(e - e_ref) * 1000.0 for e in energies]
        signed_errs_ag_mha = [(e - e_ag) * 1000.0 for e in energies]
        abs_s2 = [abs(v) for v in s2_vals]

        mean_e = statistics.mean(energies)
        best_e = min(energies)
        mean_energies[geom] = mean_e
        best_energies[geom] = best_e

        std_sample_mha = statistics.stdev(energies) * 1000.0
        std_pop_mha = statistics.pstdev(energies) * 1000.0
        seeds_within_acc = sum(1 for err in abs_errs_mha if err <= CHEMICAL_ACCURACY_MHA)
        seeds_within_spin = sum(1 for s2 in abs_s2 if s2 <= SPIN_PURITY_LIMIT)
        seeds_within_qwc = sum(1 for sh in qwc_shots if sh <= shot_cap)

        g_acc = (abs(mean_e - e_ref) * 1000.0 <= CHEMICAL_ACCURACY_MHA) and (seeds_within_acc == n_required_seeds)
        g_spin = seeds_within_spin == n_required_seeds
        g_std = std_sample_mha <= SEED_STD_LIMIT_MHA
        g_qwc = seeds_within_qwc == n_required_seeds

        all_acc_pass = all_acc_pass and g_acc
        all_spin_pass = all_spin_pass and g_spin
        all_seed_5_of_5_pass = all_seed_5_of_5_pass and (seeds_within_acc == n_required_seeds)
        all_seed_std_pass = all_seed_std_pass and g_std
        all_qwc_5_of_5_pass = all_qwc_5_of_5_pass and g_qwc

        try:
            mean_qwc = float(statistics.mean(qwc_shots))
        except OverflowError as exc:
            raise ValueError(f"Out-of-range qwc_shots mean for {ansatz_name} {cas_key} {geom}") from exc
        if not math.isfinite(mean_qwc):
            raise ValueError(f"Non-finite qwc_shots mean for {ansatz_name} {cas_key} {geom}")

        per_geom[geom] = {
            "ref_energy_ha": e_ref,
            "mean_energy_ha": mean_e,
            "best_energy_ha": best_e,
            "mean_error_mha": (mean_e - e_ref) * 1000.0,
            "best_error_mha": (best_e - e_ref) * 1000.0,
            "max_abs_error_mha": max(abs_errs_mha),
            "max_energy_se_mha": max(se_mha_vals),
            "mean_error_vs_d2h_ag_mha": statistics.mean(signed_errs_ag_mha),
            "seed_std_sample_mha": std_sample_mha,
            "seed_std_pop_mha": std_pop_mha,
            "max_abs_s_squared": max(abs_s2),
            "mean_s_squared": statistics.mean(s2_vals),
            "max_qwc_shots": max(qwc_shots),
            "mean_qwc_shots": mean_qwc,
            "seeds_converged": seeds_converged,
            "seeds_within_1p6_mha": seeds_within_acc,
            "seeds_within_spin_limit": seeds_within_spin,
            "seeds_within_qwc_cap": seeds_within_qwc,
            "signed_errors_mha": signed_errs_mha,
        }

    # Isomerization gap Delta E = E(f00) - E(f10)
    delta_e_ref_mha = (ref_energies["f00"] - ref_energies["f10"]) * 1000.0
    delta_e_mean_mha = (mean_energies["f00"] - mean_energies["f10"]) * 1000.0
    delta_e_best_mha = (best_energies["f00"] - best_energies["f10"]) * 1000.0
    delta_e_err_mha = delta_e_mean_mha - delta_e_ref_mha
    delta_e_pass = abs(delta_e_err_mha) <= CHEMICAL_ACCURACY_MHA

    passed_all = (
        all_acc_pass
        and delta_e_pass
        and all_spin_pass
        and all_seed_5_of_5_pass
        and all_seed_std_pass
        and all_qwc_5_of_5_pass
    )
    return {
        "shot_cap": shot_cap,
        "per_geometry": per_geom,
        "delta_e_ref_mha": delta_e_ref_mha,
        "delta_e_mean_mha": delta_e_mean_mha,
        "delta_e_best_mha": delta_e_best_mha,
        "delta_e_error_mha": delta_e_err_mha,
        "gates": {
            "accuracy_geometries": all_acc_pass,
            "accuracy_delta_e": delta_e_pass,
            "spin_purity": all_spin_pass,
            "seeds_5_of_5_accuracy": all_seed_5_of_5_pass,
            "seed_std": all_seed_std_pass,
            "qwc_shots_5_of_5": all_qwc_5_of_5_pass,
        },
        "passed": passed_all,
    }


def score_exp004(results: dict[str, Any], tier0_receipt: dict[str, Any]) -> dict[str, Any]:
    """Deterministically apply EXP-004 preregistered Rules 2-7 to a Tier-1 results payload."""
    tier0_geoms = tier0_receipt["geometries"]
    op = results["operational"]
    marginal_cost_usd = _require_finite_float(
        op["marginal_cloud_cost_usd"], "marginal_cloud_cost_usd", min_value=0.0
    )
    cost_pass = marginal_cost_usd <= COST_LIMIT_USD
    per_geom_wall = op["per_geometry_wall_time_s"]
    if not isinstance(per_geom_wall, dict) or set(per_geom_wall.keys()) != set(REQUIRED_GEOMETRIES):
        raise ValueError(
            f"per_geometry_wall_time_s must have exact keys {sorted(REQUIRED_GEOMETRIES)}, "
            f"got {sorted(per_geom_wall.keys()) if isinstance(per_geom_wall, dict) else type(per_geom_wall).__name__}"
        )
    wall_vals = [
        _require_finite_float(per_geom_wall[g], f"per_geometry_wall_time_s[{g}]", min_value=0.0)
        for g in REQUIRED_GEOMETRIES
    ]
    max_geom_wall = max(wall_vals)
    wall_bound_pass = max_geom_wall <= WALL_TIME_LIMIT_S

    expected_sym = dict(PREREGISTERED_TARGET_SYMMETRY)
    ansatz_scores: dict[str, Any] = {}
    any_ansatz_passed_all = False

    for ansatz_name in ansatz.ANSATZ_NAMES:
        ans_data = results["ansatze"][ansatz_name]
        target_sym = str(ans_data["target_symmetry"])
        if target_sym != expected_sym[ansatz_name]:
            raise ValueError(
                f"target_symmetry mismatch for {ansatz_name!r}: expected "
                f"{expected_sym[ansatz_name]!r}, got {target_sym!r}"
            )
        by_space: dict[str, Any] = {}
        passed_all_spaces_and_regimes = True

        for ncas in REQUIRED_ACTIVE_SPACES:
            cas_key = f"cas{ncas}"
            geom_runs = ans_data["active_spaces"][cas_key]["geometries"]
            ideal_score = _score_regime_space(
                cas_key, ncas, ansatz_name, target_sym, geom_runs, tier0_geoms, "ideal"
            )
            noisy_score = _score_regime_space(
                cas_key, ncas, ansatz_name, target_sym, geom_runs, tier0_geoms, "primary_noisy"
            )
            space_passed = ideal_score["passed"] and noisy_score["passed"]
            passed_all_spaces_and_regimes = passed_all_spaces_and_regimes and space_passed
            by_space[cas_key] = {
                "ideal": ideal_score,
                "primary_noisy": noisy_score,
                "passed_both_regimes": space_passed,
            }

        # Rule 7 (EXP-004.md): per-ansatz gate covers accuracy, Delta E, spin purity, 5/5 seeds,
        # seed std, QWC shots, and <= 0.00 USD Tier-1 cost across cas4/cas6/cas8 in both regimes.
        # Combined multi-ansatz wall-clock time is tracked separately in operational_gates so a
        # slow companion ansatz cannot disqualify an independently passing ansatz.
        overall_pass = passed_all_spaces_and_regimes and cost_pass
        any_ansatz_passed_all = any_ansatz_passed_all or overall_pass
        ansatz_scores[ansatz_name] = {
            "target_symmetry": target_sym,
            "active_spaces": by_space,
            "passed_all_primary_gates": overall_pass,
        }

    # Rule 6: local CPU bare model cluster can never return "helpful-in-project".
    # Rule 7: "continue research" iff >= 1 ansatz clears all primary gates across cas4, cas6, cas8
    # in both ideal and primary noisy regimes; otherwise "defer".
    verdict = "worked-no-advantage"
    project_decision = "continue research" if any_ansatz_passed_all else "defer"

    return {
        "schema_version": 1,
        "verdict": verdict,
        "project_decision": project_decision,
        "any_ansatz_passed_all_primary_gates": any_ansatz_passed_all,
        "operational_gates": {
            "marginal_cloud_cost_usd": marginal_cost_usd,
            "cost_pass": cost_pass,
            "max_geometry_wall_time_s": max_geom_wall,
            "wall_time_bound_pass": wall_bound_pass,
        },
        "ansatze": ansatz_scores,
    }
