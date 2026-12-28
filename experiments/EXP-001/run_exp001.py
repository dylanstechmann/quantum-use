#!/usr/bin/env python3
"""EXP-001: 16-qubit robotics quadratic task assignment (statevector QAOA vs. SciPy HiGHS MILP).

Deterministic local CPU benchmark comparing noiseless Penalty-QUBO QAOA (p = 1, 2, 3,
standard X-mixer, multi-start COBYLA, 4,096 sampled shots per seed) against exact
McCormick-linearized SciPy HiGHS MILP across 20 seeded 4x4 multi-robot assignment
instances with pairwise workspace-conflict penalties and handoff synergies.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp, minimize

EXP_DIR = Path(__file__).resolve().parent
INSTANCES_PATH = EXP_DIR / "instances.json"
FROZEN_INSTANCES_SHA256 = "89db395551e33f689ecc1ec116bc121874fbb7882930ccc3952e18fea49b1146"
MAX_INSTANCES_BYTES = 128 * 1024

DEFAULT_SEED = 20261227
DEFAULT_NUM_INSTANCES = 20
DEFAULT_NUM_ROBOTS = 4
DEFAULT_NUM_TASKS = 4
DEFAULT_COUPLING_DENSITY = 0.5
DEFAULT_DEPTHS = (1, 2, 3)
DEFAULT_NUM_RESTARTS = 5
DEFAULT_MAXITER = 150
DEFAULT_SHOTS = 4096


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def generate_instances(
    num_instances: int = DEFAULT_NUM_INSTANCES,
    num_robots: int = DEFAULT_NUM_ROBOTS,
    num_tasks: int = DEFAULT_NUM_TASKS,
    seed: int = DEFAULT_SEED,
    coupling_density: float = DEFAULT_COUPLING_DENSITY,
) -> dict[str, Any]:
    """Generate deterministic bounded multi-robot quadratic assignment instances."""
    rng = np.random.default_rng(seed)
    n_vars = num_robots * num_tasks
    candidate_pairs = [
        (a, b)
        for a in range(n_vars)
        for b in range(a + 1, n_vars)
        if (a // num_tasks) != (b // num_tasks) and (a % num_tasks) != (b % num_tasks)
    ]

    instances: list[dict[str, Any]] = []
    for idx in range(num_instances):
        linear_costs = [round(float(v), 3) for v in rng.uniform(5.0, 15.0, size=n_vars)]
        couplings: list[list[Any]] = []
        for a, b in candidate_pairs:
            if rng.random() < coupling_density:
                w = round(float(rng.uniform(-2.0, 4.0)), 3)
                if w != 0.0:
                    couplings.append([a, b, w])

        # Certified penalty weight strictly exceeds max feasible-vs-infeasible objective swing.
        penalty = round(1.0 + sum(abs(v) for v in linear_costs) + sum(abs(w) for _, _, w in couplings), 3)
        instances.append(
            {
                "instance_id": f"inst-{idx + 1:02d}",
                "num_robots": num_robots,
                "num_tasks": num_tasks,
                "linear_costs": linear_costs,
                "pairwise_couplings": couplings,
                "penalty_weight": penalty,
            }
        )

    return {
        "schema_version": 1,
        "experiment_id": "EXP-001",
        "seed": seed,
        "num_instances": num_instances,
        "num_robots": num_robots,
        "num_tasks": num_tasks,
        "coupling_density": coupling_density,
        "instances": instances,
    }


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_canonical_json(path: Path, payload: dict[str, Any]) -> str:
    raw = canonical_json_bytes(payload)
    # Exclusive creation also protects against aliases and files created after preflight.
    with path.open("xb") as output:
        output.write(raw)
    return sha256_bytes(raw)


def load_or_generate_instances(path: Path = INSTANCES_PATH, regenerate: bool = False) -> tuple[dict[str, Any], str]:
    if regenerate:
        dataset = generate_instances()
        if sha256_bytes(canonical_json_bytes(dataset)) != FROZEN_INSTANCES_SHA256:
            raise ValueError("Generated data differ from the frozen suite; use the recorded dependency versions")
        digest = write_canonical_json(path, dataset)
        return dataset, digest
    if not path.is_file():
        raise ValueError(f"Expected a regular instances JSON file: {path}")
    with path.open("rb") as source:
        raw = source.read(MAX_INSTANCES_BYTES + 1)
    if len(raw) > MAX_INSTANCES_BYTES:
        raise ValueError(f"Instances JSON exceeds {MAX_INSTANCES_BYTES} bytes: {path}")
    dataset = json.loads(raw.decode("utf-8"))
    digest = sha256_bytes(raw)
    if digest != FROZEN_INSTANCES_SHA256:
        # Allow seeded prefixes for smoke tests, not arbitrary dimensions or solver inputs.
        count = dataset.get("num_instances") if isinstance(dataset, dict) else None
        if (
            type(count) is not int
            or not 1 <= count <= DEFAULT_NUM_INSTANCES
            or canonical_json_bytes(dataset) != canonical_json_bytes(generate_instances(num_instances=count))
        ):
            raise ValueError("Instances JSON must match the frozen EXP-001 data or a seeded prefix")
    return dataset, digest


def is_feasible_assignment(bits: np.ndarray, num_robots: int, num_tasks: int) -> bool:
    grid = bits.reshape((num_robots, num_tasks))
    return bool(np.all(grid.sum(axis=1) == 1) and np.all(grid.sum(axis=0) == 1))


def evaluate_constrained_objective(instance: dict[str, Any], bits: np.ndarray) -> float:
    total = float(np.dot(instance["linear_costs"], bits))
    for a, b, w in instance["pairwise_couplings"]:
        if bits[a] and bits[b]:
            total += float(w)
    return total


def build_qubo(instance: dict[str, Any]) -> tuple[np.ndarray, dict[tuple[int, int], float], float]:
    """Build exact penalty-QUBO linear terms, upper-triangular quadratic terms, and constant offset.

    E(x) = offset + sum_i linear[i] * x_i + sum_{a<b} quad[(a,b)] * x_a * x_b
    equals the constrained objective exactly on every feasible bijective assignment.
    """
    r_cnt = int(instance["num_robots"])
    t_cnt = int(instance["num_tasks"])
    n_vars = r_cnt * t_cnt
    penalty = float(instance["penalty_weight"])

    linear = np.array(instance["linear_costs"], dtype=np.float64) - 2.0 * penalty
    quad: dict[tuple[int, int], float] = {}

    for a, b, w in instance["pairwise_couplings"]:
        key = (int(a), int(b)) if a < b else (int(b), int(a))
        quad[key] = quad.get(key, 0.0) + float(w)

    # Same-robot row penalties: P * (sum_t x_{r,t} - 1)^2
    for r in range(r_cnt):
        row_vars = [r * t_cnt + t for t in range(t_cnt)]
        for i, a in enumerate(row_vars):
            for b in row_vars[i + 1 :]:
                quad[(a, b)] = quad.get((a, b), 0.0) + 2.0 * penalty

    # Same-task column penalties: P * (sum_r x_{r,t} - 1)^2
    for t in range(t_cnt):
        col_vars = [r * t_cnt + t for r in range(r_cnt)]
        for i, a in enumerate(col_vars):
            for b in col_vars[i + 1 :]:
                quad[(a, b)] = quad.get((a, b), 0.0) + 2.0 * penalty

    quad = {pair: val for pair, val in quad.items() if abs(val) > 1e-12}
    offset = penalty * float(r_cnt + t_cnt)
    return linear, quad, offset


def qubo_diagonal_energies(instance: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Compute exact QUBO energy E(z) for all 2^n computational basis states z."""
    linear, quad, offset = build_qubo(instance)
    n_vars = len(linear)
    dim = 1 << n_vars
    states = np.arange(dim, dtype=np.uint32)
    bits = np.empty((n_vars, dim), dtype=np.uint8)
    for q in range(n_vars):
        bits[q] = (states >> q) & 1

    energies = np.full(dim, offset, dtype=np.float64)
    for q in range(n_vars):
        if linear[q] != 0.0:
            energies += linear[q] * bits[q]
    for (a, b), coeff in quad.items():
        energies += coeff * (bits[a] & bits[b])
    return energies, len(quad)


def feasible_state_indices(num_robots: int, num_tasks: int) -> np.ndarray:
    """Return integer basis indices for all valid bijective robot-task assignments."""
    if num_robots != num_tasks:
        raise ValueError("Bijective assignment requires num_robots == num_tasks")
    indices: list[int] = []
    for perm in itertools.permutations(range(num_tasks)):
        z = 0
        for r, t in enumerate(perm):
            z |= 1 << (r * num_tasks + t)
        indices.append(z)
    return np.array(sorted(indices), dtype=np.int64)


def bitstring_to_array(z: int, n_vars: int) -> np.ndarray:
    return np.array([(z >> q) & 1 for q in range(n_vars)], dtype=np.uint8)


def solve_bruteforce_feasible(instance: dict[str, Any]) -> dict[str, Any]:
    """Exact permutation enumeration over all R! feasible assignments for certification."""
    r_cnt = int(instance["num_robots"])
    t_cnt = int(instance["num_tasks"])
    n_vars = r_cnt * t_cnt
    best_obj = math.inf
    best_z = -1
    for z in feasible_state_indices(r_cnt, t_cnt):
        obj = evaluate_constrained_objective(instance, bitstring_to_array(int(z), n_vars))
        if obj < best_obj:
            best_obj = obj
            best_z = int(z)
    return {"objective": best_obj, "state_index": best_z}


def solve_milp_highs(instance: dict[str, Any]) -> dict[str, Any]:
    """Solve exact quadratic assignment via McCormick-linearized SciPy HiGHS MILP."""
    t0 = time.perf_counter()
    r_cnt = int(instance["num_robots"])
    t_cnt = int(instance["num_tasks"])
    n_vars = r_cnt * t_cnt
    couplings = instance["pairwise_couplings"]
    k_cnt = len(couplings)
    total_vars = n_vars + k_cnt

    c = np.zeros(total_vars, dtype=np.float64)
    c[:n_vars] = np.array(instance["linear_costs"], dtype=np.float64)
    for k, (_, _, w) in enumerate(couplings):
        c[n_vars + k] = float(w)

    # x_i binary; McCormick y_k in [0, 1] is automatically integral at integer x.
    integrality = np.zeros(total_vars, dtype=np.int8)
    integrality[:n_vars] = 1
    bounds = Bounds(np.zeros(total_vars), np.ones(total_vars))

    n_eq = r_cnt + t_cnt
    n_ineq = 3 * k_cnt
    a_mat = np.zeros((n_eq + n_ineq, total_vars), dtype=np.float64)
    lb = np.full(n_eq + n_ineq, -np.inf, dtype=np.float64)
    ub = np.full(n_eq + n_ineq, np.inf, dtype=np.float64)

    row = 0
    for r in range(r_cnt):
        for t in range(t_cnt):
            a_mat[row, r * t_cnt + t] = 1.0
        lb[row] = 1.0
        ub[row] = 1.0
        row += 1
    for t in range(t_cnt):
        for r in range(r_cnt):
            a_mat[row, r * t_cnt + t] = 1.0
        lb[row] = 1.0
        ub[row] = 1.0
        row += 1

    for k, (a, b, _) in enumerate(couplings):
        y_col = n_vars + k
        # y_k - x_a <= 0
        a_mat[row, y_col] = 1.0
        a_mat[row, int(a)] = -1.0
        ub[row] = 0.0
        row += 1
        # y_k - x_b <= 0
        a_mat[row, y_col] = 1.0
        a_mat[row, int(b)] = -1.0
        ub[row] = 0.0
        row += 1
        # x_a + x_b - y_k <= 1
        a_mat[row, int(a)] = 1.0
        a_mat[row, int(b)] = 1.0
        a_mat[row, y_col] = -1.0
        ub[row] = 1.0
        row += 1

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(a_mat, lb, ub),
    )
    elapsed = time.perf_counter() - t0
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS MILP failed on {instance['instance_id']}: {res.message}")

    x_bits = np.rint(res.x[:n_vars]).astype(np.uint8)
    feasible = is_feasible_assignment(x_bits, r_cnt, t_cnt)
    exact_obj = evaluate_constrained_objective(instance, x_bits)
    state_idx = sum(int(x_bits[q]) << q for q in range(n_vars))
    return {
        "objective": exact_obj,
        "milp_fun": float(res.fun),
        "state_index": state_idx,
        "feasible": feasible,
        "solve_time_s": elapsed,
        "status": int(res.status),
    }


def qaoa_statevector(
    cost_diag: np.ndarray,
    n_qubits: int,
    gammas: np.ndarray,
    betas: np.ndarray,
    gamma_scale: float = 1.0,
) -> np.ndarray:
    """Compute exact noiseless QAOA final statevector using bit-strided X-mixer updates."""
    dim = 1 << n_qubits
    psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
    scaled_cost = cost_diag / gamma_scale

    for gamma, beta in zip(gammas, betas):
        psi *= np.exp((-1j * float(gamma)) * scaled_cost)
        cb = math.cos(float(beta))
        sb = -1j * math.sin(float(beta))
        for q in range(n_qubits):
            view = psi.reshape((-1, 2, 1 << q))
            p0 = view[:, 0, :].copy()
            p1 = view[:, 1, :].copy()
            view[:, 0, :] = cb * p0 + sb * p1
            view[:, 1, :] = sb * p0 + cb * p1
    return psi


def run_qaoa_instance(
    instance: dict[str, Any],
    cost_diag: np.ndarray,
    zz_pairs: int,
    feasible_indices: np.ndarray,
    optimal_obj: float,
    depth: int,
    num_restarts: int = DEFAULT_NUM_RESTARTS,
    maxiter: int = DEFAULT_MAXITER,
    shots: int = DEFAULT_SHOTS,
    base_seed: int = DEFAULT_SEED,
    instance_idx: int = 0,
) -> dict[str, Any]:
    """Run multi-start COBYLA Penalty-QUBO QAOA and finite-shot sampling for one instance & depth."""
    r_cnt = int(instance["num_robots"])
    t_cnt = int(instance["num_tasks"])
    n_qubits = r_cnt * t_cnt
    gamma_scale = float(instance["penalty_weight"])
    feasible_set = set(int(z) for z in feasible_indices)
    optimal_states = {
        int(z) for z in feasible_indices if abs(float(cost_diag[int(z)]) - optimal_obj) <= 1e-9
    }

    seed_runs: list[dict[str, Any]] = []
    for restart_idx in range(num_restarts):
        run_seed = base_seed + instance_idx * 1000 + depth * 100 + restart_idx
        rng = np.random.default_rng(run_seed)
        init_params = np.concatenate(
            [rng.uniform(0.0, 2.0 * math.pi, size=depth), rng.uniform(0.0, math.pi, size=depth)]
        )

        eval_count = 0

        def objective(params: np.ndarray) -> float:
            nonlocal eval_count
            eval_count += 1
            gammas = params[:depth]
            betas = params[depth:]
            psi = qaoa_statevector(cost_diag, n_qubits, gammas, betas, gamma_scale=gamma_scale)
            probs = psi.real * psi.real + psi.imag * psi.imag
            return float(np.dot(probs, cost_diag))

        t0 = time.perf_counter()
        opt = minimize(
            objective,
            init_params,
            method="COBYLA",
            options={"maxiter": maxiter, "rhobeg": 0.5, "tol": 1e-4},
        )
        psi_final = qaoa_statevector(
            cost_diag, n_qubits, opt.x[:depth], opt.x[depth:], gamma_scale=gamma_scale
        )
        probs = psi_final.real * psi_final.real + psi_final.imag * psi_final.imag
        probs = probs / float(np.sum(probs))

        # Finite-shot sampling from exact statevector probability distribution.
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        u = rng.random(shots)
        sampled = np.searchsorted(cdf, u, side="right")
        sampled = np.minimum(sampled, len(probs) - 1)
        solve_time_s = time.perf_counter() - t0

        sampled_energies = cost_diag[sampled]
        best_raw_pos = int(np.argmin(sampled_energies))
        best_raw_state = int(sampled[best_raw_pos])
        best_raw_energy = float(sampled_energies[best_raw_pos])
        best_raw_feasible = best_raw_state in feasible_set

        feas_mask = np.isin(sampled, feasible_indices)
        feas_shots = int(np.sum(feas_mask))
        feas_rate = feas_shots / float(shots)

        if feas_shots > 0:
            feas_samples = sampled[feas_mask]
            best_feas_state = int(feas_samples[np.argmin(cost_diag[feas_samples])])
            best_feas_obj = float(cost_diag[best_feas_state])
            best_feas_gap_pct = (
                0.0 if math.isclose(best_feas_obj, optimal_obj, rel_tol=0.0, abs_tol=1e-9)
                else ((best_feas_obj - optimal_obj) / optimal_obj) * 100.0
            )
        else:
            best_feas_state = None
            best_feas_obj = None
            best_feas_gap_pct = None

        exact_feas_prob = float(np.sum(probs[feasible_indices]))
        exact_opt_prob = float(sum(probs[z] for z in optimal_states))
        exact_exp_energy = float(np.dot(probs, cost_diag))

        seed_runs.append(
            {
                "restart": restart_idx,
                "seed": run_seed,
                "evals": eval_count,
                "optimizer_converged": bool(opt.success),
                "optimizer_status": int(opt.status),
                "solve_time_s": solve_time_s,
                "exact_expected_energy": exact_exp_energy,
                "exact_feasible_prob": exact_feas_prob,
                "exact_optimal_prob": exact_opt_prob,
                "sampled_feasible_shots": feas_shots,
                "sampled_feasible_rate": feas_rate,
                "best_raw_feasible": best_raw_feasible,
                "best_raw_state_index": best_raw_state,
                "best_raw_energy": best_raw_energy,
                "best_feasible_state_index": best_feas_state,
                "best_feasible_objective": best_feas_obj,
                "best_feasible_gap_pct": best_feas_gap_pct,
                "gammas_scaled": [float(g) for g in opt.x[:depth]],
                "betas": [float(b) for b in opt.x[depth:]],
            }
        )

    # Best-of-restarts selection by lowest exact QAOA expected energy (unsupervised by true optimum).
    best_restart = min(seed_runs, key=lambda item: item["exact_expected_energy"])
    seed_gaps = [item["best_feasible_gap_pct"] for item in seed_runs if item["best_feasible_gap_pct"] is not None]
    seed_feas_rates = [item["sampled_feasible_rate"] for item in seed_runs]
    total_time_s = sum(item["solve_time_s"] for item in seed_runs)

    return {
        "depth": depth,
        "zz_pairs_per_layer": zz_pairs,
        "two_qubit_cx_gates": 2 * depth * zz_pairs,
        "single_qubit_gates": n_qubits + depth * (2 * n_qubits),
        "total_time_5_restarts_s": total_time_s,
        "median_restart_time_s": statistics.median(item["solve_time_s"] for item in seed_runs),
        "best_energy_restart": best_restart["restart"],
        "best_energy_restart_feasible": best_restart["best_feasible_objective"] is not None,
        "best_energy_restart_gap_pct": best_restart["best_feasible_gap_pct"],
        "best_energy_restart_raw_feasible": best_restart["best_raw_feasible"],
        "best_energy_restart_feasible_rate": best_restart["sampled_feasible_rate"],
        "best_energy_restart_exact_feasible_prob": best_restart["exact_feasible_prob"],
        "best_energy_restart_exact_optimal_prob": best_restart["exact_optimal_prob"],
        "mean_seed_feasible_rate": statistics.mean(seed_feas_rates),
        "feasible_seed_count": len(seed_gaps),
        "mean_seed_gap_pct": statistics.mean(seed_gaps) if seed_gaps else None,
        "std_seed_gap_pct": statistics.pstdev(seed_gaps) if len(seed_gaps) > 1 else None,
        "restarts": seed_runs,
    }


def cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def summarize_depth(instance_results: list[dict[str, Any]], depth_key: str) -> dict[str, Any]:
    entries = [item["qaoa"][depth_key] for item in instance_results]
    n_inst = len(entries)
    best_restart_gaps = [
        e["best_energy_restart_gap_pct"] for e in entries if e["best_energy_restart_gap_pct"] is not None
    ]
    all_seed_gaps = [
        r["best_feasible_gap_pct"]
        for e in entries
        for r in e["restarts"]
        if r["best_feasible_gap_pct"] is not None
    ]
    all_seed_feas_rates = [r["sampled_feasible_rate"] for e in entries for r in e["restarts"]]
    all_seed_raw_feas = [r["best_raw_feasible"] for e in entries for r in e["restarts"]]
    all_seed_exact_feas_prob = [r["exact_feasible_prob"] for e in entries for r in e["restarts"]]
    all_seed_exact_opt_prob = [r["exact_optimal_prob"] for e in entries for r in e["restarts"]]
    per_instance_seed_stds = [
        e["std_seed_gap_pct"] for e in entries if e["std_seed_gap_pct"] is not None
    ]

    # Seed means used for reliability must cover the same complete suite.
    num_restarts = len(entries[0]["restarts"])
    suite_mean_gap_by_seed: list[float] = []
    for s_idx in range(num_restarts):
        s_gaps = [
            e["restarts"][s_idx]["best_feasible_gap_pct"]
            for e in entries
            if e["restarts"][s_idx]["best_feasible_gap_pct"] is not None
        ]
        if len(s_gaps) == n_inst:
            suite_mean_gap_by_seed.append(statistics.mean(s_gaps))

    return {
        "depth": int(depth_key.removeprefix("p")),
        "mean_zz_pairs_per_layer": statistics.mean(e["zz_pairs_per_layer"] for e in entries),
        "mean_two_qubit_cx_gates": statistics.mean(e["two_qubit_cx_gates"] for e in entries),
        "single_qubit_gates": entries[0]["single_qubit_gates"],
        "instances_with_feasible_best_restart": len(best_restart_gaps),
        "instances_with_feasible_any_restart": sum(1 for e in entries if e["feasible_seed_count"] > 0),
        "total_instances": n_inst,
        "seed_runs_with_feasible_shot": len(all_seed_gaps),
        "total_seed_runs": len(all_seed_feas_rates),
        "complete_seed_suites": len(suite_mean_gap_by_seed),
        "mean_best_restart_gap_pct": statistics.mean(best_restart_gaps) if best_restart_gaps else None,
        "median_best_restart_gap_pct": statistics.median(best_restart_gaps) if best_restart_gaps else None,
        "mean_all_seeds_gap_pct": statistics.mean(all_seed_gaps) if all_seed_gaps else None,
        "mean_per_instance_seed_gap_std_pct": statistics.mean(per_instance_seed_stds) if per_instance_seed_stds else None,
        "cross_seed_suite_mean_gap_std_pct": (
            statistics.pstdev(suite_mean_gap_by_seed)
            if len(suite_mean_gap_by_seed) == num_restarts and num_restarts > 1 else None
        ),
        "mean_raw_shot_feasible_rate_pct": statistics.mean(all_seed_feas_rates) * 100.0,
        "max_raw_shot_feasible_rate_pct": max(all_seed_feas_rates) * 100.0,
        "mean_exact_feasible_prob_pct": statistics.mean(all_seed_exact_feas_prob) * 100.0,
        "mean_exact_optimal_prob_pct": statistics.mean(all_seed_exact_opt_prob) * 100.0,
        "best_raw_shot_feasible_rate_pct": (sum(1 for ok in all_seed_raw_feas if ok) / len(all_seed_raw_feas)) * 100.0,
        "median_instance_5_restart_time_s": statistics.median(e["total_time_5_restarts_s"] for e in entries),
        "median_single_restart_time_s": statistics.median(e["median_restart_time_s"] for e in entries),
        "total_wall_time_s": sum(e["total_time_5_restarts_s"] for e in entries),
    }


def assess_preregistered_thresholds(
    summaries: dict[str, dict[str, Any]], milp_median_s: float
) -> tuple[dict[str, dict[str, bool]], bool]:
    """Score each depth separately; one configuration must meet every threshold."""
    by_depth = {}
    for depth, summary in summaries.items():
        all_instances_feasible = summary["instances_with_feasible_best_restart"] == DEFAULT_NUM_INSTANCES
        mean_gap = summary["mean_best_restart_gap_pct"]
        seed_std = summary["cross_seed_suite_mean_gap_std_pct"]
        by_depth[depth] = {
            "task_quality_met": all_instances_feasible and mean_gap is not None and mean_gap <= 1.0,
            "wall_clock_met": summary["median_instance_5_restart_time_s"] <= max(milp_median_s, 0.10),
            "cost_met": True,  # Local CPU only, no provider charges.
            "reliability_met": (
                all_instances_feasible
                and summary["complete_seed_suites"] == DEFAULT_NUM_RESTARTS
                and seed_std is not None
                and seed_std <= 0.5
            ),
            "feasibility_rate_met": summary["mean_raw_shot_feasible_rate_pct"] >= 50.0,
        }
    return by_depth, any(all(thresholds.values()) for thresholds in by_depth.values())


def run_benchmark(
    *,
    results_path: Path,
    instances_path: Path = INSTANCES_PATH,
    regenerate: bool = False,
    depths: tuple[int, ...] = DEFAULT_DEPTHS,
    num_restarts: int = DEFAULT_NUM_RESTARTS,
    maxiter: int = DEFAULT_MAXITER,
    shots: int = DEFAULT_SHOTS,
) -> dict[str, Any]:
    if not depths or len(set(depths)) != len(depths) or set(depths) - set(DEFAULT_DEPTHS):
        raise ValueError("Depths must be a nonempty selection of distinct values from 1, 2, 3")
    if not (
        1 <= num_restarts <= DEFAULT_NUM_RESTARTS
        and 1 <= maxiter <= DEFAULT_MAXITER
        and 1 <= shots <= DEFAULT_SHOTS
    ):
        raise ValueError("Restarts, iterations and shots must be positive and within the EXP-001 budgets")
    if results_path.resolve() == instances_path.resolve():
        raise ValueError("Results and instances must use different paths")
    if os.path.lexists(results_path):
        raise FileExistsError(f"Refusing to overwrite results path: {results_path}")
    if not results_path.parent.is_dir():
        raise ValueError(f"Results directory does not exist: {results_path.parent}")

    suite_start = time.perf_counter()
    script_sha256 = sha256_file(Path(__file__).resolve())
    dataset, instances_sha256 = load_or_generate_instances(instances_path, regenerate=regenerate)
    r_cnt = int(dataset["num_robots"])
    t_cnt = int(dataset["num_tasks"])
    feasible_idx = feasible_state_indices(r_cnt, t_cnt)

    # Untimed warm-up call for HiGHS library initialization (not counted in benchmark stats).
    _ = solve_milp_highs(dataset["instances"][0])

    instance_results: list[dict[str, Any]] = []
    for idx, instance in enumerate(dataset["instances"]):
        bruteforce = solve_bruteforce_feasible(instance)
        milp_res = solve_milp_highs(instance)
        if not milp_res["feasible"] or not all(
            math.isclose(milp_res[key], bruteforce["objective"], rel_tol=0.0, abs_tol=1e-7)
            for key in ("objective", "milp_fun")
        ):
            raise AssertionError(
                f"HiGHS MILP mismatch on {instance['instance_id']}: "
                f"assignment={milp_res['objective']}, solver={milp_res['milp_fun']}, exact={bruteforce['objective']}"
            )

        cost_diag, zz_pairs = qubo_diagonal_energies(instance)
        # Certify that QUBO global minimum equals exact constrained optimum across all 2^16 states.
        qubo_min = float(np.min(cost_diag))
        if not math.isclose(qubo_min, bruteforce["objective"], rel_tol=0.0, abs_tol=1e-7):
            raise AssertionError(
                f"QUBO penalty certification failed on {instance['instance_id']}: "
                f"qubo_min={qubo_min} vs exact_opt={bruteforce['objective']}"
            )

        qaoa_by_depth: dict[str, Any] = {}
        for p in depths:
            qaoa_by_depth[f"p{p}"] = run_qaoa_instance(
                instance=instance,
                cost_diag=cost_diag,
                zz_pairs=zz_pairs,
                feasible_indices=feasible_idx,
                optimal_obj=bruteforce["objective"],
                depth=p,
                num_restarts=num_restarts,
                maxiter=maxiter,
                shots=shots,
                base_seed=int(dataset["seed"]),
                instance_idx=idx,
            )

        instance_results.append(
            {
                "instance_id": instance["instance_id"],
                "num_couplings": len(instance["pairwise_couplings"]),
                "penalty_weight": instance["penalty_weight"],
                "exact_optimal_objective": bruteforce["objective"],
                "exact_optimal_state_index": bruteforce["state_index"],
                "milp_highs": milp_res,
                "qaoa": qaoa_by_depth,
            }
        )

    milp_times = [item["milp_highs"]["solve_time_s"] for item in instance_results]
    milp_summary = {
        "instances_solved_optimal": len(instance_results),
        "total_instances": len(instance_results),
        "mean_optimality_gap_pct": 0.0,
        "feasible_rate_pct": 100.0,
        "median_solve_time_s": statistics.median(milp_times),
        "mean_solve_time_s": statistics.mean(milp_times),
        "max_solve_time_s": max(milp_times),
        "total_solve_time_s": sum(milp_times),
    }

    qaoa_summaries = {f"p{p}": summarize_depth(instance_results, f"p{p}") for p in depths}
    best_quality_depth = min(
        qaoa_summaries,
        key=lambda k: (
            -(qaoa_summaries[k]["instances_with_feasible_best_restart"]),
            qaoa_summaries[k]["mean_best_restart_gap_pct"]
            if qaoa_summaries[k]["mean_best_restart_gap_pct"] is not None
            else math.inf,
            qaoa_summaries[k]["depth"],
        ),
    )
    preregistered = (
        instances_sha256 == FROZEN_INSTANCES_SHA256
        and depths == DEFAULT_DEPTHS
        and (num_restarts, maxiter, shots) == (DEFAULT_NUM_RESTARTS, DEFAULT_MAXITER, DEFAULT_SHOTS)
    )
    thresholds, all_met = (
        assess_preregistered_thresholds(qaoa_summaries, milp_summary["median_solve_time_s"])
        if preregistered else (None, None)
    )

    total_elapsed = time.perf_counter() - suite_start
    payload: dict[str, Any] = {
        "schema_version": 2,
        "experiment_id": "EXP-001",
        "execution_type": "ideal simulator",
        "script_sha256": script_sha256,
        "instances_sha256": instances_sha256,
        "host": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "cpu_model": cpu_model_name(),
        },
        "config": {
            "seed": int(dataset["seed"]),
            "num_instances": len(instance_results),
            "num_robots": r_cnt,
            "num_tasks": t_cnt,
            "num_qubits": r_cnt * t_cnt,
            "feasible_state_count": len(feasible_idx),
            "total_basis_states": 1 << (r_cnt * t_cnt),
            "depths": list(depths),
            "num_restarts": num_restarts,
            "maxiter": maxiter,
            "shots": shots,
            "gamma_scale": "penalty_weight",
            "optimizer": "COBYLA",
        },
        "total_benchmark_wall_time_s": total_elapsed,
        "milp_highs_summary": milp_summary,
        "qaoa_summary": qaoa_summaries,
        "best_quality_depth": best_quality_depth,
        "preregistered_thresholds_by_depth": thresholds,
        "all_thresholds_met": all_met,
        "instances": instance_results,
    }
    results_sha256 = write_canonical_json(results_path, payload)
    payload["results_sha256"] = results_sha256
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="generate the frozen dataset at a new --instances path")
    parser.add_argument("--instances", type=Path, default=INSTANCES_PATH, help="path to instances.json")
    parser.add_argument("--results", type=Path, required=True, help="new results JSON path (never overwritten)")
    args = parser.parse_args(argv)
    if args.regenerate and args.instances.resolve() == INSTANCES_PATH:
        parser.error("--regenerate requires a new --instances path, not the frozen input")

    try:
        summary = run_benchmark(
            instances_path=args.instances,
            results_path=args.results,
            regenerate=args.regenerate,
        )
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(f"EXP-001 complete in {summary['total_benchmark_wall_time_s']:.2f}s")
    print(f"instances.json SHA-256: {summary['instances_sha256']}")
    print(f"results.json   SHA-256: {summary['results_sha256']}")
    milp_s = summary["milp_highs_summary"]
    print(
        f"HiGHS MILP: {milp_s['instances_solved_optimal']}/{milp_s['total_instances']} optimal, "
        f"median={milp_s['median_solve_time_s']*1000:.2f} ms, max={milp_s['max_solve_time_s']*1000:.2f} ms"
    )
    for key, q in summary["qaoa_summary"].items():
        gap_str = f"{q['mean_best_restart_gap_pct']:.2f}%" if q["mean_best_restart_gap_pct"] is not None else "N/A"
        print(
            f"QAOA {key}: feasible_inst={q['instances_with_feasible_best_restart']}/{q['total_instances']} "
            f"(any_seed={q['instances_with_feasible_any_restart']}/{q['total_instances']}), "
            f"mean_best_gap={gap_str}, raw_shot_feas={q['mean_raw_shot_feasible_rate_pct']:.3f}%, "
            f"exact_p_feas={q['mean_exact_feasible_prob_pct']:.3f}%, "
            f"median_5x_time={q['median_instance_5_restart_time_s']:.2f}s"
        )
    if summary["preregistered_thresholds_by_depth"] is None:
        print("Preregistered thresholds not scored for this input/configuration.")
    else:
        print(f"Thresholds by depth: {summary['preregistered_thresholds_by_depth']} (all={summary['all_thresholds_met']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
