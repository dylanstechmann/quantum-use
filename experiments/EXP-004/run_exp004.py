#!/usr/bin/env python3
"""EXP-004 Tier-1 runner: ideal/noisy VQE (UCCSD, 2-UCCGSD, local QNP-HEA) and QPE scaling.

Executes the preregistered Tier-1 protocol in experiments/EXP-004.md on the 9 frozen
[Cu2O2]2+ active-space Jordan-Wigner Hamiltonians from Tier-0 (0.00 USD local CPU).

Output files are never overwritten; pass a fresh --output path.
"""

from __future__ import annotations

import os

for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # must precede NumPy/SciPy imports
    os.environ.setdefault(_env, "1")

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy

EXP_DIR = Path(__file__).resolve().parent
HAMILTONIANS_DIR = EXP_DIR / "hamiltonians"
TIER0_RECEIPT_PATH = EXP_DIR / "tier0_baseline.json"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import exp004_ansatz as ansatz  # noqa: E402
import exp004_metrics as metrics  # noqa: E402
import exp004_noise as noise  # noqa: E402

TIER0_RECEIPT_SHA256 = "a35212a522f244adde8478e7482bb5ce887bd0770e5acdbc142bfbee605f8c83"
GEOMETRIES = ("f00", "f05", "f10")
ACTIVE_SPACES = (4, 6, 8)
SEEDS = (0, 1, 2, 3, 4)
BASE_INIT_SEED = 20261229
CRN_SEED_OFFSET = 500_000
EVAL_SEED_OFFSET = 900_000
SWEEP_SEED_OFFSET = 1_300_000
INIT_SCALE_UCC = 0.05
INIT_SCALE_HEA = 0.15
IDEAL_MAXITER = 600
NOISY_DM_MAXITER = 30
NOISY_CRN_MAXITER = 25

SOURCE_FILES = (
    "exp004_ansatz.py",
    "exp004_noise.py",
    "exp004_metrics.py",
    "run_exp004.py",
    "jw_utils.py",
    "requirements.txt",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def validate_output_path(path: Path) -> Path:
    """Fail closed on existing files, symbolic links, or parent-traversal segments."""
    if ".." in path.parts:
        raise ValueError(f"Output path must not contain parent-traversal ('..') segments: {path}")
    if path.is_symlink():
        raise ValueError(f"Output path must not be a symbolic link: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError(f"Output parent directory must not be a symbolic link: {parent}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {path}")
    return path


def write_new_bytes(path: Path, data: bytes) -> None:
    """Atomically create a new file (O_EXCL) and unlink on partial write failure."""
    validate_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with path.open("xb") as handle:
            created = True
            handle.write(data)
    except BaseException:
        if created:
            try:
                path.unlink()
            except OSError:
                pass
        raise


def load_verified_tier0() -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    """Load tier0_baseline.json and all 9 frozen JW Hamiltonians, verifying every SHA-256."""
    raw_receipt = TIER0_RECEIPT_PATH.read_bytes()
    actual_sha = sha256_bytes(raw_receipt)
    if actual_sha != TIER0_RECEIPT_SHA256:
        raise ValueError(
            f"tier0_baseline.json SHA-256 mismatch: expected {TIER0_RECEIPT_SHA256}, got {actual_sha}"
        )
    tier0 = json.loads(raw_receipt.decode("utf-8"))
    jw_map: dict[tuple[str, int], dict[str, Any]] = {}
    for geom in GEOMETRIES:
        for ncas in ACTIVE_SPACES:
            cas_key = f"cas{ncas}"
            art = tier0["geometries"][geom]["active_spaces"][cas_key]["artifacts"]
            jw_path = EXP_DIR / art["jw_path"]
            raw_jw = jw_path.read_bytes()
            if sha256_bytes(raw_jw) != art["jw_sha256"]:
                raise ValueError(f"Frozen JW Hamiltonian hash mismatch for {jw_path}")
            jw_map[(geom, ncas)] = json.loads(raw_jw.decode("utf-8"))
    return tier0, jw_map


def initial_angles(ansatz_name: str, n_params: int, geom: str, ncas: int, seed: int) -> np.ndarray:
    """Deterministic initial parameter vector shared identically by ideal and noisy optimizations."""
    geom_idx = GEOMETRIES.index(geom)
    ans_idx = ansatz.ANSATZ_NAMES.index(ansatz_name)
    rng_seed = BASE_INIT_SEED + 10_000 * ncas + 1_000 * geom_idx + 100 * ans_idx + int(seed)
    rng = np.random.default_rng(rng_seed)
    scale = INIT_SCALE_HEA if ansatz_name == "qnp_hea" else INIT_SCALE_UCC
    return rng.normal(0.0, scale, size=n_params)


def _deterministic_seed(tag_offset: int, geom: str, ncas: int, ansatz_name: str, seed: int, extra: int = 0) -> int:
    geom_idx = GEOMETRIES.index(geom)
    ans_idx = ansatz.ANSATZ_NAMES.index(ansatz_name)
    return tag_offset + 10_000 * ncas + 1_000 * geom_idx + 100 * ans_idx + 10 * int(seed) + int(extra)


def _run_ideal_seed_task(task: tuple[str, int, str, int, dict[str, Any]]) -> dict[str, Any]:
    geom, ncas, ansatz_name, seed, jw_obj = task
    n_occ = ncas // 2
    spec = ansatz.build_ansatz(ansatz_name, jw_obj, n_occ)
    vqe = ansatz.SubspaceVQE(spec, jw_obj)
    theta0 = initial_angles(ansatz_name, spec.n_params, geom, ncas, seed)
    opt = vqe.optimize_ideal(theta0, maxiter=IDEAL_MAXITER)
    st = vqe.sparse_state(opt["theta"])
    qwc = metrics.compute_qwc_shots_pure(st, jw_obj, p_ro=0.0)
    return {
        "geom": geom,
        "ncas": ncas,
        "ansatz": ansatz_name,
        "seed": seed,
        "energy_ha": opt["energy_ha"],
        "s_squared": opt["s_squared"],
        "objective_ha": opt["objective_ha"],
        "nit": opt["nit"],
        "nfev": opt["nfev"],
        "converged": opt["converged"],
        "wall_time_s": opt["wall_time_s"],
        "cpu_time_s": opt["cpu_time_s"],
        "theta": opt["theta"],
        "qwc": qwc,
    }


def _run_noisy_seed_task(task: tuple[str, int, str, int, dict[str, Any]]) -> dict[str, Any]:
    geom, ncas, ansatz_name, seed, jw_obj = task
    n_occ = ncas // 2
    spec = ansatz.build_ansatz(ansatz_name, jw_obj, n_occ)
    theta0 = initial_angles(ansatz_name, spec.n_params, geom, ncas, seed)

    if ncas == 4:
        engine = noise.ExactDensityMatrixEngine(spec, jw_obj, p_ro=noise.PRIMARY_P_RO)
        opt = engine.optimize_noisy(theta0, p_2q=noise.PRIMARY_P2Q, maxiter=NOISY_DM_MAXITER)
        qwc = metrics.compute_qwc_shots_dm(opt["rho"], jw_obj, p_ro=noise.PRIMARY_P_RO)
        m = opt["metrics"]
        return {
            "geom": geom,
            "ncas": ncas,
            "ansatz": ansatz_name,
            "seed": seed,
            "engine": "exact_density_matrix",
            "energy_ha": m["energy_rem_ha"],
            "energy_se_ha": 0.0,
            "energy_raw_ha": m["energy_raw_ha"],
            "energy_raw_se_ha": 0.0,
            "readout_bias_mha": m["readout_bias_mha"],
            "s_squared": m["s_squared"],
            "s_squared_se": 0.0,
            "objective_ha": m["objective_ha"],
            "nit": opt["nit"],
            "nfev": opt["nfev"],
            "converged": opt["converged"],
            "wall_time_s": opt["wall_time_s"],
            "cpu_time_s": opt["cpu_time_s"],
            "theta": opt["theta"],
            "qwc": {**qwc, "n_qwc_shots_se": 0.0},
        }

    engine_t = noise.BlockShortcutTrajectoryEngine(spec, jw_obj, p_ro=noise.PRIMARY_P_RO)
    crn_seed = _deterministic_seed(CRN_SEED_OFFSET, geom, ncas, ansatz_name, seed)
    eval_seed = _deterministic_seed(EVAL_SEED_OFFSET, geom, ncas, ansatz_name, seed)
    n_opt = noise.TRAJECTORY_OPT_COUNTS[ncas]
    n_eval = noise.TRAJECTORY_EVAL_COUNTS[ncas]
    qwc_acc = metrics.DenseQWCEnsembleAccumulator(jw_obj, p_ro=noise.PRIMARY_P_RO, n_traj=n_eval)
    opt_t = engine_t.optimize_noisy_crn(
        theta0,
        p_2q=noise.PRIMARY_P2Q,
        crn_seed=crn_seed,
        eval_seed=eval_seed,
        n_opt_traj=n_opt,
        n_eval_traj=n_eval,
        maxiter=NOISY_CRN_MAXITER,
        qwc_accumulator=qwc_acc.add_trajectory,
    )
    m = opt_t["metrics"]
    qwc = qwc_acc.finalize(opt_t["ideal_vec"], m["p_zero_error"])
    return {
        "geom": geom,
        "ncas": ncas,
        "ansatz": ansatz_name,
        "seed": seed,
        "engine": "rao_blackwell_trajectories",
        "n_opt_trajectories": n_opt,
        "n_eval_trajectories": n_eval,
        "p_zero_error": m["p_zero_error"],
        "energy_ha": m["energy_rem_ha"],
        "energy_se_ha": m["energy_rem_se_ha"],
        "energy_raw_ha": m["energy_raw_ha"],
        "energy_raw_se_ha": m["energy_raw_se_ha"],
        "readout_bias_mha": m["readout_bias_mha"],
        "s_squared": m["s_squared"],
        "s_squared_se": m["s_squared_se"],
        "objective_ha": m["objective_ha"],
        "crn_objective_ha": opt_t["crn_objective_ha"],
        "nit": opt_t["nit"],
        "nfev": opt_t["nfev"],
        "converged": opt_t["converged"],
        "wall_time_s": opt_t["wall_time_s"],
        "cpu_time_s": opt_t["cpu_time_s"],
        "theta": opt_t["theta"],
        "qwc": qwc,
    }


def _run_noise_sweep_point_task(
    task: tuple[str, int, str, int, float, list[float], dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate one noise-sweep point (p_2q) at noiseless-optimal parameters."""
    geom, ncas, ansatz_name, idx_p, p_2q, best_theta, jw_obj = task
    n_occ = ncas // 2
    spec = ansatz.build_ansatz(ansatz_name, jw_obj, n_occ)
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    if ncas == 4:
        engine = noise.ExactDensityMatrixEngine(spec, jw_obj, p_ro=noise.PRIMARY_P_RO)
        m, _ = engine.evaluate_noisy(best_theta, p_2q)
        point: dict[str, Any] = {
            "p_2q": float(p_2q),
            "p_1q": float(p_2q * noise.ONE_QUBIT_ERROR_RATIO),
            "energy_p_ro_0_ha": m["energy_rem_ha"],
            "energy_p_ro_0_se_ha": 0.0,
            "energy_raw_p_ro_1e3_ha": m["energy_raw_ha"],
            "energy_raw_p_ro_1e3_se_ha": 0.0,
            "energy_rem_p_ro_1e3_ha": m["energy_rem_ha"],
            "readout_bias_mha": m["readout_bias_mha"],
            "s_squared": m["s_squared"],
            "s_squared_se": 0.0,
        }
    else:
        engine_t = noise.BlockShortcutTrajectoryEngine(spec, jw_obj, p_ro=noise.PRIMARY_P_RO)
        n_eval = noise.TRAJECTORY_EVAL_COUNTS[ncas]
        sw_seed = _deterministic_seed(SWEEP_SEED_OFFSET, geom, ncas, ansatz_name, 0, extra=idx_p)
        m, _ = engine_t.evaluate_noisy(best_theta, p_2q, seed=sw_seed, n_traj=n_eval)
        point = {
            "p_2q": float(p_2q),
            "p_1q": float(p_2q * noise.ONE_QUBIT_ERROR_RATIO),
            "p_zero_error": m["p_zero_error"],
            "n_error_trajectories": m["n_error_trajectories"],
            "energy_p_ro_0_ha": m["energy_rem_ha"],
            "energy_p_ro_0_se_ha": m["energy_rem_se_ha"],
            "energy_raw_p_ro_1e3_ha": m["energy_raw_ha"],
            "energy_raw_p_ro_1e3_se_ha": m["energy_raw_se_ha"],
            "energy_rem_p_ro_1e3_ha": m["energy_rem_ha"],
            "readout_bias_mha": m["readout_bias_mha"],
            "s_squared": m["s_squared"],
            "s_squared_se": m["s_squared_se"],
        }

    return {
        "geom": geom,
        "ncas": ncas,
        "ansatz": ansatz_name,
        "idx_p": idx_p,
        "point": point,
        "wall_time_s": float(time.perf_counter() - t_wall0),
        "cpu_time_s": float(time.process_time() - t_cpu0),
    }


def collect_provenance(workers: int) -> dict[str, Any]:
    def _git(*args: str) -> tuple[bool, str]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(EXP_DIR), *args],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            return proc.returncode == 0, proc.stdout.strip()
        except OSError:
            return False, ""

    ok_head, head_sha = _git("rev-parse", "HEAD")
    ok_status, status_out = _git("status", "--porcelain")

    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": head_sha if ok_head and head_sha else None,
        "git_uncommitted_changes": bool(status_out) if ok_status else None,
        "source_sha256": {name: sha256_file(EXP_DIR / name) for name in SOURCE_FILES},
        "tier0_receipt_sha256": TIER0_RECEIPT_SHA256,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "workers": int(workers),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
    }


def run_all(workers: int) -> dict[str, Any]:
    t_total_wall0 = time.perf_counter()
    t_total_cpu0 = time.process_time()

    tier0, jw_map = load_verified_tier0()
    prov = collect_provenance(workers)

    # Pre-build ansatz metadata and analytical QPE resource tables for all 9 Hamiltonians.
    ansatze_payload: dict[str, Any] = {}
    for ansatz_name in ansatz.ANSATZ_NAMES:
        sample_spec = ansatz.build_ansatz(ansatz_name, jw_map[("f00", 4)], 2)
        ansatze_payload[ansatz_name] = {
            "target_symmetry": sample_spec.target_symmetry,
            "use_spin_penalty": sample_spec.use_spin_penalty,
            "spin_penalty": sample_spec.spin_penalty,
            "active_spaces": {},
        }
        for ncas in ACTIVE_SPACES:
            cas_key = f"cas{ncas}"
            ansatze_payload[ansatz_name]["active_spaces"][cas_key] = {"geometries": {}}
            for geom in GEOMETRIES:
                spec = ansatz.build_ansatz(ansatz_name, jw_map[(geom, ncas)], ncas // 2)
                ansatze_payload[ansatz_name]["active_spaces"][cas_key]["geometries"][geom] = {
                    "circuit_stats": {
                        "n_qubits": spec.n_qubits,
                        "n_params": spec.n_params,
                        "n_1q_gates": spec.n_1q_gates,
                        "n_2q_gates": spec.n_2q_gates,
                        "cx_depth": spec.cx_depth,
                    },
                    "ideal": {"seeds": []},
                    "primary_noisy": {"seeds": []},
                    "noise_sweep": [],
                }

    qpe_resources: dict[str, dict[str, Any]] = {}
    for ncas in ACTIVE_SPACES:
        cas_key = f"cas{ncas}"
        qpe_resources[cas_key] = {}
        for geom in GEOMETRIES:
            fci_info = tier0["geometries"][geom]["active_spaces"][cas_key]["fci"]
            qpe_resources[cas_key][geom] = metrics.estimate_qpe_resources(jw_map[(geom, ncas)], fci_info)

    per_geom_wall_s: dict[str, float] = {}
    per_geom_cpu_s: dict[str, float] = {}

    # Execute per geometry so per-geometry wall-clock time is measured directly against the <= 600 s bound.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for geom in GEOMETRIES:
            g_wall0 = time.perf_counter()
            g_cpu_sum = 0.0

            # 1. Ideal 5-seed optimizations across all 3 active spaces x 3 ansatze (45 tasks).
            ideal_tasks = [
                (geom, ncas, ansatz_name, seed, jw_map[(geom, ncas)])
                for ncas in ACTIVE_SPACES
                for ansatz_name in ansatz.ANSATZ_NAMES
                for seed in SEEDS
            ]
            ideal_results = list(pool.map(_run_ideal_seed_task, ideal_tasks))
            for item in ideal_results:
                cas_key = f"cas{item['ncas']}"
                entry = ansatze_payload[item["ansatz"]]["active_spaces"][cas_key]["geometries"][geom]
                entry["ideal"]["seeds"].append(
                    {k: v for k, v in item.items() if k not in ("geom", "ncas", "ansatz")}
                )
                g_cpu_sum += float(item["cpu_time_s"])

            # Sort ideal seeds deterministically by seed index and build per-p_2q sweep tasks (heaviest first).
            best_thetas: dict[tuple[int, str], list[float]] = {}
            for ncas in ACTIVE_SPACES:
                cas_key = f"cas{ncas}"
                for ansatz_name in ansatz.ANSATZ_NAMES:
                    seeds_list = ansatze_payload[ansatz_name]["active_spaces"][cas_key]["geometries"][geom][
                        "ideal"
                    ]["seeds"]
                    seeds_list.sort(key=lambda s: int(s["seed"]))
                    best_seed = min(seeds_list, key=lambda s: float(s["energy_ha"]))
                    best_thetas[(ncas, ansatz_name)] = best_seed["theta"]

            # 2. Submit heaviest noisy optimizations and per-point sweeps first (LPT order) for 8-core packing.
            lpt_order = (
                (8, "uccgsd2"),
                (8, "qnp_hea"),
                (4, "uccgsd2"),
                (4, "qnp_hea"),
                (6, "uccgsd2"),
                (6, "qnp_hea"),
                (8, "uccsd"),
                (6, "uccsd"),
                (4, "uccsd"),
            )
            noisy_tasks = [
                (geom, ncas, ansatz_name, seed, jw_map[(geom, ncas)])
                for ncas, ansatz_name in lpt_order
                for seed in SEEDS
            ]
            sweep_tasks = [
                (geom, ncas, ansatz_name, idx_p, float(p_2q), best_thetas[(ncas, ansatz_name)], jw_map[(geom, ncas)])
                for ncas, ansatz_name in lpt_order
                for idx_p, p_2q in enumerate(noise.NOISE_SWEEP_P2Q)
            ]
            noisy_futs = [pool.submit(_run_noisy_seed_task, t) for t in noisy_tasks]
            sweep_futs = [pool.submit(_run_noise_sweep_point_task, t) for t in sweep_tasks]

            sweep_buckets: dict[tuple[int, str], list[tuple[int, dict[str, Any]]]] = {}
            sweep_walls: dict[tuple[int, str], float] = {}
            for fut in sweep_futs:
                item = fut.result()
                key = (item["ncas"], item["ansatz"])
                sweep_buckets.setdefault(key, []).append((item["idx_p"], item["point"]))
                sweep_walls[key] = sweep_walls.get(key, 0.0) + float(item["wall_time_s"])
                g_cpu_sum += float(item["cpu_time_s"])

            for (ncas, ansatz_name), pts in sweep_buckets.items():
                pts.sort(key=lambda pair: pair[0])
                cas_key = f"cas{ncas}"
                entry = ansatze_payload[ansatz_name]["active_spaces"][cas_key]["geometries"][geom]
                entry["noise_sweep"] = [pt for _, pt in pts]
                entry["noise_sweep_wall_time_s"] = sweep_walls[(ncas, ansatz_name)]

            for fut in noisy_futs:
                item = fut.result()
                cas_key = f"cas{item['ncas']}"
                entry = ansatze_payload[item["ansatz"]]["active_spaces"][cas_key]["geometries"][geom]
                entry["primary_noisy"]["seeds"].append(
                    {k: v for k, v in item.items() if k not in ("geom", "ncas", "ansatz")}
                )
                g_cpu_sum += float(item["cpu_time_s"])

            for ncas in ACTIVE_SPACES:
                cas_key = f"cas{ncas}"
                for ansatz_name in ansatz.ANSATZ_NAMES:
                    ansatze_payload[ansatz_name]["active_spaces"][cas_key]["geometries"][geom][
                        "primary_noisy"
                    ]["seeds"].sort(key=lambda s: int(s["seed"]))

            per_geom_wall_s[geom] = float(time.perf_counter() - g_wall0)
            per_geom_cpu_s[geom] = float(g_cpu_sum)
            print(
                f"[EXP-004 Tier-1] geometry {geom} finished in {per_geom_wall_s[geom]:.2f} s wall "
                f"({per_geom_cpu_s[geom]:.2f} s worker CPU)",
                file=sys.stderr,
                flush=True,
            )

    total_wall = float(time.perf_counter() - t_total_wall0)
    total_cpu = float(time.process_time() - t_total_cpu0) + sum(per_geom_cpu_s.values())

    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "EXP-004",
        "tier": "tier1_vqe_qpe",
        "provenance": prov,
        "config": {
            "geometries": list(GEOMETRIES),
            "active_spaces": [f"cas{n}" for n in ACTIVE_SPACES],
            "ansatze": list(ansatz.ANSATZ_NAMES),
            "seeds": list(SEEDS),
            "base_init_seed": BASE_INIT_SEED,
            "spin_penalty": ansatz.SPIN_PENALTY,
            "ucc_gsd_layers": ansatz.UCC_GSD_LAYERS,
            "hea_layers": {f"cas{k}": v for k, v in ansatz.HEA_LAYERS.items()},
            "noise_model": {
                "one_qubit_error_ratio": noise.ONE_QUBIT_ERROR_RATIO,
                "primary_p_2q": noise.PRIMARY_P2Q,
                "primary_p_1q": noise.PRIMARY_P2Q * noise.ONE_QUBIT_ERROR_RATIO,
                "primary_p_ro": noise.PRIMARY_P_RO,
                "noise_sweep_p_2q": list(noise.NOISE_SWEEP_P2Q),
                "cas4_engine": "exact_density_matrix",
                "cas6_cas8_engine": "rao_blackwell_trajectories",
                "trajectory_opt_counts": {f"cas{k}": v for k, v in noise.TRAJECTORY_OPT_COUNTS.items()},
                "trajectory_eval_counts": {f"cas{k}": v for k, v in noise.TRAJECTORY_EVAL_COUNTS.items()},
            },
            "optimizer": {
                "method": "L-BFGS-B",
                "ideal_maxiter": IDEAL_MAXITER,
                "noisy_dm_maxiter": NOISY_DM_MAXITER,
                "noisy_crn_maxiter": NOISY_CRN_MAXITER,
            },
        },
        "operational": {
            "marginal_cloud_cost_usd": 0.0,
            "colab_compute_units": 0,
            "per_geometry_wall_time_s": per_geom_wall_s,
            "per_geometry_worker_cpu_time_s": per_geom_cpu_s,
            "total_wall_time_s": total_wall,
            "total_cpu_time_s": total_cpu,
        },
        "ansatze": ansatze_payload,
        "qpe_resources": qpe_resources,
    }
    payload["scoring"] = metrics.score_exp004(payload, tier0)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or score EXP-004 Tier-1 VQE/QPE simulation.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Fresh output JSON receipt path (refuses to overwrite existing files).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Number of single-threaded worker processes (default: min(8, cpu_count)).",
    )
    parser.add_argument(
        "--score-only",
        type=Path,
        default=None,
        help="Re-run preregistered Rule 6/7 scoring on an existing results.json receipt.",
    )
    args = parser.parse_args(argv)

    if args.score_only is not None:
        tier0, _ = load_verified_tier0()
        existing = json.loads(args.score_only.read_text(encoding="utf-8"))
        scored = metrics.score_exp004(existing, tier0)
        print(json.dumps(scored, indent=2, sort_keys=True))
        return 0

    if args.output is None:
        parser.error("Provide --output <fresh_results.json> or --score-only <existing_results.json>.")
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    try:
        validate_output_path(args.output)
    except (ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = run_all(workers=args.workers)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    write_new_bytes(args.output, encoded)
    digest = sha256_bytes(encoded)
    scoring = payload["scoring"]
    print(
        f"Wrote {args.output} (SHA-256: {digest}) | verdict={scoring['verdict']} | "
        f"decision={scoring['project_decision']} | total_wall={payload['operational']['total_wall_time_s']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
