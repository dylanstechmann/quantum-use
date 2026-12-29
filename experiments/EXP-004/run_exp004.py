#!/usr/bin/env python3
"""EXP-004 Tier-1 runner: ideal/noisy VQE (UCCSD, 2-UCCGSD, local QNP-HEA) and QPE scaling.

Executes the preregistered Tier-1 protocol in experiments/EXP-004.md on the 9 frozen
[Cu2O2]2+ active-space Jordan-Wigner Hamiltonians from Tier-0 (0.00 USD local CPU).

Always reads the committed Tier-0 receipt (experiments/EXP-004/tier0_baseline.json) and
frozen Hamiltonians (experiments/EXP-004/hamiltonians/), verifying every SHA-256 before running.
Output files are never overwritten; pass a fresh --output path inside an existing writable directory.
"""

from __future__ import annotations

import os

for _env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):  # must precede NumPy/SciPy imports
    os.environ.setdefault(_env, "1")

import argparse
import hashlib
import json
import multiprocessing
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy

EXP_DIR = Path(__file__).resolve().parent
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
# Higher noisy iteration budgets (enabled by ParamGroup DM checkpointing, CX swaps, and CSR caching)
# so noisy runs move well past the steep initial descent while keeping local CPU runtime bounded.
NOISY_DM_MAXITER = 60
NOISY_CRN_MAXITER = 40
MAX_SCORE_RECEIPT_BYTES = 32 * 1024 * 1024

# Source files whose SHA-256 digests are frozen in results.json and verified by test_exp004_tier1.py.
SOURCE_FILES = (
    "exp004_ansatz.py",
    "exp004_noise.py",
    "exp004_metrics.py",
    "run_exp004.py",
    "jw_utils.py",
    "requirements.txt",
)

# Per-worker CSR operator cache keyed by (geom, ncas); evicted whenever geom changes so RAM stays bounded.
_WORKER_CSR_CACHE: dict[tuple[str, int], noise.TrajectoryOperators] = {}
_THETA_INLINE_RE = re.compile(r'("theta": \[)\n([^\]]+?)\n(\s*\])')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _is_symlink_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def load_strict_json_text(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def render_results_json_bytes(payload: dict[str, Any]) -> bytes:
    """Render canonical strict RFC-8259 JSON with compact single-line ``theta`` arrays."""
    pretty = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)

    def _compact_theta(match: re.Match[str]) -> str:
        items = [tok.strip() for tok in match.group(2).split(",") if tok.strip()]
        return f"{match.group(1)}{', '.join(items)}]"

    compact = _THETA_INLINE_RE.sub(_compact_theta, pretty)
    return (compact + "\n").encode("utf-8")


def validate_output_path(path: Path) -> Path:
    """Fail closed on existing files, symlinks/junctions, '..', or missing/unwritable parent dir."""
    if ".." in path.parts:
        raise ValueError(f"Output path must not contain parent-traversal ('..') segments: {path}")
    if _is_symlink_or_junction(path):
        raise ValueError(f"Output path must not be a symbolic link or junction: {path}")
    parent = path.parent
    if _is_symlink_or_junction(parent):
        raise ValueError(f"Output parent directory must not be a symbolic link or junction: {parent}")
    if not parent.exists():
        raise ValueError(f"Output parent directory does not exist: {parent}")
    if not parent.is_dir():
        raise ValueError(f"Output parent path is not a directory: {parent}")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise PermissionError(f"Output parent directory is not writable: {parent}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {path}")
    return path


def write_new_bytes(path: Path, data: bytes) -> None:
    """Atomically write via fsynced temp file + O_EXCL / hard-link publish without overwriting."""
    validate_output_path(path)
    parent = path.parent
    tmp_name = f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"

    if os.name == "posix" and hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
        dir_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        tmp_created = False
        try:
            open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            tmp_fd = os.open(tmp_name, open_flags, 0o644, dir_fd=dir_fd)
            tmp_created = True
            with os.fdopen(tmp_fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                os.unlink(tmp_name, dir_fd=dir_fd)
                tmp_created = False
            except FileExistsError:
                raise
            except OSError:
                # Fallback for filesystems without hard-link support: dir_fd-pinned O_EXCL write.
                out_fd = os.open(path.name, open_flags, 0o644, dir_fd=dir_fd)
                out_created = True
                try:
                    with os.fdopen(out_fd, "wb") as out_handle:
                        out_handle.write(data)
                        out_handle.flush()
                        os.fsync(out_handle.fileno())
                except BaseException:
                    if out_created:
                        try:
                            os.unlink(path.name, dir_fd=dir_fd)
                        except OSError:
                            pass
                    raise
                os.unlink(tmp_name, dir_fd=dir_fd)
                tmp_created = False
        except BaseException:
            if tmp_created:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
            raise
        finally:
            os.close(dir_fd)
        return

    # Windows / non-dir_fd fallback: write fsynced temp file then publish without overwriting.
    tmp_path = parent / tmp_name
    tmp_created = False
    try:
        with tmp_path.open("xb") as handle:
            tmp_created = True
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp_path, path)
            tmp_path.unlink()
            tmp_created = False
        except FileExistsError:
            raise
        except OSError:
            created_out = False
            try:
                with path.open("xb") as out_handle:
                    created_out = True
                    out_handle.write(data)
                    out_handle.flush()
                    os.fsync(out_handle.fileno())
            except BaseException:
                if created_out:
                    try:
                        path.unlink()
                    except OSError:
                        pass
                raise
            tmp_path.unlink()
            tmp_created = False
    except BaseException:
        if tmp_created:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def read_bounded_regular_json(path: Path, max_bytes: int = MAX_SCORE_RECEIPT_BYTES) -> dict[str, Any]:
    """Safely read a regular non-symlink JSON file up to max_bytes and parse strictly."""
    if ".." in path.parts:
        raise ValueError(f"Input path must not contain parent-traversal ('..') segments: {path}")
    if _is_symlink_or_junction(path):
        raise ValueError(f"Input path must not be a symbolic link or junction: {path}")

    open_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, open_flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Input path must be a regular file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"Input file exceeds {max_bytes} byte safety limit: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Input file exceeds {max_bytes} byte safety limit: {path}")
            chunks.append(chunk)
    finally:
        os.close(fd)

    parsed = load_strict_json_text(b"".join(chunks).decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object in {path}")
    return parsed


def load_verified_tier0() -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, Any]]]:
    """Load tier0_baseline.json and all 9 frozen JW Hamiltonians, verifying every SHA-256."""
    raw_receipt = TIER0_RECEIPT_PATH.read_bytes()
    actual_sha = sha256_bytes(raw_receipt)
    if actual_sha != TIER0_RECEIPT_SHA256:
        raise ValueError(
            f"tier0_baseline.json SHA-256 mismatch: expected {TIER0_RECEIPT_SHA256}, got {actual_sha}"
        )
    tier0 = load_strict_json_text(raw_receipt.decode("utf-8"))
    jw_map: dict[tuple[str, int], dict[str, Any]] = {}
    for geom in GEOMETRIES:
        for ncas in ACTIVE_SPACES:
            cas_key = f"cas{ncas}"
            art = tier0["geometries"][geom]["active_spaces"][cas_key]["artifacts"]
            jw_path = EXP_DIR / art["jw_path"]
            raw_jw = jw_path.read_bytes()
            if sha256_bytes(raw_jw) != art["jw_sha256"]:
                raise ValueError(f"Frozen JW Hamiltonian hash mismatch for {jw_path}")
            jw_map[(geom, ncas)] = load_strict_json_text(raw_jw.decode("utf-8"))
    return tier0, jw_map


def initial_angles(ansatz_name: str, n_params: int, geom: str, ncas: int, seed: int) -> np.ndarray:
    """Deterministic initial parameter vector shared identically by ideal and noisy optimizations."""
    geom_idx = GEOMETRIES.index(geom)
    ans_idx = ansatz.ANSATZ_NAMES.index(ansatz_name)
    rng_seed = BASE_INIT_SEED + 10_000 * ncas + 1_000 * geom_idx + 100 * ans_idx + int(seed)
    rng = np.random.default_rng(rng_seed)
    scale = INIT_SCALE_HEA if ansatz_name == "qnp_hea" else INIT_SCALE_UCC
    return rng.normal(0.0, scale, size=n_params)


def _deterministic_seed(
    tag_offset: int, geom: str, ncas: int, ansatz_name: str, seed: int, extra: int = 0
) -> int:
    geom_idx = GEOMETRIES.index(geom)
    ans_idx = ansatz.ANSATZ_NAMES.index(ansatz_name)
    return tag_offset + 10_000 * ncas + 1_000 * geom_idx + 100 * ans_idx + 10 * int(seed) + int(extra)


def _get_worker_trajectory_ops(geom: str, ncas: int, jw_obj: dict[str, Any]) -> noise.TrajectoryOperators:
    key = (geom, ncas)
    cached = _WORKER_CSR_CACHE.get(key)
    if cached is not None:
        return cached
    # Evict previous geometry entries so worker RAM stays bounded to one geometry.
    for old_key in [k for k in _WORKER_CSR_CACHE if k[0] != geom]:
        del _WORKER_CSR_CACHE[old_key]
    ops = noise.build_trajectory_operators(jw_obj, ncas, p_ro=noise.PRIMARY_P_RO)
    _WORKER_CSR_CACHE[key] = ops
    return ops


def _run_ideal_seed_task(task: tuple[str, int, str, int, dict[str, Any]]) -> dict[str, Any]:
    t_task_wall0 = time.perf_counter()
    t_task_cpu0 = time.process_time()
    geom, ncas, ansatz_name, seed, jw_obj = task
    n_occ = ncas // 2
    spec = ansatz.build_ansatz(ansatz_name, jw_obj, n_occ)
    vqe = ansatz.SubspaceVQE(spec, jw_obj)
    theta0 = initial_angles(ansatz_name, spec.n_params, geom, ncas, seed)
    opt = vqe.optimize_ideal(theta0, maxiter=IDEAL_MAXITER)
    full_vec = vqe.full_statevector(opt["theta"])
    qwc = metrics.compute_qwc_shots_pure(full_vec, jw_obj, p_ro=0.0)
    return {
        "kind": "ideal",
        "geom": geom,
        "ncas": ncas,
        "ansatz": ansatz_name,
        "seed": seed,
        "energy_ha": opt["energy_ha"],
        "s_squared": opt["s_squared"],
        "objective_ha": opt["objective_ha"],
        "nit": opt["nit"],
        "nfev": opt["nfev"],
        "status": opt["status"],
        "grad_inf_norm": opt["grad_inf_norm"],
        "converged": opt["converged"],
        "message": opt["message"],
        "opt_wall_time_s": opt["wall_time_s"],
        "opt_cpu_time_s": opt["cpu_time_s"],
        "wall_time_s": float(time.perf_counter() - t_task_wall0),
        "cpu_time_s": float(time.process_time() - t_task_cpu0),
        "theta": opt["theta"],
        "qwc": qwc,
    }


def _run_noisy_seed_task(task: tuple[str, int, str, int, dict[str, Any]]) -> dict[str, Any]:
    t_task_wall0 = time.perf_counter()
    t_task_cpu0 = time.process_time()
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
            "kind": "noisy",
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
            "status": opt["status"],
            "grad_inf_norm": opt["grad_inf_norm"],
            "converged": opt["converged"],
            "message": opt["message"],
            "opt_wall_time_s": opt["wall_time_s"],
            "opt_cpu_time_s": opt["cpu_time_s"],
            "wall_time_s": float(time.perf_counter() - t_task_wall0),
            "cpu_time_s": float(time.process_time() - t_task_cpu0),
            "theta": opt["theta"],
            "qwc": {**qwc, "n_qwc_shots_se": 0.0},
        }

    ops = _get_worker_trajectory_ops(geom, ncas, jw_obj)
    engine_t = noise.BlockShortcutTrajectoryEngine(spec, jw_obj, p_ro=noise.PRIMARY_P_RO, operators=ops)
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
        qwc_callback=qwc_acc.add_trajectory,
    )
    m = opt_t["metrics"]
    qwc = qwc_acc.finalize(opt_t["ideal_vec"], m["p_zero_error"])
    return {
        "kind": "noisy",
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
        "status": opt_t["status"],
        "grad_inf_norm": opt_t["grad_inf_norm"],
        "converged": opt_t["converged"],
        "message": opt_t["message"],
        "opt_wall_time_s": opt_t["opt_wall_time_s"],
        "opt_cpu_time_s": opt_t["opt_cpu_time_s"],
        "wall_time_s": float(time.perf_counter() - t_task_wall0),
        "cpu_time_s": float(time.process_time() - t_task_cpu0),
        "theta": opt_t["theta"],
        "qwc": qwc,
    }


def _run_noise_sweep_point_task(
    task: tuple[str, int, str, int, float, list[float], dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate one noise-sweep point (p_2q) at noiseless-optimal parameters."""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    geom, ncas, ansatz_name, idx_p, p_2q, best_theta, jw_obj = task
    n_occ = ncas // 2
    spec = ansatz.build_ansatz(ansatz_name, jw_obj, n_occ)

    if ncas == 4:
        engine = noise.ExactDensityMatrixEngine(spec, jw_obj, p_ro=noise.PRIMARY_P_RO)
        m, _ = engine.evaluate_noisy(best_theta, p_2q)
        # Exact infinite-shot REM is unbiased, so energy_rem_p_ro_1e3_ha equals energy_p_ro_0_ha
        # (readout mitigation cost appears strictly in QWC variance inflation).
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
        ops = _get_worker_trajectory_ops(geom, ncas, jw_obj)
        engine_t = noise.BlockShortcutTrajectoryEngine(spec, jw_obj, p_ro=noise.PRIMARY_P_RO, operators=ops)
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
        "kind": "sweep",
        "geom": geom,
        "ncas": ncas,
        "ansatz": ansatz_name,
        "idx_p": idx_p,
        "point": point,
        "wall_time_s": float(time.perf_counter() - t_wall0),
        "cpu_time_s": float(time.process_time() - t_cpu0),
    }


def _resolve_git_executable() -> str | None:
    """Resolve git strictly from PATH entries excluding empty/'.' CWD entries."""
    raw_path = os.environ.get("PATH", "")
    safe_entries = [entry for entry in raw_path.split(os.pathsep) if entry and entry not in (".", "./", ".\\")]
    if not safe_entries:
        return None
    return shutil.which("git", path=os.pathsep.join(safe_entries))


def _read_loadavg() -> list[float] | None:
    if hasattr(os, "getloadavg"):
        try:
            return [round(v, 2) for v in os.getloadavg()]
        except OSError:
            return None
    return None


def collect_provenance(workers: int, load_start: list[float] | None = None) -> dict[str, Any]:
    git_exe = _resolve_git_executable()

    def _git(*args: str) -> tuple[bool, str]:
        if git_exe is None:
            print("[EXP-004 Tier-1] WARNING: git executable not found on PATH", file=sys.stderr, flush=True)
            return False, ""
        try:
            proc = subprocess.run(
                [git_exe, "--no-replace-objects", "-C", str(EXP_DIR), *args],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                check=False,
                timeout=15,
            )
            if proc.returncode != 0:
                msg = proc.stderr.strip() or f"exit {proc.returncode}"
                print(f"[EXP-004 Tier-1] WARNING: git {' '.join(args)} failed: {msg}", file=sys.stderr, flush=True)
                return False, ""
            return True, proc.stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"[EXP-004 Tier-1] WARNING: git {' '.join(args)} error: {exc}", file=sys.stderr, flush=True)
            return False, ""

    ok_head, head_sha = _git("rev-parse", "HEAD")
    ok_status, status_out = _git("status", "--porcelain")

    cpu_model = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    if not cpu_model:
        cpu_model = platform.processor() or "unknown"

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
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu_model,
        "workers": int(workers),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "load_average_at_start": _read_loadavg() if load_start is None else load_start,
        "load_average_at_end": None,
        "completed_at_utc": None,
    }


def _safe_mp_context() -> multiprocessing.context.BaseContext:
    methods = multiprocessing.get_all_start_methods()
    if os.name == "posix" and "forkserver" in methods:
        return multiprocessing.get_context("forkserver")
    return multiprocessing.get_context("spawn")


def _validate_receipt_for_scoring(existing: dict[str, Any]) -> None:
    """Validate receipt envelope, Tier-0 hash, and preregistered config before --score-only."""
    if existing.get("schema_version") != 1:
        raise ValueError(f"Unsupported receipt schema_version: {existing.get('schema_version')!r}")
    if existing.get("experiment_id") != "EXP-004":
        raise ValueError(f"Unexpected experiment_id: {existing.get('experiment_id')!r}")
    if existing.get("stage") != "tier1_vqe_qpe":
        raise ValueError(f"Unexpected stage (expected 'tier1_vqe_qpe'): {existing.get('stage')!r}")
    prov = existing.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError("Missing or invalid provenance object in receipt")
    if prov.get("tier0_receipt_sha256") != TIER0_RECEIPT_SHA256:
        raise ValueError(
            f"Receipt tier0_receipt_sha256 mismatch: expected {TIER0_RECEIPT_SHA256}, "
            f"got {prov.get('tier0_receipt_sha256')!r}"
        )
    cfg = existing.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("Missing or invalid config object in receipt")
    if cfg.get("spin_penalty") != ansatz.SPIN_PENALTY:
        raise ValueError(f"Config spin_penalty mismatch: expected {ansatz.SPIN_PENALTY}, got {cfg.get('spin_penalty')!r}")
    nm = cfg.get("noise_model")
    if not isinstance(nm, dict):
        raise ValueError("Missing or invalid config.noise_model in receipt")
    if nm.get("primary_p_2q") != noise.PRIMARY_P2Q or nm.get("primary_p_ro") != noise.PRIMARY_P_RO:
        raise ValueError(
            f"Config primary noise mismatch: expected p_2q={noise.PRIMARY_P2Q}, p_ro={noise.PRIMARY_P_RO}"
        )
    if nm.get("one_qubit_error_ratio") != noise.ONE_QUBIT_ERROR_RATIO:
        raise ValueError(
            f"Config one_qubit_error_ratio mismatch: expected {noise.ONE_QUBIT_ERROR_RATIO}"
        )


def _lpt_pair_order() -> tuple[tuple[int, str], ...]:
    """Longest-processing-time-first ordering of (ncas, ansatz), verified against ACTIVE_SPACES x ANSATZ_NAMES."""
    order = (
        (8, "uccgsd2"),
        (4, "uccgsd2"),
        (8, "qnp_hea"),
        (6, "uccgsd2"),
        (4, "qnp_hea"),
        (6, "qnp_hea"),
        (8, "uccsd"),
        (6, "uccsd"),
        (4, "uccsd"),
    )
    expected = {(ncas, name) for ncas in ACTIVE_SPACES for name in ansatz.ANSATZ_NAMES}
    if set(order) != expected or len(order) != len(expected):
        raise RuntimeError(f"LPT order mismatch vs ACTIVE_SPACES x ANSATZ_NAMES: {order}")
    return order


def run_all(workers: int, output_label: str = "<in-memory>") -> dict[str, Any]:
    t_total_wall0 = time.perf_counter()
    t_total_cpu0 = time.process_time()
    load_start = _read_loadavg()

    tier0, jw_map = load_verified_tier0()
    prov = collect_provenance(workers, load_start=load_start)
    print(
        f"[EXP-004 Tier-1] starting run | workers={workers} | git_commit={prov['git_commit']} | "
        f"dirty={prov['git_uncommitted_changes']} | load_start={load_start} | output={output_label}",
        file=sys.stderr,
        flush=True,
    )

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

    lpt_order = _lpt_pair_order()
    per_geom_wall_s: dict[str, float] = {}
    per_geom_cpu_s: dict[str, float] = {}
    total_tasks_per_geom = len(lpt_order) * (2 * len(SEEDS) + len(noise.NOISE_SWEEP_P2Q))

    def _run_geometry_in_process(geom: str) -> tuple[float, float]:
        g_wall0 = time.perf_counter()
        g_cpu_sum = 0.0
        done = 0
        for ncas, ansatz_name in lpt_order:
            cas_key = f"cas{ncas}"
            entry = ansatze_payload[ansatz_name]["active_spaces"][cas_key]["geometries"][geom]
            for seed in SEEDS:
                item = _run_ideal_seed_task((geom, ncas, ansatz_name, seed, jw_map[(geom, ncas)]))
                entry["ideal"]["seeds"].append(
                    {k: v for k, v in item.items() if k not in ("kind", "geom", "ncas", "ansatz")}
                )
                g_cpu_sum += float(item["cpu_time_s"])
                done += 1
            entry["ideal"]["seeds"].sort(key=lambda s: int(s["seed"]))
            best_seed = min(entry["ideal"]["seeds"], key=lambda s: float(s["objective_ha"]))
            pts: list[tuple[int, dict[str, Any]]] = []
            sw_wall = 0.0
            sw_cpu = 0.0
            for idx_p, p_2q in enumerate(noise.NOISE_SWEEP_P2Q):
                sw = _run_noise_sweep_point_task(
                    (geom, ncas, ansatz_name, idx_p, float(p_2q), best_seed["theta"], jw_map[(geom, ncas)])
                )
                pts.append((sw["idx_p"], sw["point"]))
                sw_wall += float(sw["wall_time_s"])
                sw_cpu += float(sw["cpu_time_s"])
                g_cpu_sum += float(sw["cpu_time_s"])
                done += 1
            pts.sort(key=lambda pair: pair[0])
            entry["noise_sweep"] = [pt for _, pt in pts]
            entry["noise_sweep_task_wall_time_s"] = sw_wall
            entry["noise_sweep_cpu_time_s"] = sw_cpu
            for seed in SEEDS:
                nitem = _run_noisy_seed_task((geom, ncas, ansatz_name, seed, jw_map[(geom, ncas)]))
                entry["primary_noisy"]["seeds"].append(
                    {k: v for k, v in nitem.items() if k not in ("kind", "geom", "ncas", "ansatz")}
                )
                g_cpu_sum += float(nitem["cpu_time_s"])
                done += 1
            entry["primary_noisy"]["seeds"].sort(key=lambda s: int(s["seed"]))
            print(
                f"[EXP-004 Tier-1] {geom}: {done}/{total_tasks_per_geom} tasks "
                f"({time.perf_counter() - g_wall0:.1f}s elapsed)",
                file=sys.stderr,
                flush=True,
            )
        return float(time.perf_counter() - g_wall0), float(g_cpu_sum)

    if workers == 1:
        for geom in GEOMETRIES:
            per_geom_wall_s[geom], per_geom_cpu_s[geom] = _run_geometry_in_process(geom)
            print(
                f"[EXP-004 Tier-1] geometry {geom} finished in {per_geom_wall_s[geom]:.2f} s wall "
                f"({per_geom_cpu_s[geom]:.2f} s worker CPU)",
                file=sys.stderr,
                flush=True,
            )
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=_safe_mp_context())
        try:
            for geom in GEOMETRIES:
                g_wall0 = time.perf_counter()
                g_cpu_sum = 0.0
                done = 0

                # Submit both heaviest-first ideal tasks and independent noisy tasks immediately
                # (no blocking ideal barrier), then submit each (ncas, ansatz) noise sweep as soon
                # as its 5 ideal seeds complete so workers stay packed throughout the geometry.
                pending: set[Any] = set()
                for ncas, ansatz_name in lpt_order:
                    for seed in SEEDS:
                        pending.add(
                            pool.submit(_run_ideal_seed_task, (geom, ncas, ansatz_name, seed, jw_map[(geom, ncas)]))
                        )
                for ncas, ansatz_name in lpt_order:
                    for seed in SEEDS:
                        pending.add(
                            pool.submit(_run_noisy_seed_task, (geom, ncas, ansatz_name, seed, jw_map[(geom, ncas)]))
                        )

                ideal_done_counts: dict[tuple[int, str], int] = {}
                sweep_buckets: dict[tuple[int, str], list[tuple[int, dict[str, Any]]]] = {}
                sweep_task_walls: dict[tuple[int, str], float] = {}
                sweep_cpus: dict[tuple[int, str], float] = {}

                while pending:
                    for fut in as_completed(list(pending)):
                        pending.remove(fut)
                        item = fut.result()
                        done += 1
                        g_cpu_sum += float(item["cpu_time_s"])
                        kind = item["kind"]
                        ncas = int(item["ncas"])
                        ansatz_name = str(item["ansatz"])
                        cas_key = f"cas{ncas}"
                        entry = ansatze_payload[ansatz_name]["active_spaces"][cas_key]["geometries"][geom]

                        if kind == "ideal":
                            entry["ideal"]["seeds"].append(
                                {k: v for k, v in item.items() if k not in ("kind", "geom", "ncas", "ansatz")}
                            )
                            pair_key = (ncas, ansatz_name)
                            ideal_done_counts[pair_key] = ideal_done_counts.get(pair_key, 0) + 1
                            if ideal_done_counts[pair_key] == len(SEEDS):
                                seeds_list = entry["ideal"]["seeds"]
                                seeds_list.sort(key=lambda s: int(s["seed"]))
                                # Select best singlet seed by penalized objective_ha (protects f00 cas8 qnp_hea).
                                best_seed = min(seeds_list, key=lambda s: float(s["objective_ha"]))
                                for idx_p, p_2q in enumerate(noise.NOISE_SWEEP_P2Q):
                                    pending.add(
                                        pool.submit(
                                            _run_noise_sweep_point_task,
                                            (
                                                geom,
                                                ncas,
                                                ansatz_name,
                                                idx_p,
                                                float(p_2q),
                                                best_seed["theta"],
                                                jw_map[(geom, ncas)],
                                            ),
                                        )
                                    )
                        elif kind == "noisy":
                            entry["primary_noisy"]["seeds"].append(
                                {k: v for k, v in item.items() if k not in ("kind", "geom", "ncas", "ansatz")}
                            )
                        elif kind == "sweep":
                            pair_key = (ncas, ansatz_name)
                            sweep_buckets.setdefault(pair_key, []).append((item["idx_p"], item["point"]))
                            sweep_task_walls[pair_key] = sweep_task_walls.get(pair_key, 0.0) + float(
                                item["wall_time_s"]
                            )
                            sweep_cpus[pair_key] = sweep_cpus.get(pair_key, 0.0) + float(item["cpu_time_s"])
                        else:
                            raise RuntimeError(f"Unknown task kind: {kind!r}")

                        if done % 21 == 0 or done == total_tasks_per_geom:
                            print(
                                f"[EXP-004 Tier-1] {geom}: {done}/{total_tasks_per_geom} tasks "
                                f"({time.perf_counter() - g_wall0:.1f}s elapsed)",
                                file=sys.stderr,
                                flush=True,
                            )
                        # Break to refresh as_completed when new sweep tasks were added.
                        if kind == "ideal" and ideal_done_counts[(ncas, ansatz_name)] == len(SEEDS):
                            break

                for (ncas, ansatz_name), pts in sweep_buckets.items():
                    pts.sort(key=lambda pair: pair[0])
                    cas_key = f"cas{ncas}"
                    entry = ansatze_payload[ansatz_name]["active_spaces"][cas_key]["geometries"][geom]
                    entry["noise_sweep"] = [pt for _, pt in pts]
                    entry["noise_sweep_task_wall_time_s"] = sweep_task_walls[(ncas, ansatz_name)]
                    entry["noise_sweep_cpu_time_s"] = sweep_cpus[(ncas, ansatz_name)]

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
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

    prov["load_average_at_end"] = _read_loadavg()
    prov["completed_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    total_wall = float(time.perf_counter() - t_total_wall0)
    total_cpu = float(time.process_time() - t_total_cpu0) + sum(per_geom_cpu_s.values())

    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": "EXP-004",
        "stage": "tier1_vqe_qpe",
        "provenance": prov,
        "config": {
            "geometries": list(GEOMETRIES),
            "active_spaces": [f"cas{n}" for n in ACTIVE_SPACES],
            "ansatze": list(ansatz.ANSATZ_NAMES),
            "seeds": list(SEEDS),
            "base_init_seed": BASE_INIT_SEED,
            "init_scale_ucc": INIT_SCALE_UCC,
            "init_scale_hea": INIT_SCALE_HEA,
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
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Fresh output JSON receipt path in an existing writable directory (refuses overwrite).",
    )
    mode.add_argument(
        "--score-only",
        type=Path,
        default=None,
        help="Re-run preregistered Rules 2-7 scoring on an existing results.json receipt (prints JSON to stdout).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of single-threaded worker processes for --output (default: min(8, cpu_count)).",
    )
    args = parser.parse_args(argv)

    if args.score_only is not None:
        if args.workers is not None:
            parser.error("--workers cannot be combined with --score-only")
        try:
            tier0, _ = load_verified_tier0()
            existing = read_bounded_regular_json(args.score_only)
            _validate_receipt_for_scoring(existing)
            scored = metrics.score_exp004(existing, tier0)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        embedded = existing.get("scoring")
        scoring_match = embedded == scored if embedded is not None else None
        op = scored["operational_gates"]
        print(
            f"[EXP-004 --score-only] verdict={scored['verdict']} | decision={scored['project_decision']} | "
            f"cost_pass={op['cost_pass']} | wall_pass={op['wall_time_bound_pass']} | "
            f"tier0_sha_match=True | embedded_scoring_match={scoring_match}",
            file=sys.stderr,
            flush=True,
        )
        try:
            print(json.dumps(scored, indent=2, sort_keys=True, allow_nan=False))
        except BrokenPipeError:
            return 0
        if scoring_match is False:
            print("ERROR: Recomputed scoring does not match embedded receipt['scoring'].", file=sys.stderr)
            return 1
        return 0

    workers = min(8, os.cpu_count() or 1) if args.workers is None else int(args.workers)
    if workers < 1:
        parser.error("--workers must be >= 1")

    try:
        validate_output_path(args.output)
    except (ValueError, FileExistsError, PermissionError) as exc:
        parser.error(str(exc))

    payload = run_all(workers=workers, output_label=str(args.output))
    encoded = render_results_json_bytes(payload)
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
