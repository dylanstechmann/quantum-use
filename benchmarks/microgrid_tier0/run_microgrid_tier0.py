#!/usr/bin/env python3
"""MICROGRID-TIER0 runner: single-microgrid exact DP/MILP and coupled MMG-UC scaling gates.

Executes the frozen Tier-0 protocol for the microgrid-mail benchmark: exact upstream
discrete-SOC dynamic programming (N=50, N=400), continuous-SOC SciPy HiGHS MILP in both
verbatim upstream-parity and bug-corrected engineering modes, and a coupled
multi-microgrid unit-commitment sweep solved by SciPy HiGHS MILP and OR-Tools CP-SAT.

Always verifies the pinned SHA-256 of ``microgrid_data.json`` and records the SHA-256 of
every frozen source file. Output receipts are never overwritten; pass a fresh ``--output``
path inside an existing writable directory. ``--verify-receipt`` re-checks an existing
receipt against the current data/source hashes and recomputes the Tier-0 gate.

Gate (owner-approved, uniform and pre-committed)
------------------------------------------------
A solver run *meets the target* when both hold:

- ``certified_nonlinear_gap_pct <= 0.50`` where the gap is computed from the exact nonlinear
  cost of the returned schedule and a valid dual / best bound for that solver's model, and
- ``solve_time_s <= 60.0`` measured around the solver call only (model build time is recorded
  separately as ``build_time_s`` and the build-inclusive total as ``wall_time_s``). There is no
  grace period: a run whose measured solver-call time exceeds 60.0 s fails the latency criterion
  even when it stops at its own 60 s limit, and such a failure can trigger escalation.

The raw solver MIP gap is stored separately as ``solver_mip_gap_pct``; it is never used for the
gate. A run that reaches the target gap inside the budget passes even when the solver stops at
its own time limit, and a run whose certified gap or measured solve time exceeds the target
fails. Per-run booleans ``gap_meets_target`` and ``latency_meets_target`` are recorded next to
``meets_gate_target``, and the gate records the worst-case solve time, worst-case wall time and
worst-case certified gap across every scheduled run (untimed failures included).

Escalation is triggered when (a) any single-microgrid scenario fails the target in either of
its two MILP modes (``upstream_parity`` and ``engineering_standard`` are both required), or
(b) any pre-committed MMG-UC instance ``(M, T, seed)`` misses the target under *every* solver
scheduled on it. Failures are never averaged or hidden by seed aggregation: the gate also lists
every individual failing run. Coverage is validated before the gate is evaluated or a receipt is
accepted; empty, partial, duplicated or extra coverage raises instead of silently passing.
"""

from __future__ import annotations

import os

_THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
for _env in _THREAD_ENV_VARS:  # must precede NumPy/SciPy/OR-Tools imports
    os.environ.setdefault(_env, "1")

import argparse
import errno
import hashlib
import json
import math
import platform
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import ortools
import scipy

BENCH_DIR = Path(__file__).resolve().parent
DATA_PATH = BENCH_DIR / "microgrid_data.json"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import microgrid_single as single  # noqa: E402
import microgrid_uc as uc  # noqa: E402

MICROGRID_DATA_SHA256 = "2cd3dccdb1f7d607a4f8edf729bf42822880b27162121705366f822a789b6801"
SOURCE_FILES = (
    "microgrid_single.py",
    "microgrid_uc.py",
    "run_microgrid_tier0.py",
    "requirements.txt",
)
SCHEMA_VERSION = 2
BENCHMARK_ID = "MICROGRID-TIER0"
STAGE = "tier0_classical_milp_dp"
SINGLE_DP_STEPS = (50, 400)
SINGLE_PWL_SEGMENTS = single.SINGLE_PWL_SEGMENTS
SINGLE_MILP_TIME_LIMIT_S = 60.0
SINGLE_MIP_REL_GAP = 1e-4
MMG_PWL_SEGMENTS = uc.MMG_PWL_SEGMENTS
MMG_TIME_LIMIT_S = 60.0
MMG_MIP_REL_GAP = 1e-4
GATE_TARGET_CERTIFIED_GAP_PCT = 0.50
GATE_TIME_LIMIT_S = 60.0
MAX_RECEIPT_BYTES = 64 * 1024 * 1024
PARITY_ATOL = 1e-9
MMG_SOLVER_NAMES = ("scipy_highs_milp", "ortools_cpsat")
SINGLE_SOLVER_NAMES = (
    "exact_dp_N50",
    "exact_dp_N400",
    "exact_dp_N50_upstream_bug_compat",
    "scipy_highs_milp_upstream_parity",
    "scipy_highs_milp_engineering_standard",
)
SINGLE_MILP_MODES = ("upstream_parity", "engineering_standard")
SINGLE_DP_REQUIRED_FIELDS = (
    "solver",
    "n_steps",
    "status",
    "optimal",
    "total_cost_usd",
    "solver_mip_gap_pct",
    "max_constraint_violation",
    "build_time_s",
    "solve_time_s",
    "wall_time_s",
    "cpu_time_s",
)
SINGLE_MILP_REQUIRED_FIELDS = (
    "solver",
    "mode",
    "status",
    "optimal",
    "has_incumbent",
    "total_cost_usd",
    "exact_nonlinear_cost_usd",
    "milp_objective_usd",
    "mip_dual_bound_usd",
    "pwl_approximation_gap_usd",
    "pwl_error_bound_usd",
    "solver_mip_gap_pct",
    "certified_nonlinear_gap_pct",
    "max_constraint_violation",
    "n_pwl_segments",
    "gap_meets_target",
    "latency_meets_target",
    "meets_gate_target",
    "build_time_s",
    "solve_time_s",
    "wall_time_s",
    "cpu_time_s",
)
MMG_RUN_REQUIRED_FIELDS = (
    "solver",
    "n_microgrids",
    "horizon_hours",
    "seed",
    "status",
    "optimal",
    "has_incumbent",
    "n_pwl_segments",
    "solver_mip_gap_pct",
    "certified_nonlinear_gap_pct",
    "pwl_error_bound_usd",
    "gap_meets_target",
    "latency_meets_target",
    "meets_gate_target",
    "build_time_s",
    "solve_time_s",
    "wall_time_s",
    "cpu_time_s",
)
GATE_DEFINITION = (
    "Uniform pre-committed criterion: a solver run meets the target when its certified nonlinear "
    "gap (exact nonlinear incumbent cost versus that solver's valid dual/best bound) is "
    "<= 0.50% AND its measured solver-call time is <= 60.0 s (no grace period; a full-limit run "
    "measured just above 60 s fails). Escalation is triggered when (a) a "
    "single-microgrid scenario fails the criterion in either MILP mode (upstream_parity and "
    "engineering_standard are both required), or (b) any pre-committed MMG-UC instance "
    "(M, T, seed) fails the criterion under every solver scheduled on that instance. No seed "
    "aggregation is applied: individual failing runs are listed explicitly, and incomplete "
    "coverage is rejected rather than passing."
)
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_LINK_FALLBACK_ERRNOS = frozenset(
    {
        errno.EPERM,
        errno.EOPNOTSUPP,
        errno.EXDEV,
        errno.ENOSYS,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)
_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _is_symlink_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        st = path.lstat()
        reparse_tag = getattr(st, "st_reparse_tag", 0)
        if reparse_tag == _IO_REPARSE_TAG_MOUNT_POINT:
            return True
    except OSError:
        pass
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def load_strict_json_text(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def render_results_json_bytes(payload: dict[str, Any]) -> bytes:
    """Render canonical strict RFC-8259 JSON (sorted keys, 2-space indent, trailing newline)."""
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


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
            linked = False
            try:
                os.link(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                linked = True
            except FileExistsError:
                raise
            except OSError as exc:
                if exc.errno not in _LINK_FALLBACK_ERRNOS:
                    raise
            if not linked:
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
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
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

    tmp_path = parent / tmp_name
    tmp_created = False
    try:
        with tmp_path.open("xb") as handle:
            tmp_created = True
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        linked = False
        try:
            os.link(tmp_path, path)
            linked = True
        except FileExistsError:
            raise
        except OSError:
            pass
        if not linked:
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
        try:
            tmp_path.unlink()
        except OSError:
            pass
        tmp_created = False
    except BaseException:
        if tmp_created:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def read_bounded_regular_json(path: Path, max_bytes: int = MAX_RECEIPT_BYTES) -> dict[str, Any]:
    """Safely read a regular non-symlink JSON file up to max_bytes and parse strictly."""
    if ".." in path.parts:
        raise ValueError(f"Input path must not contain parent-traversal ('..') segments: {path}")
    if _is_symlink_or_junction(path):
        raise ValueError(f"Input path must not be a symbolic link or junction: {path}")

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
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


def _resolve_git_executable() -> str | None:
    """Resolve git strictly from absolute PATH directories (never CWD or relative entries)."""
    raw_path = os.environ.get("PATH", "")
    for entry in raw_path.split(os.pathsep):
        cleaned = entry.strip('"') if os.name == "nt" else entry
        if not cleaned or not Path(cleaned).is_absolute():
            continue
        found = shutil.which(os.path.join(cleaned, "git"))
        if found is not None:
            return found
    return None


def _read_loadavg() -> list[float] | None:
    if hasattr(os, "getloadavg"):
        try:
            return [round(v, 2) for v in os.getloadavg()]
        except OSError:
            return None
    return None


def collect_provenance() -> dict[str, Any]:
    git_exe = _resolve_git_executable()

    def _git(*args: str) -> tuple[bool, str]:
        if git_exe is None:
            print("[microgrid Tier-0] WARNING: git executable not found on PATH", file=sys.stderr, flush=True)
            return False, ""
        try:
            proc = subprocess.run(
                [git_exe, "--no-replace-objects", "-C", str(BENCH_DIR), *args],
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
                print(
                    f"[microgrid Tier-0] WARNING: git {' '.join(args)} failed: {msg}",
                    file=sys.stderr,
                    flush=True,
                )
                return False, ""
            return True, proc.stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(
                f"[microgrid Tier-0] WARNING: git {' '.join(args)} error: {exc}",
                file=sys.stderr,
                flush=True,
            )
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
        "source_sha256": {name: sha256_file(BENCH_DIR / name) for name in SOURCE_FILES},
        "data_sha256": MICROGRID_DATA_SHA256,
        "dataset_id": "microgrid-mail-public-tier0-v1",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "ortools_version": getattr(ortools, "__version__", "unknown"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "cpu_model": cpu_model,
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", ""),
        "vec_lib_maximum_threads": os.environ.get("VECLIB_MAXIMUM_THREADS", ""),
        "blis_num_threads": os.environ.get("BLIS_NUM_THREADS", ""),
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS", ""),
        "load_average_at_start": _read_loadavg(),
        "load_average_at_end": None,
        "completed_at_utc": None,
    }


def load_verified_data() -> dict[str, Any]:
    """Load microgrid_data.json, verifying the pinned SHA-256 and parsing strictly."""
    raw = DATA_PATH.read_bytes()
    actual_sha = sha256_bytes(raw)
    if actual_sha != MICROGRID_DATA_SHA256:
        raise ValueError(f"microgrid_data.json SHA-256 mismatch: expected {MICROGRID_DATA_SHA256}, got {actual_sha}")
    data = load_strict_json_text(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("microgrid_data.json must contain a top-level JSON object")
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported microgrid data schema_version: {data.get('schema_version')!r}")
    return data


def _gate_targets(record: dict[str, Any]) -> dict[str, bool]:
    """Apply the uniform pre-committed criterion to one solver record.

    ``gap_meets_target`` requires a certified nonlinear gap against a valid dual/best bound;
    ``latency_meets_target`` requires a measured solver-call time inside the budget. Records
    without an incumbent (``certified_nonlinear_gap_pct`` is ``None``) always fail closed.
    """
    gap = record.get("certified_nonlinear_gap_pct")
    solve_s = record.get("solve_time_s")
    has_incumbent = bool(record.get("has_incumbent", False))
    gap_ok = bool(
        has_incumbent
        and gap is not None
        and math.isfinite(float(gap))
        and float(gap) <= GATE_TARGET_CERTIFIED_GAP_PCT
    )
    latency_ok = bool(
        solve_s is not None and math.isfinite(float(solve_s)) and float(solve_s) <= GATE_TIME_LIMIT_S
    )
    return {
        "gap_meets_target": gap_ok,
        "latency_meets_target": latency_ok,
        "meets_gate_target": bool(gap_ok and latency_ok),
    }


def certification_status_of(
    record: dict[str, Any],
    *,
    exact_key: str = "exact_nonlinear_cost_usd",
    bound_key: str = "mip_dual_bound_usd",
    gap_key: str = "certified_nonlinear_gap_pct",
) -> tuple[float | None, str]:
    """Re-derive the certified gap and its status from the stored exact cost and bound.

    Standardized records store the solver dual/best bound in ``mip_dual_bound_usd`` (CP-SAT's
    ``best_bound_usd`` is mapped there); a raw CP-SAT record that only carries
    ``best_bound_usd`` is also accepted when ``mip_dual_bound_usd`` is absent.
    """
    exact = record.get(exact_key)
    if bound_key in record:
        bound = record.get(bound_key)
    elif str(record.get("solver")) == "ortools_cpsat":
        bound = record.get("best_bound_usd")
    else:
        bound = None
    gap, status = uc.certified_gap(exact, bound)
    return gap, status


def _with_gate_targets(record: dict[str, Any]) -> dict[str, Any]:
    targets = _gate_targets(record)
    record["gap_meets_target"] = targets["gap_meets_target"]
    record["latency_meets_target"] = targets["latency_meets_target"]
    record["meets_gate_target"] = targets["meets_gate_target"]
    return record


def _failed_record(
    solver: str,
    *,
    phase: str,
    error: BaseException | str,
    n_microgrids: int | None = None,
    horizon_hours: int | None = None,
    seed: int | None = None,
    mode: str | None = None,
    n_pwl_segments: int | None = None,
    pwl_error_bound_usd: float | None = None,
    wall_time_s: float = 0.0,
    cpu_time_s: float = 0.0,
) -> dict[str, Any]:
    """Structured failed/non-solving record: explicit nulls, never a pass.

    A solver exception must not discard sweep progress, and it must never be turned into a pass;
    the record fails closed (``meets_gate_target`` False with ``None`` gap fields).
    """
    message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    record: dict[str, Any] = {
        "solver": str(solver),
        "status": "SOLVER_ERROR",
        "optimal": False,
        "has_incumbent": False,
        "error_phase": str(phase),
        "error_message": str(message)[:300],
        "mode": mode,
        "n_pwl_segments": n_pwl_segments,
        "pwl_error_bound_usd": pwl_error_bound_usd,
        "total_cost_usd": None,
        "milp_objective_usd": None,
        "mip_dual_bound_usd": None,
        "solver_mip_gap_pct": None,
        "exact_nonlinear_cost_usd": None,
        "certified_nonlinear_gap_pct": None,
        "certification_status": "no_incumbent",
        "pwl_approximation_gap_usd": None,
        "max_constraint_violation": None,
        "build_time_s": None,
        "solve_time_s": None,
        "wall_time_s": float(wall_time_s),
        "cpu_time_s": float(cpu_time_s),
    }
    if n_microgrids is not None:
        record["n_microgrids"] = int(n_microgrids)
    if horizon_hours is not None:
        record["horizon_hours"] = int(horizon_hours)
    if seed is not None:
        record["seed"] = int(seed)
    return _with_gate_targets(record)


def _standardize_dp_record(dpsol: dict[str, Any], with_soc: bool = True) -> dict[str, Any]:
    """DP record with explicit build/solve timing (the DP has no separate model build)."""
    record: dict[str, Any] = {
        "solver": str(dpsol["solver"]),
        "n_steps": int(dpsol["n_steps"]),
        "status": "OPTIMAL",
        "optimal": True,
        "total_cost_usd": float(dpsol["total_cost_usd"]),
        "solver_mip_gap_pct": None,
        "build_time_s": 0.0,
        "solve_time_s": float(dpsol["wall_time_s"]),
        "wall_time_s": float(dpsol["wall_time_s"]),
        "cpu_time_s": float(dpsol["cpu_time_s"]),
        "max_constraint_violation": float(
            max(
                dpsol["max_power_violation_kw"],
                dpsol["max_soc_violation"],
                dpsol["terminal_soc_error"],
            )
        ),
    }
    if with_soc:
        record["soc_end_of_hour"] = [float(v) for v in dpsol["soc_end_of_hour"]]
    return record


def _standardize_single_milp_record(milsol: dict[str, Any]) -> dict[str, Any]:
    record = {
        "solver": str(milsol["solver"]),
        "mode": str(milsol["mode"]),
        "status": int(milsol["status"]),
        "status_name": str(milsol.get("status_name", "")),
        "optimal": bool(int(milsol["status"]) == 0),
        "has_incumbent": True,
        "certification_status": str(milsol.get("certification_status", "")),
        "total_cost_usd": float(milsol["exact_nonlinear_cost_usd"]),
        "exact_nonlinear_cost_usd": float(milsol["exact_nonlinear_cost_usd"]),
        "milp_objective_usd": float(milsol["milp_objective_usd"]),
        "mip_dual_bound_usd": (
            None if milsol.get("mip_dual_bound_usd") is None else float(milsol["mip_dual_bound_usd"])
        ),
        "pwl_approximation_gap_usd": float(milsol["pwl_approximation_gap_usd"]),
        "pwl_error_bound_usd": float(milsol["pwl_error_bound_usd"]),
        "solver_mip_gap_pct": (
            None if milsol.get("solver_mip_gap_pct") is None else float(milsol["solver_mip_gap_pct"])
        ),
        "certified_nonlinear_gap_pct": (
            None
            if milsol.get("certified_nonlinear_gap_pct") is None
            else float(milsol["certified_nonlinear_gap_pct"])
        ),
        "max_constraint_violation": float(milsol["max_constraint_violation"]),
        "n_pwl_segments": int(milsol["n_pwl_segments"]),
        "build_time_s": float(milsol["build_time_s"]),
        "solve_time_s": float(milsol["solve_time_s"]),
        "wall_time_s": float(milsol["wall_time_s"]),
        "cpu_time_s": float(milsol["cpu_time_s"]),
    }
    return _with_gate_targets(record)


def run_single_microgrid(data: dict[str, Any]) -> dict[str, Any]:
    """Run N=50/N=400 exact DP, verbatim-parity DP, and both MILP modes on all 6 scenarios."""
    t_section_wall0 = time.perf_counter()
    t_section_cpu0 = time.process_time()
    references = data.get("upstream_dp51_references", {})
    scenarios: list[dict[str, Any]] = []

    for scenario, fault_hours in single.SINGLE_SCENARIOS:
        fault_list = [int(h) for h in fault_hours]
        print(
            f"[microgrid Tier-0] single {scenario}: DP N=50/N=400 + MILP parity/engineering",
            file=sys.stderr,
            flush=True,
        )

        dp50 = single.solve_single_dp(data, fault_list, n_steps=SINGLE_DP_STEPS[0], upstream_bug_compat=False)
        dp400 = single.solve_single_dp(data, fault_list, n_steps=SINGLE_DP_STEPS[1], upstream_bug_compat=False)
        dp50_bug = single.solve_single_dp(data, fault_list, n_steps=SINGLE_DP_STEPS[0], upstream_bug_compat=True)

        milp_records: list[dict[str, Any]] = []
        for mode in SINGLE_MILP_MODES:
            solver_name = f"scipy_highs_milp_{mode}"
            t_call0 = time.perf_counter()
            t_cpu0 = time.process_time()
            try:
                milp_records.append(
                    _standardize_single_milp_record(
                        single.solve_single_milp(
                            data,
                            fault_list,
                            mode=mode,
                            n_pwl_segments=SINGLE_PWL_SEGMENTS,
                            time_limit_s=SINGLE_MILP_TIME_LIMIT_S,
                            mip_rel_gap=SINGLE_MIP_REL_GAP,
                        )
                    )
                )
            except (RuntimeError, ValueError, OverflowError, ArithmeticError) as exc:
                print(
                    f"[microgrid Tier-0] single {scenario} {mode}: solver error {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                milp_records.append(
                    _failed_record(
                        solver_name,
                        phase=f"single_microgrid/{mode}",
                        error=exc,
                        mode=mode,
                        n_pwl_segments=SINGLE_PWL_SEGMENTS,
                        pwl_error_bound_usd=single.pwl_max_error_bound_usd(
                            data, SINGLE_PWL_SEGMENTS, mode=mode
                        ),
                        wall_time_s=float(time.perf_counter() - t_call0),
                        cpu_time_s=float(time.process_time() - t_cpu0),
                    )
                )

        parity_record: dict[str, Any] | None = None
        if scenario in references:
            ref = references[scenario]
            ref_soc = [float(v) for v in ref["soc_end_of_hour"]]
            ref_fault = [int(h) for h in ref["fault_hours_1based"]]
            ref_cost = float(ref["total_cost_usd"])
            max_soc_diff = max(abs(a - b) for a, b in zip(dp50_bug["soc_end_of_hour"], ref_soc))
            cost_diff = abs(float(dp50_bug["total_cost_usd"]) - ref_cost)
            audit = single.evaluate_soc_trajectory_upstream(
                data, ref_soc, ref_fault, upstream_bug_compat=True
            )
            audit_cost_diff = abs(float(audit["total_cost_usd"]) - ref_cost)
            if max_soc_diff > PARITY_ATOL or cost_diff > PARITY_ATOL or audit_cost_diff > PARITY_ATOL:
                raise RuntimeError(
                    f"Upstream DP parity failed for {scenario}: soc_diff={max_soc_diff:.3e}, "
                    f"cost_diff={cost_diff:.3e}, audit_cost_diff={audit_cost_diff:.3e}"
                )
            parity_record = {
                "reference_total_cost_usd": ref_cost,
                "reference_source_xls": ref.get("source_xls"),
                "max_abs_soc_diff": float(max_soc_diff),
                "cost_abs_diff": float(cost_diff),
                "audit_total_cost_usd": float(audit["total_cost_usd"]),
                "audit_cost_abs_diff": float(audit_cost_diff),
                "audit_max_power_violation_kw": float(audit["max_power_violation_kw"]),
                "audit_max_soc_violation": float(audit["max_soc_violation"]),
                "audit_terminal_soc_error": float(audit["terminal_soc_error"]),
                "passes": True,
            }

        solver_records = [
            _standardize_dp_record(dp50),
            _standardize_dp_record(dp400),
            _standardize_dp_record(dp50_bug),
            milp_records[0],
            milp_records[1],
        ]
        scenario_meets = bool(all(record["meets_gate_target"] for record in milp_records))
        scenarios.append(
            {
                "scenario": scenario,
                "fault_hours_1based": fault_list,
                "meets_gate_target": scenario_meets,
                "failing_milp_modes": [
                    record["mode"] for record in milp_records if not record["meets_gate_target"]
                ],
                "solvers": solver_records,
                "upstream_parity": parity_record,
            }
        )

    return {
        "scenarios": scenarios,
        "single_gate_meets_target": bool(all(s["meets_gate_target"] for s in scenarios)),
        "wall_time_s": float(time.perf_counter() - t_section_wall0),
        "cpu_time_s": float(time.process_time() - t_section_cpu0),
    }


def _standardize_highs_record(res: dict[str, Any]) -> dict[str, Any]:
    audit_cost = res.get("exact_nonlinear_cost_usd")
    record = {
        "solver": str(res["solver"]),
        "n_microgrids": int(res["n_microgrids"]),
        "horizon_hours": int(res["horizon_hours"]),
        "seed": int(res["seed"]),
        "status": int(res["status"]),
        "status_name": str(res.get("status_name", "")),
        "solver_message": str(res.get("solver_message", ""))[:300],
        "optimal": bool(res["optimal"]),
        "has_incumbent": bool(res.get("has_incumbent", audit_cost is not None)),
        "n_vars": int(res.get("n_vars", 0)),
        "n_binary_vars": int(res.get("n_binary_vars", 0)),
        "n_constraints": int(res.get("n_constraints", 0)),
        "n_pwl_segments": int(res["n_pwl_segments"]),
        "milp_objective_usd": None if res.get("milp_objective_usd") is None else float(res["milp_objective_usd"]),
        "mip_dual_bound_usd": None if res.get("mip_dual_bound_usd") is None else float(res["mip_dual_bound_usd"]),
        "solver_mip_gap_pct": (
            None if res.get("solver_mip_gap_pct") is None else float(res["solver_mip_gap_pct"])
        ),
        "exact_nonlinear_cost_usd": None if audit_cost is None else float(audit_cost),
        "certified_nonlinear_gap_pct": (
            None
            if res.get("certified_nonlinear_gap_pct") is None
            else float(res["certified_nonlinear_gap_pct"])
        ),
        "certification_status": str(res.get("certification_status", "")),
        "pwl_approximation_gap_usd": (
            None
            if res.get("pwl_approximation_gap_usd") is None
            else float(res["pwl_approximation_gap_usd"])
        ),
        "pwl_error_bound_usd": float(res["pwl_error_bound_usd"]),
        "max_constraint_violation": (
            None if res.get("max_constraint_violation") is None else float(res["max_constraint_violation"])
        ),
        "build_time_s": float(res["build_time_s"]),
        "solve_time_s": float(res["solve_time_s"]),
        "wall_time_s": float(res["wall_time_s"]),
        "cpu_time_s": float(res["cpu_time_s"]),
    }
    return _with_gate_targets(record)


def _standardize_cpsat_record(res: dict[str, Any]) -> dict[str, Any]:
    record = {
        "solver": str(res["solver"]),
        "n_microgrids": int(res["n_microgrids"]),
        "horizon_hours": int(res["horizon_hours"]),
        "seed": int(res["seed"]),
        "status": str(res["status"]),
        "optimal": bool(res["optimal"]),
        "has_incumbent": bool(res.get("has_incumbent", res.get("exact_nonlinear_cost_usd") is not None)),
        "n_pwl_segments": int(res["n_pwl_segments"]),
        "milp_objective_usd": (
            None if res.get("scaled_objective_usd") is None else float(res["scaled_objective_usd"])
        ),
        "mip_dual_bound_usd": None if res.get("best_bound_usd") is None else float(res["best_bound_usd"]),
        "solver_mip_gap_pct": (
            None if res.get("solver_mip_gap_pct") is None else float(res["solver_mip_gap_pct"])
        ),
        "exact_nonlinear_cost_usd": (
            None if res.get("exact_nonlinear_cost_usd") is None else float(res["exact_nonlinear_cost_usd"])
        ),
        "certified_nonlinear_gap_pct": (
            None
            if res.get("certified_nonlinear_gap_pct") is None
            else float(res["certified_nonlinear_gap_pct"])
        ),
        "certification_status": str(res.get("certification_status", "")),
        "power_unit_kw": float(res.get("power_unit_kw", uc.CPSAT_POWER_UNIT_KW)),
        "objective_unit_usd": float(res.get("objective_unit_usd", uc.CPSAT_OBJECTIVE_UNIT_USD)),
        "pwl_approximation_gap_usd": (
            None
            if res.get("pwl_approximation_gap_usd") is None
            else float(res["pwl_approximation_gap_usd"])
        ),
        "pwl_error_bound_usd": float(res["pwl_error_bound_usd"]),
        "max_constraint_violation": (
            None if res.get("max_constraint_violation") is None else float(res["max_constraint_violation"])
        ),
        "build_time_s": float(res["build_time_s"]),
        "solve_time_s": float(res["solve_time_s"]),
        "wall_time_s": float(res["wall_time_s"]),
        "cpu_time_s": float(res["cpu_time_s"]),
    }
    for optional in ("num_branches", "num_conflicts"):
        if optional in res:
            record[optional] = int(res[optional])
    return _with_gate_targets(record)


def _run_one_mmg_solver(
    inst: uc.MMGUCInstance,
    solver_name: str,
    solve_fn: Any,
) -> dict[str, Any]:
    """Run one solver on one instance, converting any exception into a failed record."""
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()
    try:
        raw = solve_fn(
            inst,
            time_limit_s=MMG_TIME_LIMIT_S,
            n_pwl_segments=MMG_PWL_SEGMENTS,
            **({"mip_rel_gap": MMG_MIP_REL_GAP} if solver_name == "scipy_highs_milp" else {}),
        )
    except (RuntimeError, ValueError, OverflowError, ArithmeticError, MemoryError) as exc:
        print(
            f"[microgrid Tier-0] mmg-uc M={inst.n_microgrids} T={inst.horizon_hours} "
            f"seed={inst.seed} {solver_name}: solver error {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return _failed_record(
            solver_name,
            phase=f"mmg_uc/{solver_name}",
            error=exc,
            n_microgrids=inst.n_microgrids,
            horizon_hours=inst.horizon_hours,
            seed=inst.seed,
            n_pwl_segments=MMG_PWL_SEGMENTS,
            pwl_error_bound_usd=uc.pwl_max_error_bound_usd(inst, MMG_PWL_SEGMENTS),
            wall_time_s=float(time.perf_counter() - t_wall0),
            cpu_time_s=float(time.process_time() - t_cpu0),
        )
    if solver_name == "scipy_highs_milp":
        return _standardize_highs_record(raw)
    return _standardize_cpsat_record(raw)


def run_mmg_uc(data: dict[str, Any]) -> dict[str, Any]:
    """Sweep the preregistered coupled MMG-UC grid with SciPy HiGHS and (optionally) CP-SAT."""
    t_section_wall0 = time.perf_counter()
    t_section_cpu0 = time.process_time()
    runs: list[dict[str, Any]] = []
    grid: list[dict[str, Any]] = []

    for n_microgrids, horizon_hours, seeds, run_cpsat in uc.MMG_UC_SWEEP_GRID:
        instance_results: list[dict[str, Any]] = []
        for seed in seeds:
            print(
                f"[microgrid Tier-0] mmg-uc M={n_microgrids} T={horizon_hours} seed={seed} "
                f"cpsat={run_cpsat}",
                file=sys.stderr,
                flush=True,
            )
            inst = uc.generate_mmg_uc_instance(data, n_microgrids, horizon_hours, int(seed))
            solver_records = [_run_one_mmg_solver(inst, "scipy_highs_milp", uc.solve_mmg_uc_highs)]
            if run_cpsat:
                solver_records.append(_run_one_mmg_solver(inst, "ortools_cpsat", uc.solve_mmg_uc_cpsat))
            instance_meets = bool(any(record["meets_gate_target"] for record in solver_records))
            runs.extend(solver_records)
            instance_results.append(
                {
                    "seed": int(seed),
                    "instance_meets_target": instance_meets,
                    "solvers": [
                        {
                            "solver": record["solver"],
                            "status": record["status"],
                            "optimal": record["optimal"],
                            "has_incumbent": record["has_incumbent"],
                            "certified_nonlinear_gap_pct": record["certified_nonlinear_gap_pct"],
                            "solver_mip_gap_pct": record["solver_mip_gap_pct"],
                            "exact_nonlinear_cost_usd": record["exact_nonlinear_cost_usd"],
                            "gap_meets_target": record["gap_meets_target"],
                            "latency_meets_target": record["latency_meets_target"],
                            "meets_gate_target": record["meets_gate_target"],
                            "solve_time_s": record["solve_time_s"],
                            "wall_time_s": record["wall_time_s"],
                        }
                        for record in solver_records
                    ],
                }
            )

        family_solved_all_seeds = bool(all(item["instance_meets_target"] for item in instance_results))
        grid.append(
            {
                "n_microgrids": int(n_microgrids),
                "horizon_hours": int(horizon_hours),
                "seeds": [int(s) for s in seeds],
                "run_cpsat": bool(run_cpsat),
                "instance_results": instance_results,
                "family_solved_all_seeds": family_solved_all_seeds,
                "all_instances_meet_target": family_solved_all_seeds,
            }
        )

    runs.sort(
        key=lambda r: (
            r["n_microgrids"],
            r["horizon_hours"],
            r["seed"],
            r["solver"],
        )
    )
    return {
        "grid": grid,
        "runs": runs,
        "wall_time_s": float(time.perf_counter() - t_section_wall0),
        "cpu_time_s": float(time.process_time() - t_section_cpu0),
    }


def expected_mmg_runs(grid: Sequence[dict[str, Any]]) -> list[tuple[int, int, int, str]]:
    """Exact expected (M, T, seed, solver) set implied by a receipt's sweep grid."""
    expected: list[tuple[int, int, int, str]] = []
    for point in grid:
        for seed in point["seeds"]:
            expected.append(
                (int(point["n_microgrids"]), int(point["horizon_hours"]), int(seed), MMG_SOLVER_NAMES[0])
            )
            if bool(point["run_cpsat"]):
                expected.append(
                    (int(point["n_microgrids"]), int(point["horizon_hours"]), int(seed), MMG_SOLVER_NAMES[1])
                )
    return expected


def _check_fields(record: dict[str, Any], fields: Sequence[str], label: str) -> None:
    for field in fields:
        _require(field in record, f"{label} is missing required field {field!r}")


def validate_single_coverage(single_section: Any) -> dict[str, Any]:
    """Fail closed unless every pre-committed single-microgrid scenario and solver is present."""
    _require(isinstance(single_section, dict), "Missing or invalid single_microgrid section")
    scenarios = single_section.get("scenarios")
    _require(isinstance(scenarios, list), "single_microgrid.scenarios must be a list")
    expected_names = [name for name, _ in single.SINGLE_SCENARIOS]
    actual_names = [str(s.get("scenario")) if isinstance(s, dict) else repr(s) for s in scenarios]
    _require(
        actual_names == expected_names,
        f"single_microgrid.scenarios mismatch: expected {expected_names}, got {actual_names}",
    )
    for scenario, (name, fault_hours) in zip(scenarios, single.SINGLE_SCENARIOS):
        _require(isinstance(scenario, dict), f"single_microgrid scenario {name!r} must be an object")
        _require(
            [int(h) for h in scenario.get("fault_hours_1based", [])] == [int(h) for h in fault_hours],
            f"single_microgrid scenario {name!r} fault_hours_1based mismatch",
        )
        solvers = scenario.get("solvers")
        _require(isinstance(solvers, list), f"single_microgrid scenario {name!r} solvers must be a list")
        _require(
            all(isinstance(record, dict) for record in solvers),
            f"single_microgrid scenario {name!r} solver records must all be objects",
        )
        _require(
            [str(record.get("solver")) for record in solvers if isinstance(record, dict)] == list(SINGLE_SOLVER_NAMES),
            f"single_microgrid scenario {name!r} solver set mismatch: expected {list(SINGLE_SOLVER_NAMES)}, "
            f"got {[record.get('solver') for record in solvers if isinstance(record, dict)]}",
        )
        for record in solvers:
            _require(isinstance(record, dict), f"single_microgrid scenario {name!r} solver record must be an object")
            if str(record["solver"]).startswith("scipy_highs_milp"):
                _check_fields(record, SINGLE_MILP_REQUIRED_FIELDS, f"single microgrid {name!r} {record['solver']}")
                _require(
                    int(record["n_pwl_segments"]) == SINGLE_PWL_SEGMENTS,
                    f"single microgrid {name!r} {record['solver']} n_pwl_segments "
                    f"{record['n_pwl_segments']!r} != {SINGLE_PWL_SEGMENTS}",
                )
            else:
                _check_fields(record, SINGLE_DP_REQUIRED_FIELDS, f"single microgrid {name!r} {record['solver']}")
        modes = sorted(str(r.get("mode")) for r in solvers if str(r.get("solver", "")).startswith("scipy_highs_milp"))
        _require(
            modes == sorted(SINGLE_MILP_MODES),
            f"single_microgrid scenario {name!r} must contain both MILP modes, got {modes}",
        )
    return {"single_scenarios": len(scenarios), "single_solver_runs": sum(len(s["solvers"]) for s in scenarios)}


def validate_mmg_coverage(mmg_section: Any) -> dict[str, Any]:
    """Fail closed unless the coupled sweep grid and its run set are exactly as pre-committed."""
    _require(isinstance(mmg_section, dict), "Missing or invalid mmg_uc section")
    grid = mmg_section.get("grid")
    _require(isinstance(grid, list), "mmg_uc.grid must be a list")
    configured = [
        {
            "n_microgrids": int(m),
            "horizon_hours": int(t),
            "seeds": [int(s) for s in seeds],
            "run_cpsat": bool(flag),
        }
        for m, t, seeds, flag in uc.MMG_UC_SWEEP_GRID
    ]
    recorded = [
        {
            "n_microgrids": point.get("n_microgrids"),
            "horizon_hours": point.get("horizon_hours"),
            "seeds": [int(s) for s in point.get("seeds", [])],
            "run_cpsat": bool(point.get("run_cpsat")),
        }
        for point in grid
        if isinstance(point, dict)
    ]
    _require(
        recorded == configured,
        f"mmg_uc.grid does not match the pre-committed sweep grid: recorded {recorded}",
    )
    for point in grid:
        _require(isinstance(point, dict), "mmg_uc grid point must be an object")
        seeds = [int(item.get("seed")) for item in point.get("instance_results", [])]
        _require(
            seeds == [int(s) for s in point["seeds"]],
            f"mmg_uc grid M={point['n_microgrids']} T={point['horizon_hours']} instance seeds "
            f"{seeds} != configured {[int(s) for s in point['seeds']]}",
        )
        for item in point["instance_results"]:
            _require(isinstance(item, dict), "mmg_uc instance result must be an object")
            solvers = [str(r.get("solver")) for r in item.get("solvers", [])]
            expected = [MMG_SOLVER_NAMES[0]] + ([MMG_SOLVER_NAMES[1]] if point["run_cpsat"] else [])
            _require(
                solvers == expected,
                f"mmg_uc instance M={point['n_microgrids']} T={point['horizon_hours']} "
                f"seed={item.get('seed')} solvers {solvers} != expected {expected}",
            )
            for record in item["solvers"]:
                _check_fields(
                    record,
                    ("solver", "meets_gate_target", "gap_meets_target", "latency_meets_target"),
                    "mmg_uc instance solver summary",
                )

    runs = mmg_section.get("runs")
    _require(isinstance(runs, list), "mmg_uc.runs must be a list")
    expected_runs = expected_mmg_runs(grid)
    actual_runs: list[tuple[int, int, int, str]] = []
    for run in runs:
        _require(isinstance(run, dict), "mmg_uc run entry must be an object")
        _check_fields(run, MMG_RUN_REQUIRED_FIELDS, f"mmg_uc run {run.get('solver')!r}")
        _require(
            int(run["n_pwl_segments"]) == MMG_PWL_SEGMENTS,
            f"mmg_uc run n_pwl_segments {run['n_pwl_segments']!r} != {MMG_PWL_SEGMENTS}",
        )
        actual_runs.append(
            (int(run["n_microgrids"]), int(run["horizon_hours"]), int(run["seed"]), str(run["solver"]))
        )
    _require(
        len(actual_runs) == len(set(actual_runs)),
        f"mmg_uc.runs contains duplicate (M, T, seed, solver) entries: {len(actual_runs)} != "
        f"{len(set(actual_runs))}",
    )
    missing = sorted(set(expected_runs) - set(actual_runs))
    extra = sorted(set(actual_runs) - set(expected_runs))
    _require(not missing, f"mmg_uc.runs is missing pre-committed runs: {missing}")
    _require(not extra, f"mmg_uc.runs contains runs outside the pre-committed grid: {extra}")
    _require(
        len(actual_runs) == len(expected_runs),
        f"mmg_uc.runs coverage mismatch: {len(actual_runs)} runs recorded, {len(expected_runs)} expected",
    )
    cpsat_runs = sum(1 for run in actual_runs if run[3] == "ortools_cpsat")
    cpsat_expected = sum(1 for run in expected_runs if run[3] == "ortools_cpsat")
    _require(
        cpsat_runs == cpsat_expected,
        f"mmg_uc CP-SAT presence mismatch: {cpsat_runs} CP-SAT runs recorded, {cpsat_expected} configured",
    )
    return {
        "mmg_grid_points": len(grid),
        "mmg_runs": len(actual_runs),
        "mmg_highs_runs": len(actual_runs) - cpsat_runs,
        "mmg_cpsat_runs": cpsat_runs,
    }


def _run_reason(record: dict[str, Any]) -> str:
    if not bool(record.get("has_incumbent", True)):
        return f"no certified incumbent ({record.get('status')})"
    if not bool(record.get("gap_meets_target", True)):
        gap = record.get("certified_nonlinear_gap_pct")
        return "certified gap unavailable" if gap is None else f"certified gap {float(gap):.5f}% > target"
    if not bool(record.get("latency_meets_target", True)):
        solve_s = record.get("solve_time_s")
        return "solve time unavailable" if solve_s is None else f"solve time {float(solve_s):.3f}s > target"
    return "meets target"


def evaluate_gate(single_section: dict[str, Any], mmg_section: dict[str, Any]) -> dict[str, Any]:
    """Validate coverage and recompute the pre-committed Tier-0 escalation gate."""
    coverage = validate_single_coverage(single_section)
    coverage.update(validate_mmg_coverage(mmg_section))

    max_solve_s: float | None = None
    max_wall_s: float | None = None
    max_gap_pct: float | None = None

    def _track(record: dict[str, Any]) -> None:
        nonlocal max_solve_s, max_wall_s, max_gap_pct
        solve_s = record.get("solve_time_s")
        if solve_s is not None and math.isfinite(float(solve_s)):
            max_solve_s = float(solve_s) if max_solve_s is None else max(max_solve_s, float(solve_s))
        wall_s = record.get("wall_time_s")
        if wall_s is not None and math.isfinite(float(wall_s)):
            max_wall_s = float(wall_s) if max_wall_s is None else max(max_wall_s, float(wall_s))
        gap = record.get("certified_nonlinear_gap_pct")
        if gap is not None and math.isfinite(float(gap)):
            max_gap_pct = float(gap) if max_gap_pct is None else max(max_gap_pct, float(gap))

    single_failures: list[dict[str, Any]] = []
    single_meeting = 0
    for scenario in single_section["scenarios"]:
        for record in scenario["solvers"]:
            _track(record)
        milp_records = [
            record
            for record in scenario["solvers"]
            if str(record.get("solver", "")).startswith("scipy_highs_milp")
        ]
        scenario_meets = bool(milp_records) and all(
            bool(record.get("meets_gate_target")) for record in milp_records
        )
        if scenario_meets:
            single_meeting += 1
        for record in milp_records:
            if not bool(record.get("meets_gate_target")):
                single_failures.append(
                    {
                        "scenario": str(scenario["scenario"]),
                        "mode": str(record.get("mode")),
                        "certification_status": record.get("certification_status"),
                        "certified_nonlinear_gap_pct": record.get("certified_nonlinear_gap_pct"),
                        "solve_time_s": record.get("solve_time_s"),
                        "wall_time_s": record.get("wall_time_s"),
                        "reason": _run_reason(record),
                    }
                )
    single_all_meet = bool(single_meeting == len(single_section["scenarios"]))

    instance_escalations: list[dict[str, Any]] = []
    strict_unsolved_runs: list[dict[str, Any]] = []
    instances_total = 0
    instances_meeting = 0
    for point in mmg_section["grid"]:
        for item in point["instance_results"]:
            instances_total += 1
            scheduled = [record for record in item["solvers"] if isinstance(record, dict)]
            if bool(any(record.get("meets_gate_target") for record in scheduled)):
                instances_meeting += 1
                continue
            instance_id = {
                "n_microgrids": int(point["n_microgrids"]),
                "horizon_hours": int(point["horizon_hours"]),
                "seed": int(item["seed"]),
            }
            instance_escalations.append(instance_id)
            for record in scheduled:
                if bool(record.get("meets_gate_target")):
                    continue
                strict_unsolved_runs.append(
                    {
                        **instance_id,
                        "solver": str(record.get("solver")),
                        "status": record.get("status"),
                        "certification_status": record.get("certification_status"),
                        "certified_nonlinear_gap_pct": record.get("certified_nonlinear_gap_pct"),
                        "solve_time_s": record.get("solve_time_s"),
                        "wall_time_s": record.get("wall_time_s"),
                        "reason": _run_reason(record),
                    }
                )

    failing_solver_runs: list[dict[str, Any]] = []
    for run in mmg_section["runs"]:
        _track(run)
        if bool(run.get("meets_gate_target")):
            continue
        failing_solver_runs.append(
            {
                "n_microgrids": int(run["n_microgrids"]),
                "horizon_hours": int(run["horizon_hours"]),
                "seed": int(run["seed"]),
                "solver": str(run["solver"]),
                "status": run.get("status"),
                "certification_status": run.get("certification_status"),
                "certified_nonlinear_gap_pct": run.get("certified_nonlinear_gap_pct"),
                "solve_time_s": run.get("solve_time_s"),
                "wall_time_s": run.get("wall_time_s"),
                "reason": _run_reason(run),
            }
        )

    failing_solver_runs.sort(
        key=lambda d: (d["n_microgrids"], d["horizon_hours"], d["seed"], d["solver"])
    )
    instance_escalations.sort(key=lambda d: (d["n_microgrids"], d["horizon_hours"], d["seed"]))
    strict_unsolved_runs.sort(
        key=lambda d: (d["n_microgrids"], d["horizon_hours"], d["seed"], d["solver"])
    )
    single_failures.sort(key=lambda d: (d["scenario"], d["mode"]))

    escalation_triggered = bool((not single_all_meet) or instance_escalations)
    outcome = "bottleneck_requires_exp005_preregistration" if escalation_triggered else "classically_solved"
    reason = (
        f"{single_meeting}/{len(single_section['scenarios'])} single-microgrid scenarios meet the "
        f"<= {GATE_TARGET_CERTIFIED_GAP_PCT:.2f}% certified gap target within "
        f"{GATE_TIME_LIMIT_S:.1f} s in both MILP modes; "
        f"{instances_meeting}/{instances_total} MMG-UC instances meet the target under at least one "
        f"scheduled solver; {len(instance_escalations)} MMG-UC instance(s) miss it under every "
        f"scheduled solver ({len(strict_unsolved_runs)} strict-unsolved run(s) recorded); "
        f"{len(failing_solver_runs)} failing solver run(s) recorded."
    )
    return {
        "gate_definition": GATE_DEFINITION,
        "criterion": {
            "target_certified_gap_pct": GATE_TARGET_CERTIFIED_GAP_PCT,
            "target_solve_time_s": GATE_TIME_LIMIT_S,
            "timer_allowance_s": 0.0,
            "gap_basis": "certified nonlinear gap: exact nonlinear incumbent cost vs. solver dual/best bound",
            "latency_basis": (
                "measured solver-call time <= 60.0 s with no grace period "
                "(build-inclusive wall time recorded separately)"
            ),
            "applies_to": "every scheduled solver run; single scenarios require both MILP modes",
        },
        "coverage": coverage,
        "single_scenarios_total": len(single_section["scenarios"]),
        "single_scenarios_meeting": single_meeting,
        "single_all_meet_target": single_all_meet,
        "single_failing_modes": single_failures,
        "mmg_instances_total": instances_total,
        "mmg_instances_meeting": instances_meeting,
        "mmg_instance_escalations": instance_escalations,
        "failing_solver_runs": failing_solver_runs,
        "strict_unsolved_runs": strict_unsolved_runs,
        "worst_case_solve_time_s": max_solve_s,
        "worst_case_wall_time_s": max_wall_s,
        "worst_case_certified_gap_pct": max_gap_pct,
        "escalation_triggered": escalation_triggered,
        "outcome": outcome,
        "reason": reason,
    }


def check_thread_environment() -> dict[str, str]:
    """Fail closed unless every BLAS/OpenMP pool is pinned to one thread.

    The module pins each variable to ``"1"`` at import time when it is unset, so an explicit
    non-single-threaded value means the caller overrode the protocol and the recorded timings
    would not be comparable to the pre-committed latency budget.
    """
    effective = {name: os.environ.get(name, "") for name in _THREAD_ENV_VARS}
    bad = {name: value for name, value in effective.items() if value != "1"}
    if bad:
        raise RuntimeError(
            "Single-thread BLAS/OpenMP environment required; found "
            f"{bad}. Re-run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1."
        )
    return effective


def run_benchmark() -> dict[str, Any]:
    """Execute the full frozen Tier-0 benchmark and return the canonical receipt payload."""
    t_total_wall0 = time.perf_counter()
    t_total_cpu0 = time.process_time()

    thread_env = check_thread_environment()
    data = load_verified_data()
    prov = collect_provenance()
    print(
        f"[microgrid Tier-0] starting run | git_commit={prov['git_commit']} | "
        f"dirty={prov['git_uncommitted_changes']} | data_sha256={MICROGRID_DATA_SHA256}",
        file=sys.stderr,
        flush=True,
    )

    single_section = run_single_microgrid(data)
    mmg_section = run_mmg_uc(data)
    gate = evaluate_gate(single_section, mmg_section)

    prov["load_average_at_end"] = _read_loadavg()
    prov["completed_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    total_wall = float(time.perf_counter() - t_total_wall0)
    total_cpu = float(time.process_time() - t_total_cpu0)

    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_id": BENCHMARK_ID,
        "stage": STAGE,
        "provenance": prov,
        "config": {
            "single": {
                "scenarios": [name for name, _ in single.SINGLE_SCENARIOS],
                "dp_steps": [int(n) for n in SINGLE_DP_STEPS],
                "pwl_segments": SINGLE_PWL_SEGMENTS,
                "pwl_max_error_usd_per_hour": single.pwl_max_error_usd_per_hour(
                    float(data["parameters"]["dg_a_usd_per_kw2"]),
                    float(data["parameters"]["min_dg_kw"]),
                    float(data["parameters"]["max_dg_kw"]),
                    SINGLE_PWL_SEGMENTS,
                ),
                "pwl_max_error_bound_usd": single.pwl_max_error_bound_usd(data, SINGLE_PWL_SEGMENTS),
                "milp_time_limit_s": SINGLE_MILP_TIME_LIMIT_S,
                "mip_rel_gap": SINGLE_MIP_REL_GAP,
                "milp_modes": list(SINGLE_MILP_MODES),
                "upstream_parity_atol": PARITY_ATOL,
                "solver_options": {"presolve": True, "threads": 1, "random_seed": 0},
            },
            "mmg": {
                "sweep_grid": [
                    {
                        "n_microgrids": int(m),
                        "horizon_hours": int(t),
                        "seeds": [int(s) for s in seeds],
                        "run_cpsat": bool(flag),
                    }
                    for m, t, seeds, flag in uc.MMG_UC_SWEEP_GRID
                ],
                "pwl_segments": MMG_PWL_SEGMENTS,
                "time_limit_s": MMG_TIME_LIMIT_S,
                "mip_rel_gap": MMG_MIP_REL_GAP,
                "highs_solver_options": {"presolve": True, "threads": 1, "random_seed": 0},
                "cpsat_solver_options": {
                    "num_search_workers": uc.CPSAT_NUM_SEARCH_WORKERS,
                    "random_seed": uc.CPSAT_RANDOM_SEED,
                    "relative_gap_limit": uc.CPSAT_RELATIVE_GAP_LIMIT,
                    "interleave_search": False,
                    "power_unit_kw": uc.CPSAT_POWER_UNIT_KW,
                    "objective_unit_usd": uc.CPSAT_OBJECTIVE_UNIT_USD,
                    "approved_cost_unit_usd": uc.CPSAT_APPROVED_COST_UNIT_USD,
                    "objective_unit_note": uc.CPSAT_OBJECTIVE_UNIT_NOTE,
                    "tariff_quantization": {
                        "at_objective_unit": uc.cpsat_tariff_quantization(
                            np.asarray(data["profiles"]["hourly_price_168h_usd_per_kwh"], dtype=np.float64),
                            unit_usd=uc.CPSAT_OBJECTIVE_UNIT_USD,
                        ),
                        "at_approved_cost_unit": uc.cpsat_tariff_quantization(
                            np.asarray(data["profiles"]["hourly_price_168h_usd_per_kwh"], dtype=np.float64),
                            unit_usd=uc.CPSAT_APPROVED_COST_UNIT_USD,
                        ),
                    },
                },
                "load_scale_range": list(uc.LOAD_SCALE_RANGE),
                "renewable_scale_range": list(uc.REN_SCALE_RANGE),
                "bess_kwh_range": list(uc.BESS_KWH_RANGE),
                "dg_min_kw_range": list(uc.DG_MIN_KW_RANGE),
                "dg_max_kw_range": list(uc.DG_MAX_KW_RANGE),
                "dg_startup_usd_range": list(uc.DG_STARTUP_USD_RANGE),
                "dg_shutdown_usd_range": list(uc.DG_SHUTDOWN_USD_RANGE),
                "dg_ramp_kw": uc.DG_RAMP_KW,
                "min_up_hours": uc.MIN_UP_HOURS,
                "min_down_hours": uc.MIN_DOWN_HOURS,
                "feeder_cap_load_frac": uc.FEEDER_CAP_LOAD_FRAC,
                "feeder_cap_offpeak_frac": uc.FEEDER_CAP_OFFPEAK_FRAC,
                "peak_hour_net_load_frac": uc.PEAK_HOUR_NET_LOAD_FRAC,
                "spinning_reserve_frac": uc.SPINNING_RESERVE_FRAC,
                "feed_in_tariff_ratio": uc.FEED_IN_TARIFF_RATIO,
                "tie_limit_kw": uc.TIE_LIMIT_KW,
                "base_mmg_seed": uc.BASE_MMG_SEED,
            },
            "gate": {
                "target_certified_gap_pct": GATE_TARGET_CERTIFIED_GAP_PCT,
                "target_solve_time_s": GATE_TIME_LIMIT_S,
                "timer_allowance_s": 0.0,
                "criterion": "uniform",
            },
            "thread_environment": thread_env,
        },
        "operational": {
            "marginal_cloud_cost_usd": 0.0,
            "total_wall_time_s": total_wall,
            "total_cpu_time_s": total_cpu,
            "single_wall_time_s": single_section["wall_time_s"],
            "single_cpu_time_s": single_section["cpu_time_s"],
            "mmg_uc_wall_time_s": mmg_section["wall_time_s"],
            "mmg_uc_cpu_time_s": mmg_section["cpu_time_s"],
        },
        "single_microgrid": single_section,
        "mmg_uc": mmg_section,
        "gate": gate,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _gate_flag_consistency(record: dict[str, Any]) -> bool:
    """True when a record's stored gate booleans equal the pre-committed criterion applied to it."""
    return _gate_targets(record) == {
        "gap_meets_target": bool(record.get("gap_meets_target")),
        "latency_meets_target": bool(record.get("latency_meets_target")),
        "meets_gate_target": bool(record.get("meets_gate_target")),
    }


def _require_consistent_certification(record: dict[str, Any], label: str) -> None:
    """Recompute the certified gap from the stored exact cost and bound and check the record.

    Enforces the fail-closed contract: an incumbent requires an exact nonlinear cost; a certified
    gap must equal ``100 * max(0, exact - bound) / |exact|`` for the recorded bound; a missing or
    above-incumbent bound must leave the gap (and therefore the gap criterion) unset; and a record
    without an incumbent carries no exact cost and no gap.
    """
    exact = record.get("exact_nonlinear_cost_usd")
    bound = record.get("mip_dual_bound_usd")
    gap = record.get("certified_nonlinear_gap_pct")
    status = str(record.get("certification_status", ""))
    has_incumbent = record.get("has_incumbent")
    _require(
        isinstance(has_incumbent, bool),
        f"{label}: has_incumbent must be a boolean, got {has_incumbent!r}",
    )
    if not has_incumbent:
        _require(
            status == "no_incumbent",
            f"{label}: has_incumbent is False but certification_status is {status!r}",
        )
        _require(exact is None, f"{label}: has_incumbent is False but exact_nonlinear_cost_usd is set")
        _require(gap is None, f"{label}: has_incumbent is False but a certified gap is recorded")
        _require(
            bool(record.get("gap_meets_target")) is False,
            f"{label}: has_incumbent is False but gap_meets_target is true",
        )
        return
    _require(
        isinstance(exact, (int, float))
        and not isinstance(exact, bool)
        and math.isfinite(float(exact)),
        f"{label}: has_incumbent is True but exact_nonlinear_cost_usd is missing or non-finite",
    )
    expected_gap, expected_status = certification_status_of(record)
    _require(
        status == expected_status,
        f"{label}: certification_status {status!r} != recomputed {expected_status!r}",
    )
    if expected_gap is None:
        _require(
            gap is None,
            f"{label}: certified gap must be null when the recomputed status is {expected_status!r}",
        )
        _require(
            bool(record.get("gap_meets_target")) is False,
            f"{label}: gap criterion must fail without a certified gap",
        )
        return
    _require(gap is not None, f"{label}: certified gap missing but recomputable")
    _require(
        math.isclose(float(gap), expected_gap, rel_tol=1e-9, abs_tol=1e-12),
        f"{label}: certified gap {gap!r} != recomputed {expected_gap!r} from exact cost and bound",
    )


_MMG_SUMMARY_MIRROR_FIELDS = (
    "solver",
    "status",
    "optimal",
    "has_incumbent",
    "exact_nonlinear_cost_usd",
    "certified_nonlinear_gap_pct",
    "solver_mip_gap_pct",
    "solve_time_s",
    "wall_time_s",
    "gap_meets_target",
    "latency_meets_target",
    "meets_gate_target",
)


def _require_summary_matches_run(summary: dict[str, Any], run: dict[str, Any], label: str) -> None:
    """Fail closed unless a grid summary record exactly mirrors its detailed solver run.

    The summary fields are what the pre-committed gate consumes, so a receipt that rewrites them
    (or the gate) while leaving ``mmg_uc.runs`` untouched must be rejected. In addition to the
    mirrored scalars, the summary gap is re-derived from the summary incumbent cost and the
    detailed run's own dual/best bound (CP-SAT ``best_bound_usd`` is mapped to
    ``mip_dual_bound_usd``), so a summary cannot claim a bound it does not have.
    """
    for field in _MMG_SUMMARY_MIRROR_FIELDS:
        _require(field in summary, f"{label}: summary is missing required field {field!r}")
        _require(field in run, f"{label}: matching detailed run is missing field {field!r}")
    _require(
        str(summary["solver"]) == str(run["solver"]),
        f"{label}: summary solver {summary['solver']!r} != detailed run solver {run['solver']!r}",
    )
    for field in _MMG_SUMMARY_MIRROR_FIELDS:
        _require(
            summary[field] == run[field],
            f"{label}: summary {field} {summary[field]!r} != detailed run {run[field]!r}",
        )
    expected_gap, expected_status = certification_status_of(run)
    _require(
        str(run.get("certification_status", "")) == expected_status,
        f"{label}: detailed run certification_status is inconsistent with its cost and bound",
    )
    summary_gap = summary["certified_nonlinear_gap_pct"]
    if expected_gap is None:
        _require(
            summary_gap is None,
            f"{label}: summary gap must be null when the detailed run has no certified gap",
        )
    else:
        _require(
            summary_gap is not None
            and math.isclose(float(summary_gap), expected_gap, rel_tol=1e-9, abs_tol=1e-12),
            f"{label}: summary gap {summary_gap!r} does not follow from the incumbent cost and "
            f"detailed run bound ({expected_gap!r})",
        )


def _validate_mmg_summary_crosscheck(
    mmg_section: dict[str, Any], runs_by_key: dict[tuple[int, int, int, str], dict[str, Any]]
) -> None:
    """Require every grid summary solver record to have exactly one matching detailed run."""
    seen: set[tuple[int, int, int, str]] = set()
    for point in mmg_section["grid"]:
        for item in point["instance_results"]:
            for record in item.get("solvers", []):
                _require(isinstance(record, dict), "mmg_uc summary solver record must be an object")
                solver = record.get("solver")
                _require(
                    isinstance(solver, str) and bool(solver),
                    f"mmg_uc summary solver identity must be a non-empty string, got {solver!r}",
                )
                key = (
                    int(point["n_microgrids"]),
                    int(point["horizon_hours"]),
                    int(item["seed"]),
                    solver,
                )
                label = f"mmg_uc summary solver {solver!r} M={key[0]} T={key[1]} seed={key[2]}"
                _require(key not in seen, f"{label}: duplicate summary solver record")
                seen.add(key)
                run = runs_by_key.get(key)
                _require(run is not None, f"{label}: no matching detailed mmg_uc.runs entry")
                _require_summary_matches_run(record, run, label)
    missing = sorted(set(runs_by_key) - seen)
    _require(
        not missing,
        f"mmg_uc.runs entries have no matching summary solver record: {missing}",
    )


def verify_receipt_object(existing: dict[str, Any]) -> None:
    """Validate receipt envelope, hashes, config constants, full coverage, and recompute the gate."""
    schema_version = existing.get("schema_version")
    _require(
        type(schema_version) is int and schema_version == SCHEMA_VERSION,
        f"Unsupported receipt schema_version: {schema_version!r}",
    )
    _require(
        existing.get("benchmark_id") == BENCHMARK_ID,
        f"Unexpected benchmark_id: {existing.get('benchmark_id')!r}",
    )
    _require(existing.get("stage") == STAGE, f"Unexpected stage: {existing.get('stage')!r}")

    config = existing.get("config")
    _require(isinstance(config, dict), "Missing or invalid config object in receipt")
    gate_cfg = config.get("gate")
    _require(isinstance(gate_cfg, dict), "Missing or invalid config.gate in receipt")
    _require(
        gate_cfg.get("target_certified_gap_pct") == GATE_TARGET_CERTIFIED_GAP_PCT,
        f"config.gate.target_certified_gap_pct mismatch: {gate_cfg.get('target_certified_gap_pct')!r}",
    )
    _require(
        gate_cfg.get("target_solve_time_s") == GATE_TIME_LIMIT_S,
        f"config.gate.target_solve_time_s mismatch: {gate_cfg.get('target_solve_time_s')!r}",
    )
    _require(
        gate_cfg.get("timer_allowance_s") == 0.0,
        f"config.gate.timer_allowance_s must be 0.0 (strict 60 s budget), "
        f"got {gate_cfg.get('timer_allowance_s')!r}",
    )
    _require(
        gate_cfg.get("criterion") == "uniform",
        f"config.gate.criterion mismatch: {gate_cfg.get('criterion')!r}",
    )
    single_cfg = config.get("single")
    _require(isinstance(single_cfg, dict), "Missing or invalid config.single in receipt")
    _require(
        single_cfg.get("dp_steps") == [int(n) for n in SINGLE_DP_STEPS],
        f"config.single.dp_steps mismatch: {single_cfg.get('dp_steps')!r}",
    )
    _require(
        single_cfg.get("pwl_segments") == SINGLE_PWL_SEGMENTS,
        f"config.single.pwl_segments mismatch: {single_cfg.get('pwl_segments')!r}",
    )
    _require(
        single_cfg.get("milp_time_limit_s") == SINGLE_MILP_TIME_LIMIT_S,
        f"config.single.milp_time_limit_s mismatch: {single_cfg.get('milp_time_limit_s')!r}",
    )
    _require(
        single_cfg.get("mip_rel_gap") == SINGLE_MIP_REL_GAP,
        f"config.single.mip_rel_gap mismatch: {single_cfg.get('mip_rel_gap')!r}",
    )
    _require(
        [str(mode) for mode in single_cfg.get("milp_modes", [])] == list(SINGLE_MILP_MODES),
        f"config.single.milp_modes mismatch: {single_cfg.get('milp_modes')!r}",
    )
    mmg_cfg = config.get("mmg")
    _require(isinstance(mmg_cfg, dict), "Missing or invalid config.mmg in receipt")
    _require(
        mmg_cfg.get("pwl_segments") == MMG_PWL_SEGMENTS,
        f"config.mmg.pwl_segments mismatch: {mmg_cfg.get('pwl_segments')!r}",
    )
    _require(
        mmg_cfg.get("time_limit_s") == MMG_TIME_LIMIT_S,
        f"config.mmg.time_limit_s mismatch: {mmg_cfg.get('time_limit_s')!r}",
    )
    _require(
        mmg_cfg.get("mip_rel_gap") == MMG_MIP_REL_GAP,
        f"config.mmg.mip_rel_gap mismatch: {mmg_cfg.get('mip_rel_gap')!r}",
    )
    _require(
        mmg_cfg.get("spinning_reserve_frac") == uc.SPINNING_RESERVE_FRAC,
        f"config.mmg.spinning_reserve_frac mismatch: {mmg_cfg.get('spinning_reserve_frac')!r}",
    )
    _require(
        mmg_cfg.get("feeder_cap_load_frac") == uc.FEEDER_CAP_LOAD_FRAC,
        f"config.mmg.feeder_cap_load_frac mismatch: {mmg_cfg.get('feeder_cap_load_frac')!r}",
    )
    _require(
        [float(v) for v in mmg_cfg.get("load_scale_range", [])] == list(uc.LOAD_SCALE_RANGE),
        f"config.mmg.load_scale_range mismatch: {mmg_cfg.get('load_scale_range')!r}",
    )
    _require(
        [float(v) for v in mmg_cfg.get("renewable_scale_range", [])] == list(uc.REN_SCALE_RANGE),
        f"config.mmg.renewable_scale_range mismatch: {mmg_cfg.get('renewable_scale_range')!r}",
    )
    _require(
        [float(v) for v in mmg_cfg.get("dg_max_kw_range", [])] == list(uc.DG_MAX_KW_RANGE),
        f"config.mmg.dg_max_kw_range mismatch: {mmg_cfg.get('dg_max_kw_range')!r}",
    )
    cpsat_cfg = mmg_cfg.get("cpsat_solver_options")
    _require(isinstance(cpsat_cfg, dict), "Missing or invalid config.mmg.cpsat_solver_options in receipt")
    _require(
        cpsat_cfg.get("num_search_workers") == uc.CPSAT_NUM_SEARCH_WORKERS,
        "config.mmg.cpsat_solver_options.num_search_workers mismatch: "
        f"{cpsat_cfg.get('num_search_workers')!r}",
    )
    _require(
        cpsat_cfg.get("random_seed") == uc.CPSAT_RANDOM_SEED,
        f"config.mmg.cpsat_solver_options.random_seed mismatch: {cpsat_cfg.get('random_seed')!r}",
    )
    _require(
        cpsat_cfg.get("power_unit_kw") == uc.CPSAT_POWER_UNIT_KW,
        f"config.mmg.cpsat_solver_options.power_unit_kw mismatch: {cpsat_cfg.get('power_unit_kw')!r}",
    )
    _require(
        cpsat_cfg.get("objective_unit_usd") == uc.CPSAT_OBJECTIVE_UNIT_USD,
        "config.mmg.cpsat_solver_options.objective_unit_usd mismatch: "
        f"{cpsat_cfg.get('objective_unit_usd')!r}",
    )
    _require(
        cpsat_cfg.get("approved_cost_unit_usd") == uc.CPSAT_APPROVED_COST_UNIT_USD,
        "config.mmg.cpsat_solver_options.approved_cost_unit_usd mismatch: "
        f"{cpsat_cfg.get('approved_cost_unit_usd')!r}",
    )
    _require(
        isinstance(cpsat_cfg.get("objective_unit_note"), str) and bool(cpsat_cfg["objective_unit_note"]),
        "config.mmg.cpsat_solver_options.objective_unit_note must document the solved cost unit",
    )
    _require(
        isinstance(cpsat_cfg.get("tariff_quantization"), dict),
        "config.mmg.cpsat_solver_options.tariff_quantization is missing",
    )
    _require(
        cpsat_cfg.get("relative_gap_limit") == uc.CPSAT_RELATIVE_GAP_LIMIT,
        "config.mmg.cpsat_solver_options.relative_gap_limit mismatch: "
        f"{cpsat_cfg.get('relative_gap_limit')!r}",
    )
    thread_cfg = config.get("thread_environment")
    _require(isinstance(thread_cfg, dict), "Missing or invalid config.thread_environment in receipt")
    for name in _THREAD_ENV_VARS:
        _require(
            thread_cfg.get(name) == "1",
            f"config.thread_environment[{name}] must be '1', got {thread_cfg.get(name)!r}",
        )

    prov = existing.get("provenance")
    _require(isinstance(prov, dict), "Missing or invalid provenance object in receipt")
    current_data_sha = sha256_file(DATA_PATH)
    _require(
        current_data_sha == MICROGRID_DATA_SHA256,
        f"Current microgrid_data.json hash {current_data_sha} != pinned {MICROGRID_DATA_SHA256}",
    )
    _require(
        prov.get("data_sha256") == MICROGRID_DATA_SHA256,
        f"Receipt data_sha256 mismatch: expected {MICROGRID_DATA_SHA256}, got {prov.get('data_sha256')!r}",
    )
    git_commit = prov.get("git_commit")
    _require(
        git_commit is None or (isinstance(git_commit, str) and bool(_GIT_SHA_RE.match(git_commit))),
        f"provenance.git_commit must be null or a 40-character lowercase hex SHA, got {git_commit!r}",
    )
    generated_at = prov.get("generated_at_utc")
    _require(
        isinstance(generated_at, str) and len(generated_at) == 20 and generated_at.endswith("Z"),
        f"provenance.generated_at_utc must be an RFC-3339 UTC timestamp, got {generated_at!r}",
    )
    for key in (
        "dataset_id",
        "python_version",
        "numpy_version",
        "scipy_version",
        "ortools_version",
        "platform",
    ):
        _require(
            isinstance(prov.get(key), str) and bool(prov.get(key)),
            f"provenance.{key} must be a non-empty string, got {prov.get(key)!r}",
        )
    source_hashes = prov.get("source_sha256")
    _require(isinstance(source_hashes, dict), "Missing or invalid provenance.source_sha256 in receipt")
    for name in SOURCE_FILES:
        _require(name in source_hashes, f"provenance.source_sha256 is missing {name}")
    for name, recorded in source_hashes.items():
        _require(name in SOURCE_FILES, f"provenance.source_sha256 contains unexpected file {name!r}")
        current = sha256_file(BENCH_DIR / name)
        _require(
            recorded == current,
            f"provenance.source_sha256[{name}] mismatch: receipt {recorded!r}, current {current}",
        )
    _require(
        prov.get("git_uncommitted_changes") is False,
        "Receipt provenance.git_uncommitted_changes must be False for a verified receipt",
    )

    operational = existing.get("operational")
    _require(isinstance(operational, dict), "Missing or invalid operational section")
    _require(
        operational.get("marginal_cloud_cost_usd") == 0.0,
        "operational.marginal_cloud_cost_usd must be 0.0, got "
        f"{operational.get('marginal_cloud_cost_usd')!r}",
    )
    for key in (
        "total_wall_time_s",
        "total_cpu_time_s",
        "single_wall_time_s",
        "single_cpu_time_s",
        "mmg_uc_wall_time_s",
        "mmg_uc_cpu_time_s",
    ):
        value = operational.get(key)
        _require(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)),
            f"operational.{key} must be a finite number, got {value!r}",
        )

    single_section = existing.get("single_microgrid")
    mmg_section = existing.get("mmg_uc")
    coverage = validate_single_coverage(single_section)
    coverage.update(validate_mmg_coverage(mmg_section))
    _require(
        coverage["single_scenarios"] == len(single.SINGLE_SCENARIOS),
        f"receipt covers {coverage['single_scenarios']} single-microgrid scenarios, "
        f"expected {len(single.SINGLE_SCENARIOS)}",
    )
    _require(
        coverage["mmg_cpsat_runs"] > 0,
        "receipt must contain CP-SAT runs: CP-SAT is configured on the M=1/4/8 T=24 grid rows",
    )

    for scenario in single_section["scenarios"]:
        milp_records = [
            record
            for record in scenario["solvers"]
            if str(record.get("solver", "")).startswith("scipy_highs_milp")
        ]
        expected = bool(
            len(milp_records) == len(SINGLE_MILP_MODES)
            and all(bool(record.get("meets_gate_target")) for record in milp_records)
        )
        _require(
            bool(scenario.get("meets_gate_target")) == expected,
            f"single_microgrid scenario {scenario.get('scenario')!r} meets_gate_target is inconsistent",
        )
        for record in milp_records:
            _require_consistent_certification(
                record,
                f"single_microgrid MILP record {scenario.get('scenario')!r} "
                f"{record.get('solver')!r}",
            )
            _require(
                _gate_flag_consistency(record),
                f"single_microgrid MILP record {record.get('solver')!r} gate flags do not follow "
                "the pre-committed criterion",
            )

    for point in mmg_section["grid"]:
        per_seed = [bool(item.get("instance_meets_target")) for item in point["instance_results"]]
        _require(
            bool(point.get("family_solved_all_seeds")) == bool(all(per_seed)),
            f"mmg_uc grid M={point.get('n_microgrids')} T={point.get('horizon_hours')} "
            "family_solved_all_seeds is inconsistent",
        )
        for item in point["instance_results"]:
            solvers = [record for record in item.get("solvers", []) if isinstance(record, dict)]
            _require(
                bool(item.get("instance_meets_target"))
                == bool(any(bool(record.get("meets_gate_target")) for record in solvers)),
                f"mmg_uc instance M={point.get('n_microgrids')} T={point.get('horizon_hours')} "
                f"seed={item.get('seed')} instance_meets_target is inconsistent",
            )
            for record in solvers:
                summary_has_incumbent = record.get("has_incumbent")
                _require(
                    isinstance(summary_has_incumbent, bool),
                    f"mmg_uc solver summary {record.get('solver')!r} has_incumbent must be a boolean, "
                    f"got {summary_has_incumbent!r}",
                )
                if summary_has_incumbent:
                    _require(
                        record.get("exact_nonlinear_cost_usd") is not None,
                        f"mmg_uc solver summary {record.get('solver')!r} has_incumbent is True but "
                        "exact_nonlinear_cost_usd is missing",
                    )
                else:
                    _require(
                        record.get("exact_nonlinear_cost_usd") is None
                        and record.get("certified_nonlinear_gap_pct") is None
                        and bool(record.get("gap_meets_target")) is False,
                        f"mmg_uc solver summary {record.get('solver')!r} has_incumbent is False but "
                        "incumbent/gap fields are set",
                    )
                _require(
                    _gate_flag_consistency(record),
                    f"mmg_uc solver summary {record.get('solver')!r} gate flags do not follow the "
                    "pre-committed criterion",
                )

    runs_by_key: dict[tuple[int, int, int, str], dict[str, Any]] = {}
    for run in mmg_section["runs"]:
        _require_consistent_certification(
            run,
            f"mmg_uc run {run.get('solver')!r} M={run.get('n_microgrids')} "
            f"T={run.get('horizon_hours')} seed={run.get('seed')}",
        )
        _require(
            _gate_flag_consistency(run),
            f"mmg_uc run {run.get('solver')!r} M={run.get('n_microgrids')} "
            f"T={run.get('horizon_hours')} seed={run.get('seed')} gate flags do not follow the "
            "pre-committed criterion",
        )
        key = (
            int(run["n_microgrids"]),
            int(run["horizon_hours"]),
            int(run["seed"]),
            str(run["solver"]),
        )
        _require(key not in runs_by_key, f"mmg_uc.runs contains a duplicate key: {key}")
        runs_by_key[key] = run
    _validate_mmg_summary_crosscheck(mmg_section, runs_by_key)

    recomputed = evaluate_gate(single_section, mmg_section)
    gate = existing.get("gate")
    _require(isinstance(gate, dict), "Missing or invalid gate section")
    for key in (
        "escalation_triggered",
        "outcome",
        "criterion",
        "reason",
        "coverage",
        "single_scenarios_total",
        "single_scenarios_meeting",
        "single_all_meet_target",
        "single_failing_modes",
        "mmg_instances_total",
        "mmg_instances_meeting",
        "mmg_instance_escalations",
        "failing_solver_runs",
        "strict_unsolved_runs",
        "worst_case_solve_time_s",
        "worst_case_wall_time_s",
        "worst_case_certified_gap_pct",
        "gate_definition",
    ):
        _require(
            gate.get(key) == recomputed[key],
            f"gate.{key} does not match the recomputed gate",
        )
    _require(
        bool(single_section.get("single_gate_meets_target")) == recomputed["single_all_meet_target"],
        "single_microgrid.single_gate_meets_target does not match recomputed gate",
    )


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
        "--verify-receipt",
        type=Path,
        default=None,
        help=(
            "Verify an existing results.json receipt against the current data/source hashes and "
            "recompute the Tier-0 gate (exit 0 valid, 1 mismatch, 2 input/usage/parse error)."
        ),
    )
    args = parser.parse_args(argv)

    if args.verify_receipt is not None:
        try:
            existing = read_bounded_regular_json(args.verify_receipt)
        except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(f"[microgrid Tier-0] ERROR ({type(exc).__name__}): {exc}", file=sys.stderr, flush=True)
            return 2
        try:
            verify_receipt_object(existing)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            print(f"[microgrid Tier-0] VERIFY MISMATCH: {exc}", file=sys.stderr, flush=True)
            return 1
        gate = existing["gate"]
        print(
            f"VERIFIED {args.verify_receipt} | outcome={gate['outcome']} | "
            f"escalation_triggered={gate['escalation_triggered']} | "
            f"git_commit={existing['provenance'].get('git_commit')} | data_sha256={MICROGRID_DATA_SHA256}"
        )
        return 0

    try:
        validate_output_path(args.output)
    except (ValueError, FileExistsError, PermissionError) as exc:
        parser.error(str(exc))

    payload = run_benchmark()
    encoded = render_results_json_bytes(payload)
    try:
        write_new_bytes(args.output, encoded)
    except (ValueError, FileExistsError, PermissionError, OSError) as exc:
        print(f"[microgrid Tier-0] ERROR ({type(exc).__name__}): {exc}", file=sys.stderr, flush=True)
        return 2

    digest = sha256_bytes(encoded)
    gate = payload["gate"]
    print(
        f"Wrote {args.output} (SHA-256: {digest}) | outcome={gate['outcome']} | "
        f"escalation_triggered={gate['escalation_triggered']} | "
        f"total_wall={payload['operational']['total_wall_time_s']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
