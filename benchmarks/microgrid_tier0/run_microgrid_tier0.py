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
):  # must precede NumPy/SciPy/OR-Tools imports
    os.environ.setdefault(_env, "1")

import argparse
import errno
import hashlib
import json
import platform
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
SCHEMA_VERSION = 1
BENCHMARK_ID = "MICROGRID-TIER0"
STAGE = "tier0_classical_milp_dp"
SINGLE_DP_STEPS = (50, 400)
SINGLE_PWL_SEGMENTS = 60
SINGLE_MILP_TIME_LIMIT_S = 30.0
MMG_PWL_SEGMENTS = 12
MMG_TIME_LIMIT_S = 60.0
MMG_MIP_REL_GAP = 1e-4
GATE_TARGET_MIP_REL_GAP_PCT = 0.50
GATE_TIME_LIMIT_S = 60.0
MAX_RECEIPT_BYTES = 64 * 1024 * 1024
PARITY_ATOL = 1e-9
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
GATE_DEFINITION = (
    "Escalation is triggered when either (a) a single-microgrid scenario fails to meet the "
    "<=0.50% certified MIP gap target in BOTH MILP modes (upstream_parity and "
    "engineering_standard): each scenario must meet the target in both modes, and escalation "
    "triggers if it fails either one; or (b) a coupled MMG-UC grid point is a robust failure, "
    "i.e. every preregistered seed of that grid point misses the <=0.50% gap target across "
    "every solver tested on that grid point (for CP-SAT rows both HiGHS and CP-SAT miss on "
    "every seed; for HiGHS-only rows HiGHS misses on every seed)."
)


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


def _milp_meets_target(record: dict[str, Any]) -> bool:
    """A MILP mode meets the gate when it is proven optimal or its certified gap is <= 0.50%."""
    if not isinstance(record, dict):
        return False
    gap = record.get("mip_rel_gap_pct")
    if bool(record.get("optimal")):
        return True
    return gap is not None and float(gap) <= GATE_TARGET_MIP_REL_GAP_PCT


def _standardize_dp_record(dpsol: dict[str, Any], with_soc: bool = True) -> dict[str, Any]:
    record: dict[str, Any] = {
        "solver": str(dpsol["solver"]),
        "n_steps": int(dpsol["n_steps"]),
        "status": "OPTIMAL",
        "optimal": True,
        "total_cost_usd": float(dpsol["total_cost_usd"]),
        "wall_time_s": float(dpsol["wall_time_s"]),
        "cpu_time_s": float(dpsol["cpu_time_s"]),
        "mip_rel_gap_pct": None,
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
    return {
        "solver": str(milsol["solver"]),
        "mode": str(milsol["mode"]),
        "status": int(milsol["status"]),
        "optimal": bool(int(milsol["status"]) == 0),
        "total_cost_usd": float(milsol["exact_nonlinear_cost_usd"]),
        "exact_nonlinear_cost_usd": float(milsol["exact_nonlinear_cost_usd"]),
        "milp_objective_usd": float(milsol["milp_objective_usd"]),
        "mip_dual_bound_usd": float(milsol["mip_dual_bound_usd"]),
        "pwl_approximation_gap_usd": float(milsol["pwl_approximation_gap_usd"]),
        "mip_rel_gap_pct": float(milsol["certified_nonlinear_rel_gap"] * 100.0),
        "max_constraint_violation": float(milsol["max_constraint_violation"]),
        "n_pwl_segments": int(milsol["n_pwl_segments"]),
        "wall_time_s": float(milsol["wall_time_s"]),
        "cpu_time_s": float(milsol["cpu_time_s"]),
    }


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

        milp_parity = single.solve_single_milp(
            data,
            fault_list,
            mode="upstream_parity",
            n_pwl_segments=SINGLE_PWL_SEGMENTS,
            time_limit_s=SINGLE_MILP_TIME_LIMIT_S,
        )
        milp_engineering = single.solve_single_milp(
            data,
            fault_list,
            mode="engineering_standard",
            n_pwl_segments=SINGLE_PWL_SEGMENTS,
            time_limit_s=SINGLE_MILP_TIME_LIMIT_S,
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
            _standardize_single_milp_record(milp_parity),
            _standardize_single_milp_record(milp_engineering),
        ]
        for record in solver_records:
            if record["solver"].startswith("scipy_highs_milp"):
                record["meets_gate_target"] = _milp_meets_target(record)

        scenario_meets = bool(
            solver_records[3]["meets_gate_target"] and solver_records[4]["meets_gate_target"]
        )
        scenarios.append(
            {
                "scenario": scenario,
                "fault_hours_1based": fault_list,
                "meets_gate_target": scenario_meets,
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
    record = {
        "solver": str(res["solver"]),
        "n_microgrids": int(res["n_microgrids"]),
        "horizon_hours": int(res["horizon_hours"]),
        "seed": int(res["seed"]),
        "status": int(res["status"]),
        "optimal": bool(res["optimal"]),
        "mip_rel_gap_pct": float(res["mip_rel_gap_pct"]),
        "exact_nonlinear_cost_usd": float(res["exact_nonlinear_cost_usd"]),
        "certified_nonlinear_gap_pct": float(res["certified_nonlinear_gap_pct"]),
        "milp_objective_usd": float(res["milp_objective_usd"]),
        "mip_dual_bound_usd": float(res["mip_dual_bound_usd"]),
        "max_constraint_violation": float(res["max_constraint_violation"]),
        "wall_time_s": float(res["wall_time_s"]),
        "cpu_time_s": float(res["cpu_time_s"]),
    }
    record["meets_gate_target"] = _milp_meets_target(record)
    return record


def _standardize_cpsat_record(res: dict[str, Any]) -> dict[str, Any]:
    record = {
        "solver": str(res["solver"]),
        "n_microgrids": int(res["n_microgrids"]),
        "horizon_hours": int(res["horizon_hours"]),
        "seed": int(res["seed"]),
        "status": str(res["status"]),
        "optimal": bool(res["optimal"]),
        "mip_rel_gap_pct": None if res["mip_rel_gap_pct"] is None else float(res["mip_rel_gap_pct"]),
        "exact_nonlinear_cost_usd": (
            None if res["exact_nonlinear_cost_usd"] is None else float(res["exact_nonlinear_cost_usd"])
        ),
        "scaled_objective_usd": (
            None if res["scaled_objective_usd"] is None else float(res["scaled_objective_usd"])
        ),
        "best_bound_usd": None if res["best_bound_usd"] is None else float(res["best_bound_usd"]),
        "max_constraint_violation": (
            None if res["max_constraint_violation"] is None else float(res["max_constraint_violation"])
        ),
        "wall_time_s": float(res["wall_time_s"]),
        "cpu_time_s": float(res["cpu_time_s"]),
    }
    for optional in ("num_branches", "num_conflicts"):
        if optional in res:
            record[optional] = int(res[optional])
    record["meets_gate_target"] = _milp_meets_target(record)
    return record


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
            highs = _standardize_highs_record(
                uc.solve_mmg_uc_highs(
                    inst,
                    time_limit_s=MMG_TIME_LIMIT_S,
                    mip_rel_gap=MMG_MIP_REL_GAP,
                    n_pwl_segments=MMG_PWL_SEGMENTS,
                )
            )
            solver_records = [highs]
            if run_cpsat:
                solver_records.append(
                    _standardize_cpsat_record(
                        uc.solve_mmg_uc_cpsat(
                            inst,
                            time_limit_s=MMG_TIME_LIMIT_S,
                            n_pwl_segments=MMG_PWL_SEGMENTS,
                        )
                    )
                )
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
                            "mip_rel_gap_pct": record["mip_rel_gap_pct"],
                            "exact_nonlinear_cost_usd": record["exact_nonlinear_cost_usd"],
                            "meets_gate_target": record["meets_gate_target"],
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
                "robust_failure": bool(
                    instance_results
                    and all(not item["instance_meets_target"] for item in instance_results)
                ),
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


def evaluate_gate(single_section: dict[str, Any], mmg_section: dict[str, Any]) -> dict[str, Any]:
    """Recompute the preregistered Tier-0 escalation gate from the embedded sections."""
    scenarios = single_section.get("scenarios", [])
    single_all_meet = bool(all(bool(s.get("meets_gate_target")) for s in scenarios))

    grid = mmg_section.get("grid", [])
    robust_failure_grid_points: list[dict[str, Any]] = []
    strict_unsolved_instances: list[dict[str, Any]] = []
    both_solvers_miss_instances: list[dict[str, Any]] = []

    for point in grid:
        if bool(point.get("robust_failure")):
            robust_failure_grid_points.append(
                {
                    "n_microgrids": int(point["n_microgrids"]),
                    "horizon_hours": int(point["horizon_hours"]),
                }
            )
        for item in point.get("instance_results", []):
            if item["instance_meets_target"]:
                continue
            strict_unsolved_instances.append(
                {
                    "n_microgrids": int(point["n_microgrids"]),
                    "horizon_hours": int(point["horizon_hours"]),
                    "seed": int(item["seed"]),
                }
            )
            if bool(point.get("run_cpsat")):
                by_solver = {record["solver"]: record for record in item.get("solvers", [])}
                highs = by_solver.get("scipy_highs_milp")
                cpsat = by_solver.get("ortools_cpsat")
                if (
                    highs is not None
                    and cpsat is not None
                    and not bool(highs["meets_gate_target"])
                    and not bool(cpsat["meets_gate_target"])
                ):
                    both_solvers_miss_instances.append(
                        {
                            "n_microgrids": int(point["n_microgrids"]),
                            "horizon_hours": int(point["horizon_hours"]),
                            "seed": int(item["seed"]),
                        }
                    )

    strict_unsolved_instances.sort(
        key=lambda d: (d["n_microgrids"], d["horizon_hours"], d["seed"])
    )
    both_solvers_miss_instances.sort(
        key=lambda d: (d["n_microgrids"], d["horizon_hours"], d["seed"])
    )
    robust_failure_grid_points.sort(key=lambda d: (d["n_microgrids"], d["horizon_hours"]))

    escalation_triggered = bool((not single_all_meet) or bool(robust_failure_grid_points))
    outcome = (
        "bottleneck_requires_exp005_preregistration" if escalation_triggered else "classically_solved"
    )
    single_met = sum(1 for s in scenarios if bool(s.get("meets_gate_target")))
    reason = (
        f"{single_met}/{len(scenarios)} single-microgrid scenarios meet the "
        f"<= {GATE_TARGET_MIP_REL_GAP_PCT:.2f}% gap target in both MILP modes; "
        f"{len(robust_failure_grid_points)} robust-failure MMG-UC grid point(s); "
        f"{len(strict_unsolved_instances)} strictly unsolved MMG-UC instance(s); "
        f"{len(both_solvers_miss_instances)} instance(s) where both HiGHS and CP-SAT miss."
    )
    return {
        "gate_definition": GATE_DEFINITION,
        "target_mip_rel_gap_pct": GATE_TARGET_MIP_REL_GAP_PCT,
        "target_time_limit_s": GATE_TIME_LIMIT_S,
        "single_all_meet_target": single_all_meet,
        "robust_failure_grid_points": robust_failure_grid_points,
        "strict_unsolved_instances": strict_unsolved_instances,
        "both_solvers_miss_instances": both_solvers_miss_instances,
        "escalation_triggered": escalation_triggered,
        "outcome": outcome,
        "reason": reason,
    }


def run_benchmark() -> dict[str, Any]:
    """Execute the full frozen Tier-0 benchmark and return the canonical receipt payload."""
    t_total_wall0 = time.perf_counter()
    t_total_cpu0 = time.process_time()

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
                "milp_time_limit_s": SINGLE_MILP_TIME_LIMIT_S,
                "milp_modes": ["upstream_parity", "engineering_standard"],
                "upstream_parity_atol": PARITY_ATOL,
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
                "feeder_cap_load_frac": uc.FEEDER_CAP_LOAD_FRAC,
                "spinning_reserve_frac": uc.SPINNING_RESERVE_FRAC,
                "feed_in_tariff_ratio": uc.FEED_IN_TARIFF_RATIO,
                "base_mmg_seed": uc.BASE_MMG_SEED,
            },
            "gate": {
                "target_mip_rel_gap_pct": GATE_TARGET_MIP_REL_GAP_PCT,
                "time_limit_s": GATE_TIME_LIMIT_S,
            },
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


def verify_receipt_object(existing: dict[str, Any]) -> None:
    """Validate receipt envelope, hashes, config constants, and recompute the Tier-0 gate."""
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
        gate_cfg.get("target_mip_rel_gap_pct") == GATE_TARGET_MIP_REL_GAP_PCT,
        f"config.gate.target_mip_rel_gap_pct mismatch: {gate_cfg.get('target_mip_rel_gap_pct')!r}",
    )
    _require(
        gate_cfg.get("time_limit_s") == GATE_TIME_LIMIT_S,
        f"config.gate.time_limit_s mismatch: {gate_cfg.get('time_limit_s')!r}",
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

    single_section = existing.get("single_microgrid")
    _require(isinstance(single_section, dict), "Missing or invalid single_microgrid section")
    _require(isinstance(single_section.get("scenarios"), list), "single_microgrid.scenarios must be a list")
    mmg_section = existing.get("mmg_uc")
    _require(isinstance(mmg_section, dict), "Missing or invalid mmg_uc section")
    _require(isinstance(mmg_section.get("grid"), list), "mmg_uc.grid must be a list")

    for scenario in single_section["scenarios"]:
        _require(isinstance(scenario, dict), "single_microgrid scenario entry must be an object")
        milp_records = [
            record
            for record in scenario.get("solvers", [])
            if str(record.get("solver", "")).startswith("scipy_highs_milp")
        ]
        expected = bool(len(milp_records) == 2 and all(_milp_meets_target(r) for r in milp_records))
        _require(
            bool(scenario.get("meets_gate_target")) == expected,
            f"single_microgrid scenario {scenario.get('scenario')!r} meets_gate_target is inconsistent",
        )
        for record in milp_records:
            _require(
                bool(record.get("meets_gate_target")) == _milp_meets_target(record),
                f"single_microgrid MILP record {record.get('solver')!r} meets_gate_target is inconsistent",
            )

    for point in mmg_section["grid"]:
        _require(isinstance(point, dict), "mmg_uc grid point must be an object")
        per_seed = [bool(item.get("instance_meets_target")) for item in point.get("instance_results", [])]
        _require(
            bool(point.get("family_solved_all_seeds")) == bool(all(per_seed)),
            f"mmg_uc grid M={point.get('n_microgrids')} T={point.get('horizon_hours')} "
            "family_solved_all_seeds is inconsistent",
        )
        _require(
            bool(point.get("robust_failure")) == bool(per_seed and all(not v for v in per_seed)),
            f"mmg_uc grid M={point.get('n_microgrids')} T={point.get('horizon_hours')} "
            "robust_failure is inconsistent",
        )
        for item in point.get("instance_results", []):
            solvers = item.get("solvers", [])
            _require(
                bool(item.get("instance_meets_target"))
                == bool(any(bool(r.get("meets_gate_target")) for r in solvers)),
                f"mmg_uc instance M={point.get('n_microgrids')} T={point.get('horizon_hours')} "
                f"seed={item.get('seed')} instance_meets_target is inconsistent",
            )
            for record in solvers:
                _require(
                    bool(record.get("meets_gate_target")) == _milp_meets_target(record),
                    f"mmg_uc solver record {record.get('solver')!r} meets_gate_target is inconsistent",
                )

    for run in mmg_section.get("runs", []):
        _require(isinstance(run, dict), "mmg_uc run entry must be an object")
        _require(
            bool(run.get("meets_gate_target")) == _milp_meets_target(run),
            f"mmg_uc run {run.get('solver')!r} M={run.get('n_microgrids')} "
            f"T={run.get('horizon_hours')} seed={run.get('seed')} meets_gate_target is inconsistent",
        )

    recomputed = evaluate_gate(single_section, mmg_section)
    gate = existing.get("gate")
    _require(isinstance(gate, dict), "Missing or invalid gate section")
    _require(
        bool(gate.get("escalation_triggered")) == recomputed["escalation_triggered"],
        "gate.escalation_triggered does not match recomputed gate",
    )
    _require(gate.get("outcome") == recomputed["outcome"], "gate.outcome does not match recomputed gate")
    _require(
        bool(gate.get("single_all_meet_target")) == recomputed["single_all_meet_target"],
        "gate.single_all_meet_target does not match recomputed gate",
    )
    _require(
        gate.get("strict_unsolved_instances") == recomputed["strict_unsolved_instances"],
        "gate.strict_unsolved_instances does not match recomputed gate",
    )
    _require(
        gate.get("robust_failure_grid_points") == recomputed["robust_failure_grid_points"],
        "gate.robust_failure_grid_points does not match recomputed gate",
    )
    _require(
        gate.get("both_solvers_miss_instances") == recomputed["both_solvers_miss_instances"],
        "gate.both_solvers_miss_instances does not match recomputed gate",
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
