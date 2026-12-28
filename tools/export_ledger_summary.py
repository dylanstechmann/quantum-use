#!/usr/bin/env python3
"""Export a deterministic, fail-closed JSON summary of the experiment ledger.

This is a read-only, standard-library helper (unless ``--out`` is passed). It
validates the repository with ``tools/validate_experiments.py`` first and
refuses to emit a summary when any structural validation error is present.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tools.validate_experiments as ve  # noqa: E402


__all__ = (
    "MAX_FILE_BYTES",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "SummaryExportError",
    "build_summary",
    "main",
    "render_summary",
)

SCHEMA_ID = "quantum-use/ledger-summary/1"
SCHEMA_VERSION = 1
MAX_FILE_BYTES = 1_048_576
BASELINE_FILENAME = "scope-baseline.json"
CANDIDATES_FILENAME = "CANDIDATES.md"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_FULL_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


class SummaryExportError(RuntimeError):
    """Raised when an input or output path fails safety or schema checks."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _unwrap_inline_code(text: str) -> str:
    value = _normalize(text)
    if len(value) >= 2 and value.startswith("`") and value.endswith("`") and "`" not in value[1:-1]:
        return value[1:-1].strip()
    return value


def _read_regular_bytes(path: Path, label: str) -> bytes:
    try:
        lstat_info = path.lstat()
    except OSError as error:
        raise SummaryExportError(f"cannot inspect {label}: {error}") from error
    if stat.S_ISLNK(lstat_info.st_mode) or path.is_symlink():
        raise SummaryExportError(f"refusing symbolic link for {label}: {path}")
    if not stat.S_ISREG(lstat_info.st_mode):
        raise SummaryExportError(f"{label} must be a regular file: {path}")
    if lstat_info.st_size > MAX_FILE_BYTES:
        raise SummaryExportError(f"{label} exceeds {MAX_FILE_BYTES} bytes: {path}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except OSError as error:
        raise SummaryExportError(f"cannot open {label}: {error}") from error
    try:
        fstat_info = os.fstat(fd)
        if not stat.S_ISREG(fstat_info.st_mode):
            raise SummaryExportError(f"{label} must be a regular file: {path}")
        if fstat_info.st_size > MAX_FILE_BYTES:
            raise SummaryExportError(f"{label} exceeds {MAX_FILE_BYTES} bytes: {path}")
        chunks: list[bytes] = []
        remaining = MAX_FILE_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if len(data) > MAX_FILE_BYTES:
        raise SummaryExportError(f"{label} exceeds {MAX_FILE_BYTES} bytes: {path}")
    return data


def _loads_strict_json(text: str, label: str) -> Any:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SummaryExportError(f"{label}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    def reject_constant(token: str) -> Any:
        raise SummaryExportError(f"{label}: non-standard JSON constant {token!r}")

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError as error:
        raise SummaryExportError(f"{label}: invalid JSON ({error})") from error


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    inner = stripped[1:-1]
    cells: list[str] = []
    current: list[str] = []
    escaped = False
    for char in inner:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == "|":
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if escaped:
        current.append("\\")
    cells.append("".join(current).strip())
    return cells


def _is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def _parse_candidates(root: Path) -> list[dict[str, str]]:
    path = root / CANDIDATES_FILENAME
    try:
        path.lstat()
    except FileNotFoundError:
        return []
    raw = _read_regular_bytes(path, CANDIDATES_FILENAME)
    text = raw.decode("utf-8")
    lines = text.splitlines()
    for index, line in enumerate(lines[:-1]):
        headers = [_normalize(cell).lower() for cell in _split_table_row(line)]
        if not headers or "candidate" not in headers:
            continue
        separator = _split_table_row(lines[index + 1])
        if len(separator) != len(headers) or not _is_separator_row(separator):
            continue
        rows: list[dict[str, str]] = []
        for row_line in lines[index + 2 :]:
            cells = _split_table_row(row_line)
            if len(cells) != len(headers):
                break
            mapped = dict(zip(headers, cells))
            candidate = _unwrap_inline_code(mapped.get("candidate", ""))
            project = _unwrap_inline_code(mapped.get("project", ""))
            if candidate:
                rows.append({"candidate": candidate, "project": project})
        return rows
    raise SummaryExportError(f"{CANDIDATES_FILENAME}: no candidate table found")


def _summarize_scope_baseline(root: Path) -> dict[str, Any]:
    path = root / BASELINE_FILENAME
    try:
        path.lstat()
    except FileNotFoundError:
        return {"present": False}

    raw = _read_regular_bytes(path, BASELINE_FILENAME)
    data = _loads_strict_json(raw.decode("utf-8"), BASELINE_FILENAME)
    if not isinstance(data, dict):
        raise SummaryExportError(f"{BASELINE_FILENAME}: root JSON value must be an object")
    schema_version = data.get("schema_version")
    if type(schema_version) is not int or schema_version < 1:
        raise SummaryExportError(f"{BASELINE_FILENAME}: schema_version must be a positive integer")
    generated = data.get("generated_at_utc")
    if not isinstance(generated, str) or not generated.strip():
        raise SummaryExportError(f"{BASELINE_FILENAME}: generated_at_utc must be a non-empty string")
    head = data.get("head_commit_at_generation")
    if head is not None and (not isinstance(head, str) or not _FULL_SHA_RE.fullmatch(head)):
        raise SummaryExportError(f"{BASELINE_FILENAME}: head_commit_at_generation must be null or a full commit SHA")
    protected = data.get("protected_files")
    frozen = data.get("frozen_evidence")
    if not isinstance(protected, dict) or not protected:
        raise SummaryExportError(f"{BASELINE_FILENAME}: protected_files must be a non-empty object")
    if not isinstance(frozen, dict):
        raise SummaryExportError(f"{BASELINE_FILENAME}: frozen_evidence must be an object")
    for name, digest in protected.items():
        if not isinstance(name, str) or not name or not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise SummaryExportError(f"{BASELINE_FILENAME}: invalid protected_files entry {name!r}")
    for name, digest in frozen.items():
        if not isinstance(name, str) or not name or not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise SummaryExportError(f"{BASELINE_FILENAME}: invalid frozen_evidence entry {name!r}")

    return {
        "present": True,
        "sha256": _sha256_bytes(raw),
        "schema_version": schema_version,
        "generated_at_utc": generated,
        "head_commit_at_generation": head,
        "protected_file_count": len(protected),
        "frozen_evidence_count": len(frozen),
    }


def _field_token(report: ve.ExperimentReport, name: str) -> str:
    field = report.fields.get(name)
    return _unwrap_inline_code(field.value) if field is not None else ""


def build_summary(root: Path) -> tuple[dict[str, Any] | None, list[ve.ValidationIssue]]:
    """Validate ``root`` and build a deterministic ledger summary, or fail closed."""
    resolved_root = Path(root).resolve()
    issues = ve.validate_repository(resolved_root)
    if issues:
        return None, issues

    experiments_dir = resolved_root / "experiments"
    report_paths: list[Path] = []
    if experiments_dir.is_dir():
        report_paths = sorted(
            (path for path in experiments_dir.iterdir() if path.name.endswith(".md")),
            key=lambda path: path.name,
        )

    by_verdict = {token: 0 for token in ve.VERDICTS}
    by_execution = {token: 0 for token in ve.EXECUTION_TYPES}
    by_decision = {token: 0 for token in (*ve.DECISIONS, "unknown")}

    experiment_rows: list[dict[str, Any]] = []
    executed_count = 0
    planned_count = 0
    human_reviewed_count = 0
    unreviewed_count = 0

    for path in report_paths:
        relative = path.relative_to(resolved_root).as_posix()
        raw_bytes = _read_regular_bytes(path, relative)
        report, parse_issues = ve.parse_report(path, display_path=relative)
        if parse_issues:
            return None, parse_issues

        exp_id = _field_token(report, "ID")
        date_utc = _field_token(report, "Date (UTC)")
        project = _field_token(report, "Project")
        execution_type = _field_token(report, "Execution type")
        verdict = _field_token(report, "Verdict")
        decision_raw = _field_token(report, "Project decision").lower()
        decision = decision_raw if decision_raw in by_decision else "unknown"
        human_review = _field_token(report, "Human review")
        human_reviewed = human_review.lower() != "not reviewed"

        by_verdict[verdict] += 1
        by_execution[execution_type] += 1
        by_decision[decision] += 1
        if verdict == "planned":
            planned_count += 1
        else:
            executed_count += 1
        if human_reviewed:
            human_reviewed_count += 1
        else:
            unreviewed_count += 1

        experiment_rows.append(
            {
                "id": exp_id,
                "date_utc": date_utc,
                "project": project,
                "execution_type": execution_type,
                "verdict": verdict,
                "project_decision": decision,
                "human_review": human_review,
                "human_reviewed": human_reviewed,
                "report_path": relative,
                "report_sha256": _sha256_bytes(raw_bytes),
            }
        )

    experiment_rows.sort(key=lambda row: row["id"])
    candidates = _parse_candidates(resolved_root)
    scope_baseline = _summarize_scope_baseline(resolved_root)

    summary: dict[str, Any] = {
        "schema_id": SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "ledger_valid": True,
        "epistemic_boundaries": {
            "scientific_validity_established": False,
            "quantum_advantage_claimed": False,
            "human_review_verified_by_tool": False,
            "offline_structural_summary_only": True,
        },
        "counts": {
            "total_experiments": len(experiment_rows),
            "executed_experiments": executed_count,
            "planned_experiments": planned_count,
            "human_reviewed_experiments": human_reviewed_count,
            "unreviewed_experiments": unreviewed_count,
            "candidates": len(candidates),
            "by_verdict": by_verdict,
            "by_execution_type": by_execution,
            "by_decision": by_decision,
        },
        "experiments": experiment_rows,
        "candidates": candidates,
        "scope_baseline": scope_baseline,
    }
    return summary, []


def render_summary(summary: dict[str, Any]) -> str:
    return json.dumps(summary, indent=2, sort_keys=True) + "\n"


def _write_all(fd: int, data: bytes) -> None:
    offset = 0
    while offset < len(data):
        written = os.write(fd, data[offset:])
        if written <= 0:
            raise OSError("short write made no progress")
        offset += written


def _validate_existing_output(path: Path, *, force: bool) -> os.stat_result | None:
    if path.is_symlink():
        raise SummaryExportError(f"refusing to write to symbolic link: {path}")
    try:
        lstat_info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(lstat_info.st_mode):
        raise SummaryExportError(f"refusing to write to symbolic link: {path}")
    if not stat.S_ISREG(lstat_info.st_mode):
        raise SummaryExportError(f"output path is not a regular file: {path}")
    if not force:
        raise SummaryExportError(f"refusing to overwrite existing file without --force: {path}")
    return lstat_info


def _write_output(path: Path, payload: str, *, force: bool) -> None:
    if path.is_symlink():
        raise SummaryExportError(f"refusing to write to symbolic link: {path}")
    parent = path.parent
    if parent.is_symlink():
        raise SummaryExportError(f"refusing symbolic link parent directory: {parent}")
    if not parent.is_dir():
        raise SummaryExportError(f"output parent directory does not exist: {parent}")
    existing = _validate_existing_output(path, force=force)
    data = payload.encode("utf-8")

    if not force:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(path, flags, 0o644)
        except OSError as error:
            raise SummaryExportError(f"cannot write output file {path}: {error}") from error
        try:
            _write_all(fd, data)
        except BaseException:
            os.close(fd)
            fd = -1
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        finally:
            if fd >= 0:
                os.close(fd)
        return

    try:
        fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(parent))
    except OSError as error:
        raise SummaryExportError(f"cannot create temporary output file for {path}: {error}") from error
    temporary = Path(temporary_name)
    try:
        try:
            _write_all(fd, data)
        finally:
            os.close(fd)
            fd = -1
        if existing is not None:
            os.chmod(temporary, stat.S_IMODE(existing.st_mode))
        try:
            current = path.lstat()
        except FileNotFoundError:
            current = None
        if current is not None:
            if stat.S_ISLNK(current.st_mode) or path.is_symlink():
                raise SummaryExportError(f"refusing to write to symbolic link: {path}")
            if not stat.S_ISREG(current.st_mode):
                raise SummaryExportError(f"output path is not a regular file: {path}")
        os.replace(temporary, path)
        temporary = None
    except OSError as error:
        raise SummaryExportError(f"cannot write output file {path}: {error}") from error
    finally:
        if fd >= 0:
            os.close(fd)
        if temporary is not None:
            try:
                temporary.unlink()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="repository root to inspect (default: script's repository)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write canonical JSON summary to this path (never overwrites without --force)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="with --out: allow overwriting an existing regular file",
    )
    parser.add_argument(
        "--check",
        type=Path,
        default=None,
        help="verify that an existing JSON summary file matches the current ledger exactly",
    )
    arguments = parser.parse_args(argv)
    if arguments.check is not None and (arguments.out is not None or arguments.force):
        parser.error("--check cannot be combined with --out or --force")
    if arguments.force and arguments.out is None:
        parser.error("--force requires --out")

    try:
        summary, issues = build_summary(arguments.root)
        if issues:
            for issue in issues:
                print(str(issue), file=sys.stderr)
            return 1
        assert summary is not None
        payload = render_summary(summary)

        if arguments.check is not None:
            existing_bytes = _read_regular_bytes(arguments.check, str(arguments.check))
            existing_text = existing_bytes.decode("utf-8").replace("\r\n", "\n")
            if existing_text != payload:
                print(f"Ledger summary mismatch: {arguments.check} differs from current ledger", file=sys.stderr)
                return 1
            print(f"Ledger summary matches: {arguments.check}")
            return 0

        if arguments.out is not None:
            _write_output(arguments.out, payload, force=arguments.force)
            digest = _sha256_bytes(payload.encode("utf-8"))
            print(f"Wrote {arguments.out} (sha256 {digest})")
            return 0

        sys.stdout.write(payload)
        return 0
    except (SummaryExportError, OSError, UnicodeError) as error:
        print(f"Ledger summary export error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
