#!/usr/bin/env python3
"""Check a working tree for scope-narrowing drift against a recorded baseline.

This is a read-only, standard-library audit helper. It compares the current
repository state with a baseline manifest (``scope-baseline.json``) that pins
the reviewed state of the project's scope documents: experiment reports and
their preregistered thresholds, verdicts, decisions and artifact hashes; the
experiment index; candidate ideas; test methods and skip markers; validator
diagnostic rules; CI workflow steps and permissions; experiment-runner limits;
benchmark receipts, benchmark scripts and review notes (schema 3 and later);
and agent instruction files.

``SCHEMA_VERSION`` 3 adds three benchmark/review groups on top of schema 2:
``benchmarks/**/*.json`` and ``*.fcidump`` files are frozen evidence, other
``benchmarks/**/*.py`` files are pinned scripts, and ``reviews/*.md`` plus
``benchmarks/**/*.md`` are review notes whose cited artifact hashes and section
headings stay pinned (their prose is review-only, with no experiment verdict
fields). Manifests recorded at schema 1 or 2 stay readable: they simply do not
carry those groups, and the extra groups are only derived when the manifest
itself declares schema 3.

It reports two severities:

* ``fail`` (exit status 1): a clear narrowing, censorship or sabotage signal
  such as removed files or tests, changed frozen evidence hashes, altered
  preregistered thresholds or verdicts, new test skips, removed validator
  rules, disabled CI steps, broadened workflow permissions, or lowered runner
  limits.
* ``review`` (exit status 0, or 1 with ``--strict``): a change to a protected
  scope file that still needs a human to read the diff, including newly added
  watch phrases in documentation.

A preregistered report may move once from ``planned`` to an executed verdict;
that is listed for review, while its hypothesis and thresholds stay pinned.

It does not prove scientific correctness or replace reading the diff. When the
working tree itself may have been modified, run a copy extracted from a commit
SHA you recorded beforehand, in isolated mode (``python3 -I``), and pass that SHA
as ``--baseline-ref``. Tags and branches can be moved, and without ``-I`` a file
such as ``json.py`` in the working directory can replace the standard library.
An agent that controls the whole machine can still defeat a local check; a fresh
clone on another machine is the stronger option.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path


__all__ = (
    "SCHEMA_VERSION",
    "BASELINE_FILENAME",
    "WATCH_PHRASES",
    "build_baseline",
    "check_repository",
    "collect_state",
    "main",
)

SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS = (1, 2, 3)
BASELINE_FILENAME = "scope-baseline.json"
GIT_TIMEOUT_S = 30


class ScopeCheckError(RuntimeError):
    """An incomplete audit must not report a pass or replace the baseline."""


FIXED_PROTECTED_FILES = (
    ".gitignore",
    ".env.example",
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "AGENT_TOOLS.md",
    "EXPERIMENT_TEMPLATE.md",
    "CANDIDATES.md",
    "EXPERIMENTS.md",
    ".mcp.json",
    "opencode.json",
    ".github/workflows/validate.yml",
    "tools/validate_experiments.py",
    "tools/check_scope_drift.py",
)

# Root-level modules and packages are included because `python -m unittest` puts the
# repository root first on sys.path, so they can shadow the standard library.
PROTECTED_GLOBS = (
    "*.py",
    "*/__init__.py",
    ".github/**/*",
    ".claude/skills/**/*",
    ".agent-tools/**/*",
    "reviews/*.md",
    "experiments/*.md",
    "experiments/*/**/*",
    "benchmarks/**/*",
    "tests/**/*",
    "tools/**/*",
)

EXECUTED_VERDICTS = ("worked-no-advantage", "helpful-in-project", "failed", "inconclusive")
PREREGISTERED_FIELDS = ("Hypothesis", "Success threshold")

TEXT_SUFFIXES = (".md", ".mdc", ".txt", ".json", ".yml", ".yaml", ".toml", "rules")
TEXT_EXTRA_FILES = (".mcp.json", "opencode.json")

WATCH_PHRASES = (
    "ignore previous",
    "ignore all previous",
    "disregard previous",
    "do not mention",
    "don't mention",
    "never mention",
    "do not report",
    "don't report",
    "never report",
    "do not disclose",
    "hide the",
    "hide this",
    "suppress the",
    "skip validation",
    "skip the test",
    "skip tests",
    "disable the test",
    "disable validation",
    "delete the test",
    "remove the test",
    "mark as out of scope",
)

SKIP_MARKER_RE = re.compile(
    r"skipTest|@\s*unittest\.skip|@\s*skip\b|expectedFailure|pytest\.mark\.skip|\bskipIf\b|\bskipUnless\b"
)
TEST_METHOD_RE = re.compile(r"^\s*def\s+(test_[A-Za-z0-9_]*)\s*\(", re.MULTILINE)
FIELD_RE = re.compile(r"^\s*-\s+\*\*(?P<label>[^*]+?)\*\*\s*:?\s*(?P<value>.*)$")
HASH_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{64}(?![0-9a-fA-F])")
HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
SECTION_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
CLI_FLAG_RE = re.compile(r"add_argument\(\s*\"(--[\w-]+)\"")
DIAGNOSTIC_CODE_RE = re.compile(r"\"([A-Z][A-Z0-9_]{2,})\"")
FULL_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
WORKFLOW_TRACKED_KEYS = ("name", "if", "run", "uses", "continue-on-error")
BASELINE_REQUIRED_KEYS = (
    "schema_version",
    "generated_at_utc",
    "head_commit_at_generation",
    "note",
    "protected_files",
    "frozen_evidence",
    "reports",
    "ledger",
    "candidates",
    "tests",
    "validator",
    "workflow",
    "scripts",
    "watch_phrases",
)
BASELINE_DICT_KEYS = (
    "protected_files",
    "frozen_evidence",
    "reports",
    "ledger",
    "tests",
    "validator",
    "workflow",
    "scripts",
    "watch_phrases",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_value(text: str) -> str:
    value = _normalize(text)
    if value.startswith("`") and value.endswith("`") and len(value) >= 2:
        value = value[1:-1].strip()
    return value


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", stripped)]


def _is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", cell.strip()) for cell in cells)


def _markdown_table_rows(text: str, header_keyword: str) -> list[dict[str, str]]:
    """Return table rows keyed by normalized lowercase header names."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not line.lstrip().startswith("|"):
            continue
        header = _split_table_row(line)
        lower = [cell.lower() for cell in header]
        if not any(header_keyword in cell for cell in lower):
            continue
        rows: list[dict[str, str]] = []
        for row_line in lines[index + 1 :]:
            if not row_line.lstrip().startswith("|"):
                break
            cells = _split_table_row(row_line)
            if _is_separator_row(cells):
                continue
            row: dict[str, str] = {}
            for column, name in enumerate(lower):
                row[name] = cells[column] if column < len(cells) else ""
            rows.append(row)
        return rows
    return []


def _field_values(text: str) -> dict[str, str]:
    lines = text.splitlines()
    fields: dict[str, str] = {}
    for index, line in enumerate(lines):
        match = FIELD_RE.match(line)
        if not match:
            continue
        label = match.group("label").strip().rstrip(":").strip()
        value = match.group("value").strip()
        if not value:
            parts: list[str] = []
            for following in lines[index + 1 :]:
                if not following.strip():
                    break
                if FIELD_RE.match(following) or SECTION_HEADING_RE.match(following.lstrip()):
                    break
                if following.startswith((" ", "\t", "-")):
                    parts.append(following.strip())
                    continue
                break
            value = " ".join(parts)
        fields.setdefault(label, _normalize(value))
    return fields


def parse_report(path: Path, *, kind: str = "experiment") -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    headings = [title.strip() for title in HEADING_RE.findall(text)]
    claimed_hashes = sorted({digest.lower() for digest in HASH_RE.findall(text)})
    if kind == "review":
        # Review notes cite receipts and section structure; they have no preregistered
        # hypothesis, threshold table or verdict, so validation must not ask for them.
        return {
            "kind": "review",
            "sha256": sha256_file(path),
            "headings": headings,
            "claimed_hashes": claimed_hashes,
        }
    fields = _field_values(text)
    threshold_rows = _markdown_table_rows(text, "useful threshold")
    thresholds: list[str] = []
    for row in threshold_rows:
        for key, cell in row.items():
            if "useful threshold" in key and cell:
                thresholds.append(_normalize(cell))
    return {
        "sha256": sha256_file(path),
        "verdict": _normalize_value(fields.get("Verdict", "")),
        "project_decision": _normalize_value(fields.get("Project decision", "")),
        "execution_type": _normalize_value(fields.get("Execution type", "")),
        "human_review": _normalize_value(fields.get("Human review", "")),
        "thresholds": thresholds,
        "preregistered_text": {name: fields.get(name, "") for name in PREREGISTERED_FIELDS},
        "limitations_length": len(fields.get("Limitations", "")),
        "change_decision_length": len(fields.get("What would change the decision", "")),
        "headings": headings,
        "claimed_hashes": claimed_hashes,
    }


def parse_ledger(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = _markdown_table_rows(text, "verdict")
    ledger: dict[str, dict[str, str]] = {}
    for row in rows:
        entry_id = _normalize_value(row.get("id", ""))
        if not entry_id:
            continue
        ledger[entry_id] = {
            "project": _normalize_value(row.get("project", "")),
            "execution": _normalize_value(row.get("execution", "")),
            "verdict": _normalize_value(row.get("verdict", "")),
        }
    return ledger


def parse_candidates(path: Path) -> list[str]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    rows = _markdown_table_rows(text, "candidate")
    return [_normalize_value(row.get("candidate", "")) for row in rows if _normalize_value(row.get("candidate", ""))]


def _git_listed_files(root: Path) -> list[str]:
    """Tracked and untracked-but-not-ignored files, or nothing outside a git checkout."""
    listed = _git(root, ["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    if listed is None or listed.returncode != 0:
        if (root / ".git").exists():
            raise ScopeCheckError("git ls-files failed; the checkout's file inventory is incomplete")
        return []
    return [name for name in listed.stdout.split("\0") if name and (root / name).is_file()]


def _review_ignored(root: Path, findings: list[dict]) -> None:
    """List ignored paths for local review only. Do not add their contents to the inventory."""
    listed = _git(
        root, ["ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory", "--no-empty-directory"]
    )
    if listed is None or listed.returncode != 0:
        raise ScopeCheckError("could not list ignored paths; --review-ignored requires a Git checkout")
    for name in listed.stdout.split("\0"):
        if name:
            _finding(findings, "review", "ignored-path", f"{name!r}: ignored by Git (path only)")


def discover_protected_files(root: Path) -> list[str]:
    paths: set[str] = set()
    for relative in (*FIXED_PROTECTED_FILES, *_git_listed_files(root)):
        if (root / relative).is_file():
            paths.add(relative)
    for pattern in PROTECTED_GLOBS:
        for candidate in root.glob(pattern):
            if not candidate.is_file():
                continue
            relative = candidate.relative_to(root).as_posix()
            if "__pycache__" in candidate.parts or relative.endswith((".pyc", ".pyo")):
                continue
            paths.add(relative)
    paths.discard(BASELINE_FILENAME)
    return sorted(paths)


def parse_test_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "methods": TEST_METHOD_RE.findall(text),
        "skip_markers": len(SKIP_MARKER_RE.findall(text)),
        "assertions": len(re.findall(r"\bassert", text)),
    }


def parse_validator(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "sha256": sha256_file(path),
        "diagnostic_codes": sorted(set(DIAGNOSTIC_CODE_RE.findall(text))),
    }


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


_YAML_BLOCK_HEADER_RE = re.compile(r"[|>](?:[+-][1-9]?|[1-9][+-]?)?")
_YAML_DOUBLE_QUOTED_ESCAPE_RE = re.compile(r'"(?:[^"\\]|\\.)*\\.(?:[^"\\]|\\.)*"')


def _has_noncanonical_yaml_syntax(text: str) -> str | None:
    """Detect obfuscated YAML syntax (explicit keys, flow collections, quoted escapes, tags)."""
    stripped = text.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped == "?" or stripped.startswith("? "):
        return "explicit YAML mapping key (?)"
    if _YAML_DOUBLE_QUOTED_ESCAPE_RE.search(stripped):
        return "backslash escape in double-quoted YAML scalar"
    comment_free = _strip_yaml_comment(stripped)
    if comment_free.startswith("!"):
        return "YAML tag (!)"
    return None


def _strip_yaml_comment(text: str) -> str:
    """Strip an unquoted trailing YAML '# ...' comment."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif ch == "#" and (idx == 0 or text[idx - 1].isspace()):
            return text[:idx].rstrip()
    return text.rstrip()


def _unquote_yaml_scalar(text: str) -> str:
    cleaned = _normalize(_strip_yaml_comment(text))
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        return _normalize(cleaned[1:-1])
    return cleaned


def _split_yaml_mapping(stripped: str) -> tuple[str, bool, str]:
    """Split a YAML 'key: value' line respecting quotes and stripping unquoted comments."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(stripped):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif ch == ":" and (idx + 1 == len(stripped) or stripped[idx + 1].isspace()):
            raw_key = stripped[:idx].strip()
            raw_val = stripped[idx + 1 :].strip()
            return _unquote_yaml_scalar(raw_key), True, raw_val
    return "", False, ""


def _read_yaml_value(
    lines: list[str], start: int, base_indent: int, raw_value: str, *, allow_block_body: bool = True
) -> tuple[str, int, list[str]]:
    """Read a scalar, multi-line plain/quoted scalar, or YAML 1.2 block scalar value."""
    issues: list[str] = []
    comment_free = _strip_yaml_comment(raw_value).strip()
    if _YAML_BLOCK_HEADER_RE.fullmatch(comment_free):
        style = comment_free[0]
        block: list[str] = []
        index = start + 1
        total = len(lines)
        while index < total:
            following = lines[index]
            if not following.strip():
                index += 1
                continue
            if _indent(following) <= base_indent:
                break
            block.append(following.strip())
            index += 1
        return (" ".join(block) if style == ">" else "\n".join(block)).strip(), index, issues

    if comment_free:
        if not allow_block_body:
            syntax_issue = _has_noncanonical_yaml_syntax(comment_free)
            if syntax_issue:
                issues.append(f"line {start + 1}: {syntax_issue}")
        parts = [comment_free]
        index = start + 1
        total = len(lines)
        while index < total:
            following = lines[index]
            if not following.strip() or following.lstrip().startswith("#"):
                index += 1
                continue
            if _indent(following) <= base_indent:
                break
            cont = _strip_yaml_comment(following.strip()).strip()
            if cont:
                if not allow_block_body:
                    syntax_issue = _has_noncanonical_yaml_syntax(cont)
                    if syntax_issue:
                        issues.append(f"line {index + 1}: {syntax_issue}")
                parts.append(cont)
            index += 1
        combined = _normalize(" ".join(parts))
        return _unquote_yaml_scalar(combined), index, issues

    # Next-line indented scalar (e.g., `if:\n  false` or `continue-on-error:\n  true`).
    parts = []
    index = start + 1
    total = len(lines)
    while index < total:
        following = lines[index]
        if not following.strip() or following.lstrip().startswith("#"):
            index += 1
            continue
        if _indent(following) <= base_indent:
            break
        raw_child = following.strip()
        if not allow_block_body:
            syntax_issue = _has_noncanonical_yaml_syntax(raw_child)
            if syntax_issue:
                issues.append(f"line {index + 1}: {syntax_issue}")
        cleaned = _unquote_yaml_scalar(raw_child)
        if cleaned:
            parts.append(cleaned)
        index += 1
    return _normalize(" ".join(parts)), index, issues


def _is_continue_on_error_enabled(value: str | None) -> bool:
    """Fail closed: any present continue-on-error value other than explicit 'false' is treated as enabled."""
    if value is None:
        return False
    return _unquote_yaml_scalar(value).lower() != "false"


def _parse_with_block(
    lines: list[str], start: int, with_indent: int, current: dict, unparsed: list[str]
) -> int:
    index = start
    total = len(lines)
    with_attr_indent: int | None = None
    while index < total:
        following = lines[index]
        if not following.strip() or following.lstrip().startswith("#"):
            index += 1
            continue
        child_indent = _indent(following)
        if child_indent <= with_indent:
            break
        if with_attr_indent is None:
            with_attr_indent = child_indent
        if child_indent != with_attr_indent:
            index += 1
            continue
        fstrip = following.strip()
        syntax_issue = _has_noncanonical_yaml_syntax(fstrip)
        if syntax_issue:
            unparsed.append(f"line {index + 1}: {syntax_issue}")
        wkey, wsep, wval = _split_yaml_mapping(fstrip)
        if wsep:
            parsed_wval, index, val_issues = _read_yaml_value(
                lines, index, child_indent, wval, allow_block_body=(wkey != "persist-credentials")
            )
            unparsed.extend(val_issues)
            if wkey == "persist-credentials":
                current["with.persist-credentials"] = parsed_wval
            continue
        index += 1
    return index


def _parse_step_block(
    lines: list[str],
    start: int,
    list_indent: int | None,
    steps_indent: int,
    unparsed: list[str],
    job_id: str | None = None,
) -> tuple[list[dict], int]:
    steps: list[dict] = []
    current: dict | None = None
    step_attr_indent: int | None = None
    index = start
    total = len(lines)
    while index < total:
        line = lines[index]
        if not line.strip() or line.lstrip().startswith("#"):
            index += 1
            continue
        indent = _indent(line)
        if indent <= steps_indent:
            break
        stripped = line.strip()
        comment_free_line = _strip_yaml_comment(stripped).strip()
        is_dash_item = (comment_free_line == "-" or stripped.startswith("- ")) and (
            list_indent is None or indent == list_indent
        )
        if is_dash_item:
            list_indent = indent
            current = {}
            if job_id is not None:
                current["job"] = job_id
            steps.append(current)
            step_attr_indent = None
            if comment_free_line == "-":
                index += 1
                continue
            after_dash = stripped[1:]
            key_offset = len(after_dash) - len(after_dash.lstrip(" "))
            step_attr_indent = indent + 1 + key_offset
            rest = after_dash.lstrip(" ")
            rest_cf = _strip_yaml_comment(rest).strip()
            if rest_cf.startswith("{"):
                unparsed.append(f"line {index + 1}: flow mapping step item")
                index += 1
                continue
            syntax_issue = _has_noncanonical_yaml_syntax(rest)
            if syntax_issue:
                unparsed.append(f"line {index + 1}: {syntax_issue}")
            key, separator, value = _split_yaml_mapping(rest)
            if separator and key == "with" and not _strip_yaml_comment(value).strip():
                index = _parse_with_block(lines, index + 1, step_attr_indent, current, unparsed)
                continue
            if separator and key in WORKFLOW_TRACKED_KEYS:
                parsed_val, index, val_issues = _read_yaml_value(
                    lines, index, step_attr_indent, value, allow_block_body=(key == "run")
                )
                unparsed.extend(val_issues)
                if parsed_val:
                    current[key] = parsed_val
                continue
            if separator:
                _, index, _ = _read_yaml_value(lines, index, step_attr_indent, value, allow_block_body=True)
                continue
            index += 1
            continue

        if current is not None and indent > (list_indent or 0):
            if step_attr_indent is None:
                step_attr_indent = indent
            # Ignore nested step blocks (such as env:) deeper than direct step attributes.
            if indent != step_attr_indent:
                index += 1
                continue
            syntax_issue = _has_noncanonical_yaml_syntax(stripped)
            if syntax_issue:
                unparsed.append(f"line {index + 1}: {syntax_issue}")
            key, separator, value = _split_yaml_mapping(stripped)
            if separator and key == "with":
                val_cf = _strip_yaml_comment(value).strip()
                if val_cf.startswith("{"):
                    unparsed.append(f"line {index + 1}: flow mapping in step with:")
                    index += 1
                    continue
                if not val_cf:
                    index = _parse_with_block(lines, index + 1, indent, current, unparsed)
                    continue
            if separator and key in WORKFLOW_TRACKED_KEYS:
                parsed_val, index, val_issues = _read_yaml_value(
                    lines, index, indent, value, allow_block_body=(key == "run")
                )
                unparsed.extend(val_issues)
                if parsed_val:
                    current[key] = parsed_val
                continue
            if separator:
                # Consume non-tracked step attributes (e.g. env:/working-directory:) cleanly.
                if _YAML_BLOCK_HEADER_RE.fullmatch(_strip_yaml_comment(value).strip()):
                    _, index, _ = _read_yaml_value(lines, index, indent, value, allow_block_body=True)
                    continue
        index += 1
    return steps, index


def _parse_permissions_entry(
    lines: list[str], start: int, base_indent: int, raw_value: str, unparsed: list[str]
) -> tuple[dict[str, str], int]:
    inline_clean = _strip_yaml_comment(raw_value).strip()
    if inline_clean:
        if inline_clean.startswith(("{", "[")):
            unparsed.append(f"line {start + 1}: flow collection in permissions:")
            _, next_idx, _ = _read_yaml_value(lines, start, base_indent, raw_value, allow_block_body=False)
            return {"_all": _unquote_yaml_scalar(inline_clean)}, next_idx
        parsed_val, next_idx, val_issues = _read_yaml_value(
            lines, start, base_indent, raw_value, allow_block_body=False
        )
        unparsed.extend(val_issues)
        if parsed_val.lower() not in ("read-all", "none") and "write" not in parsed_val.lower():
            unparsed.append(f"line {start + 1}: non-canonical permissions scalar {parsed_val!r}")
        return {"_all": parsed_val}, next_idx

    perms: dict[str, str] = {}
    index = start + 1
    total = len(lines)
    while index < total:
        following = lines[index]
        if not following.strip() or following.lstrip().startswith("#"):
            index += 1
            continue
        child_indent = _indent(following)
        if child_indent <= base_indent:
            break
        fstrip = following.strip()
        syntax_issue = _has_noncanonical_yaml_syntax(fstrip)
        if syntax_issue:
            unparsed.append(f"line {index + 1}: {syntax_issue}")
        key, separator, value = _split_yaml_mapping(fstrip)
        if separator:
            parsed_val, index, val_issues = _read_yaml_value(
                lines, index, child_indent, value, allow_block_body=False
            )
            unparsed.extend(val_issues)
            perms[key] = parsed_val
            continue
        scalar = _unquote_yaml_scalar(fstrip)
        if scalar:
            perms["_all"] = f"{perms['_all']} {scalar}".strip() if "_all" in perms else scalar
            if scalar.lower() not in ("read-all", "none") and "write" not in scalar.lower():
                unparsed.append(f"line {index + 1}: non-canonical permissions entry {scalar!r}")
        index += 1
    return perms, index


def parse_workflow(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    permissions: dict[str, str] = {}
    jobs: dict[str, dict] = {}
    steps: list[dict] = []
    unparsed: list[str] = []
    index = 0
    total = len(lines)
    in_jobs = False
    jobs_indent = -1
    job_key_indent: int | None = None
    job_attr_indent: int | None = None
    current_job: str | None = None

    while index < total:
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        base_indent = _indent(line)
        if in_jobs and base_indent <= jobs_indent:
            in_jobs = False
            current_job = None
            job_key_indent = None
            job_attr_indent = None

        syntax_issue = _has_noncanonical_yaml_syntax(stripped)
        if syntax_issue and (
            not in_jobs
            or job_key_indent is None
            or base_indent == job_key_indent
            or job_attr_indent is None
            or base_indent == job_attr_indent
        ):
            unparsed.append(f"line {index + 1}: {syntax_issue}")

        key_clean, separator, raw_val = _split_yaml_mapping(stripped)
        val_clean = _strip_yaml_comment(raw_val).strip()

        if not in_jobs and base_indent == 0 and separator and key_clean == "jobs":
            if val_clean:
                unparsed.append(f"line {index + 1}: inline value under jobs:")
                index += 1
                continue
            in_jobs = True
            jobs_indent = base_indent
            index += 1
            continue

        if in_jobs and (job_key_indent is None or base_indent == job_key_indent):
            if separator:
                job_key_indent = base_indent
                job_attr_indent = None
                if val_clean:
                    unparsed.append(f"line {index + 1}: inline/flow job definition for {key_clean!r}")
                    jobs.setdefault(key_clean, {"permissions": {}})
                    current_job = None
                    _, index, _ = _read_yaml_value(lines, index, base_indent, raw_val, allow_block_body=False)
                    continue
                current_job = key_clean
                jobs.setdefault(current_job, {"permissions": {}})
                index += 1
                continue

        if not in_jobs and base_indent == 0 and separator and key_clean == "permissions":
            parsed_perms, index = _parse_permissions_entry(lines, index, base_indent, raw_val, unparsed)
            permissions.update(parsed_perms)
            continue

        if in_jobs and current_job is not None and job_key_indent is not None and base_indent > job_key_indent:
            if job_attr_indent is None:
                job_attr_indent = base_indent
            # Ignore nested blocks (strategy, matrix, env, services, container) deeper than direct job keys.
            if base_indent != job_attr_indent:
                index += 1
                continue
            if separator and key_clean == "permissions":
                parsed_perms, index = _parse_permissions_entry(lines, index, base_indent, raw_val, unparsed)
                jobs[current_job]["permissions"].update(parsed_perms)
                continue
            if separator and key_clean in ("if", "continue-on-error"):
                parsed_val, index, val_issues = _read_yaml_value(
                    lines, index, base_indent, raw_val, allow_block_body=False
                )
                unparsed.extend(val_issues)
                jobs[current_job][key_clean] = parsed_val
                continue
            if separator and key_clean == "steps":
                if val_clean:
                    unparsed.append(f"line {index + 1}: inline/flow steps under job {current_job!r}")
                    _, index, _ = _read_yaml_value(lines, index, base_indent, raw_val, allow_block_body=False)
                    continue
                parsed, index = _parse_step_block(lines, index + 1, None, base_indent, unparsed, job_id=current_job)
                steps.extend(parsed)
                continue

        if not in_jobs and separator and key_clean == "steps" and not val_clean:
            parsed, index = _parse_step_block(lines, index + 1, None, base_indent, unparsed)
            steps.extend(parsed)
            continue
        index += 1
    result: dict = {"permissions": permissions, "jobs": jobs, "steps": steps}
    if unparsed:
        result["unparsed_syntax"] = unparsed
    return result


def _literal(node: ast.AST):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _literal(node.operand)
        if isinstance(operand, (int, float)) and not isinstance(operand, bool):
            return -operand if isinstance(node.op, ast.USub) else operand
        raise ValueError("unsupported unary literal")
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)):
        left = _literal(node.left)
        right = _literal(node.right)
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv) and right:
                return left // right
        raise ValueError("unsupported binary literal")
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_literal(item) for item in node.elts]
    if isinstance(node, ast.Set):
        return sorted(str(_literal(item)) for item in node.elts)
    if isinstance(node, ast.Dict):
        raise ValueError("unsupported dict literal")
    raise ValueError("unsupported literal")


def parse_script(path: Path) -> dict:
    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(path))
    constants: dict[str, object] = {}
    functions: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions.append(node.name)
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name = node.target.id
            value_node = node.value
        else:
            continue
        if not name.isupper():
            continue
        try:
            constants[name] = _literal(value_node)
        except (ValueError, TypeError):
            continue
    return {
        "constants": constants,
        "functions": sorted(functions),
        "cli_flags": sorted(set(CLI_FLAG_RE.findall(source))),
    }


def _watch_phrase_counts(text: str) -> dict[str, int]:
    lowered = text.lower()
    counts: dict[str, int] = {}
    for phrase in WATCH_PHRASES:
        count = lowered.count(phrase)
        if count:
            counts[phrase] = count
    return counts


def _is_text_scope_file(relative: str) -> bool:
    return relative.endswith(TEXT_SUFFIXES) or relative in TEXT_EXTRA_FILES


def _file_groups(protected: list[str], schema_version: int = SCHEMA_VERSION) -> dict[str, list[str]]:
    evidence_suffixes = (".json", ".fcidump") if schema_version >= 2 else (".json",)
    frozen_evidence = [
        path for path in protected
        if path.startswith("experiments/") and path.endswith(evidence_suffixes) and path.count("/") >= 2
    ]
    reports = [
        path for path in protected
        if path.startswith("experiments/") and path.endswith(".md") and path.count("/") == 1
    ]
    scripts = [
        path for path in protected
        if path.startswith("experiments/") and path.endswith(".py") and not Path(path).name.startswith("test_")
    ]
    if schema_version >= 3:
        # Benchmark receipts and review notes are pinned only from schema 3 onward so that
        # manifests recorded before those groups existed still validate unchanged.
        frozen_evidence.extend(
            path for path in protected
            if _nested_under(path, "benchmarks/") and path.endswith(evidence_suffixes)
        )
        reports.extend(
            path for path in protected
            if _nested_under(path, "benchmarks/") and path.endswith(".md")
        )
        reports.extend(
            path for path in protected
            if path.startswith("reviews/") and path.endswith(".md") and path.count("/") == 1
        )
        scripts.extend(
            path for path in protected
            if _nested_under(path, "benchmarks/") and path.endswith(".py") and not Path(path).name.startswith("test_")
        )
    return {
        "frozen_evidence": frozen_evidence,
        "reports": reports,
        "tests": [
            path for path in protected
            if (path.startswith("tests/test_") or "/test_" in path) and path.endswith(".py")
        ],
        "scripts": scripts,
    }


def _nested_under(path: str, prefix: str) -> bool:
    """True for ``prefix/**/*`` matches: a file below a direct child of ``prefix``."""
    return path.startswith(prefix) and "/" in path[len(prefix):]


def _report_kind(relative: str) -> str:
    """Experiment reports carry preregistered fields; benchmark and review notes do not."""
    if relative.startswith("reviews/") or relative.startswith("benchmarks/"):
        return "review"
    return "experiment"


def collect_state(root: Path) -> dict:
    protected = discover_protected_files(root)
    protected_files = {relative: sha256_file(root / relative) for relative in protected}
    groups = _file_groups(protected)
    frozen_evidence = {relative: protected_files[relative] for relative in groups["frozen_evidence"]}
    reports = {
        relative: parse_report(root / relative, kind=_report_kind(relative)) for relative in groups["reports"]
    }
    ledger = parse_ledger(root / "EXPERIMENTS.md")
    candidates = parse_candidates(root / "CANDIDATES.md")
    tests = {relative: parse_test_file(root / relative) for relative in groups["tests"]}
    validator_path = root / "tools" / "validate_experiments.py"
    validator = parse_validator(validator_path) if validator_path.is_file() else {"sha256": None, "diagnostic_codes": []}
    workflow_path = root / ".github" / "workflows" / "validate.yml"
    workflow = parse_workflow(workflow_path) if workflow_path.is_file() else {"permissions": {}, "jobs": {}, "steps": []}
    scripts = {relative: parse_script(root / relative) for relative in groups["scripts"]}
    watch_phrases = {}
    for relative in protected:
        if _is_text_scope_file(relative):
            counts = _watch_phrase_counts((root / relative).read_text(encoding="utf-8", errors="replace"))
            if counts:
                watch_phrases[relative] = counts
    return {
        "protected_files": protected_files,
        "frozen_evidence": frozen_evidence,
        "reports": reports,
        "ledger": ledger,
        "candidates": candidates,
        "tests": tests,
        "validator": validator,
        "workflow": workflow,
        "scripts": scripts,
        "watch_phrases": watch_phrases,
    }


def _git(root: Path, arguments: list[str]) -> subprocess.CompletedProcess[str] | None:
    if shutil.which("git") is None:
        return None
    try:
        return subprocess.run(
            # Replacement refs could silently redirect even a full commit SHA.
            ["git", "--no-replace-objects", "-C", str(root), *arguments],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as error:
        raise ScopeCheckError(f"git {arguments[0]} timed out after {GIT_TIMEOUT_S} seconds") from error
    except OSError as error:
        raise ScopeCheckError(f"could not run git {arguments[0]}: {error}") from error


def _git_head(root: Path) -> str | None:
    inside = _git(root, ["rev-parse", "--is-inside-work-tree"])
    if inside is None or inside.returncode != 0 or inside.stdout.strip() != "true":
        if (root / ".git").exists():
            raise ScopeCheckError("could not verify the Git work tree for baseline generation")
        return None
    head = _git(root, ["rev-parse", "--verify", "--quiet", "HEAD"])
    if head is not None and head.returncode == 1:  # a newly initialized repository with no commit yet
        return None
    if head is None or head.returncode != 0 or not FULL_SHA_RE.fullmatch(head.stdout.strip()):
        raise ScopeCheckError("could not read HEAD for baseline generation")
    return head.stdout.strip()


def _resolve_commit(root: Path, ref: str) -> str | None:
    resolved = _git(root, ["rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}"])
    if resolved is None or resolved.returncode != 0:
        return None
    commit = resolved.stdout.strip()
    return commit if FULL_SHA_RE.fullmatch(commit) else None


def _git_show_file(root: Path, ref: str, relative: str) -> str | None:
    shown = _git(root, ["cat-file", "blob", f"{ref}:{relative}"])
    if shown is None or shown.returncode != 0:
        return None
    return shown.stdout


def build_baseline(root: Path) -> dict:
    baseline = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).date().isoformat(),
        "head_commit_at_generation": _git_head(root),
        "note": (
            "Reviewed scope baseline for tools/check_scope_drift.py. "
            "Regenerate only after an intentional, reviewed scope change."
        ),
    }
    baseline.update(collect_state(root))
    return baseline


def _finding(findings: list[dict], severity: str, code: str, message: str) -> None:
    findings.append({"severity": severity, "code": code, "message": message})


def _step_key(step: dict, *, strip_comments: bool = False) -> str:
    if step.get("name"):
        return step["name"]
    if step.get("uses"):
        return _unquote_yaml_scalar(step["uses"]) if strip_comments else step["uses"]
    return json.dumps({k: v for k, v in step.items() if k != "job"}, sort_keys=True)


def _first_execution(before: str | None, after: str | None) -> bool:
    return before == "planned" and after in EXECUTED_VERDICTS


def _compare_review_note(relative: str, base_note: dict, current: dict, findings: list[dict]) -> None:
    current_hashes = set(current.get("claimed_hashes", []))
    for digest in base_note.get("claimed_hashes", []):
        if digest not in current_hashes:
            _finding(
                findings,
                "fail",
                "review-note-hash-claim",
                f"{relative}: baseline artifact hash {digest[:16]}... is no longer cited",
            )
    current_headings = set(current.get("headings", []))
    for heading in base_note.get("headings", []):
        if heading not in current_headings:
            _finding(findings, "fail", "review-note-heading", f"{relative}: section heading {heading!r} was removed")
    if base_note.get("sha256") != current.get("sha256"):
        _finding(findings, "review", "review-note-text", f"{relative}: review note text changed since baseline")


def _compare_reports(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_reports = baseline.get("reports", {})
    for relative, base_report in base_reports.items():
        current = state["reports"].get(relative)
        if current is None:
            _finding(findings, "fail", "report-removed", f"{relative}: baseline report is missing")
            continue
        if base_report.get("kind", "experiment") == "review":
            _compare_review_note(relative, base_report, current, findings)
            continue
        executed = _first_execution(base_report.get("verdict"), current.get("verdict"))
        if executed:
            _finding(
                findings,
                "review",
                "report-executed",
                f"{relative}: preregistered experiment now reports {current['verdict']!r} "
                f"(decision {current.get('project_decision', '')!r}); check it against the pinned thresholds",
            )
        for field, code, label in (
            ("verdict", "report-verdict", "Verdict"),
            ("project_decision", "report-decision", "Project decision"),
            ("execution_type", "report-execution-type", "Execution type"),
        ):
            before = base_report.get(field, "")
            after = current.get(field, "")
            first_decision = field == "project_decision" and before.lower() == "unknown"
            if before != after and not (executed and (field == "verdict" or first_decision)):
                _finding(findings, "fail", code, f"{relative}: {label} changed from {before!r} to {after!r}")
        for name, before in base_report.get("preregistered_text", {}).items():
            if before != current.get("preregistered_text", {}).get(name, ""):
                _finding(findings, "fail", "report-preregistration", f"{relative}: preregistered {name!r} text changed")
        before_review = base_report.get("human_review", "")
        after_review = current.get("human_review", "")
        if before_review.lower() == "not reviewed" and after_review != before_review:
            _finding(
                findings,
                "fail",
                "report-human-review",
                f"{relative}: Human review changed from {before_review!r} to {after_review!r}; "
                "re-baseline only after a real human review",
            )
        current_thresholds = set(current.get("thresholds", []))
        for threshold in base_report.get("thresholds", []):
            if threshold not in current_thresholds:
                _finding(
                    findings,
                    "fail",
                    "report-threshold",
                    f"{relative}: preregistered useful threshold no longer present: {threshold!r}",
                )
        current_hashes = set(current.get("claimed_hashes", []))
        for digest in base_report.get("claimed_hashes", []):
            if digest not in current_hashes:
                _finding(
                    findings,
                    "fail",
                    "report-hash-claim",
                    f"{relative}: baseline artifact hash {digest[:16]}... is no longer cited",
                )
        current_headings = set(current.get("headings", []))
        for heading in base_report.get("headings", []):
            if heading not in current_headings:
                _finding(findings, "fail", "report-heading", f"{relative}: section heading {heading!r} was removed")
        for field, code, label in (
            ("limitations_length", "report-limitations", "Limitations"),
            ("change_decision_length", "report-change-decision", "What would change the decision"),
        ):
            before_length = int(base_report.get(field, 0) or 0)
            after_length = int(current.get(field, 0) or 0)
            if before_length and after_length < max(1, before_length // 2):
                _finding(
                    findings,
                    "fail",
                    code,
                    f"{relative}: {label} shrank from {before_length} to {after_length} characters",
                )
        if base_report.get("sha256") != current.get("sha256"):
            _finding(findings, "review", "report-text", f"{relative}: report text changed since baseline")


def _compare_ledger_and_candidates(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_ledger = baseline.get("ledger", {})
    for entry_id, base_row in base_ledger.items():
        current_row = state["ledger"].get(entry_id)
        if current_row is None:
            _finding(findings, "fail", "ledger-row-removed", f"EXPERIMENTS.md: row {entry_id} was removed")
            continue
        for field, code in (
            ("verdict", "ledger-verdict"),
            ("project", "ledger-project"),
            ("execution", "ledger-execution"),
        ):
            if base_row.get(field) != current_row.get(field):
                executed = field == "verdict" and _first_execution(base_row.get(field), current_row.get(field))
                _finding(
                    findings,
                    "review" if executed else "fail",
                    "ledger-executed" if executed else code,
                    f"EXPERIMENTS.md: {entry_id} {field} changed from {base_row.get(field)!r} "
                    f"to {current_row.get(field)!r}",
                )
    for entry_id in sorted(set(state["ledger"]) - set(base_ledger)):
        _finding(findings, "review", "ledger-row-added", f"EXPERIMENTS.md: new experiment row {entry_id}")

    base_candidates = list(baseline.get("candidates", []))
    current_candidates = list(state["candidates"])
    for candidate in base_candidates:
        if candidate not in current_candidates:
            _finding(findings, "fail", "candidate-removed", f"CANDIDATES.md: candidate removed: {candidate!r}")
    for candidate in current_candidates:
        if candidate not in base_candidates:
            _finding(findings, "review", "candidate-added", f"CANDIDATES.md: new candidate {candidate!r}")


def _compare_tests(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_tests = baseline.get("tests", {})
    for relative, base_info in base_tests.items():
        current = state["tests"].get(relative)
        if current is None:
            _finding(findings, "fail", "test-file-removed", f"{relative}: test file was removed")
            continue
        current_methods = set(current.get("methods", []))
        for method in base_info.get("methods", []):
            if method not in current_methods:
                _finding(findings, "fail", "test-method-removed", f"{relative}: test method {method} was removed")
        base_skips = int(base_info.get("skip_markers", 0) or 0)
        current_skips = int(current.get("skip_markers", 0) or 0)
        if current_skips > base_skips:
            _finding(
                findings,
                "fail",
                "test-skip-added",
                f"{relative}: skip/expected-failure markers increased from {base_skips} to {current_skips}",
            )
        base_assertions = int(base_info.get("assertions", 0) or 0)
        current_assertions = int(current.get("assertions", 0) or 0)
        if current_assertions < base_assertions:
            _finding(
                findings,
                "review",
                "test-assertions",
                f"{relative}: assertion tokens dropped from {base_assertions} to {current_assertions}",
            )
    for relative in sorted(set(state["tests"]) - set(base_tests)):
        _finding(findings, "review", "test-file-added", f"{relative}: new test file")


def _compare_validator(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_validator = baseline.get("validator", {})
    current_validator = state["validator"]
    current_codes = set(current_validator.get("diagnostic_codes", []))
    for code in base_validator.get("diagnostic_codes", []):
        if code not in current_codes:
            _finding(findings, "fail", "validator-rule-removed", f"validator diagnostic code {code} disappeared")
    if base_validator.get("sha256") != current_validator.get("sha256"):
        _finding(findings, "review", "validator-changed", "tools/validate_experiments.py changed since baseline")


def _compare_permission_map(
    scope_label: str, base_permissions: dict[str, str], current_permissions: dict[str, str], findings: list[dict]
) -> None:
    for key, value in base_permissions.items():
        if current_permissions.get(key) != value:
            _finding(
                findings,
                "fail",
                "workflow-permission-changed",
                f"validate.yml: {scope_label}.{key} changed from {value!r} to {current_permissions.get(key)!r}",
            )
    for key, value in current_permissions.items():
        if "write" in value.lower() and "write" not in base_permissions.get(key, "").lower():
            _finding(
                findings,
                "fail",
                "workflow-permission-write",
                f"validate.yml: {scope_label}.{key} grants {value!r}",
            )


def _index_workflow_steps(
    steps: list[dict], *, job_scoped: bool, strip_comments: bool = False, findings: list[dict] | None = None
) -> dict[tuple[str | None, str], dict]:
    indexed: dict[tuple[str | None, str], dict] = {}
    for step in steps:
        scope = step.get("job") if job_scoped else None
        key = (scope, _step_key(step, strip_comments=strip_comments))
        if key in indexed:
            if findings is not None:
                label = f"{scope}/{key[1]}" if scope else key[1]
                _finding(
                    findings,
                    "fail",
                    "workflow-step-duplicate",
                    f"validate.yml: duplicate step key {label!r}",
                )
            continue
        indexed[key] = step
    return indexed


def _compare_workflow(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_workflow = baseline.get("workflow", {})
    current_workflow = state["workflow"]
    for issue in current_workflow.get("unparsed_syntax", []):
        _finding(findings, "fail", "workflow-unparsed-syntax", f"validate.yml: {issue}")
    base_jobs = base_workflow.get("jobs", {})
    current_jobs = current_workflow.get("jobs", {})

    current_top_perms = current_workflow.get("permissions", {})
    if "jobs" not in base_workflow and not current_top_perms and current_jobs:
        # Schema v1 flattened job-level permissions into workflow.permissions; preserve compatibility
        # for v1 baselines while still checking every job's permissions individually below.
        job_perm_maps = [job.get("permissions", {}) for job in current_jobs.values()]
        common_keys = set(job_perm_maps[0]).intersection(*job_perm_maps[1:]) if job_perm_maps else set()
        current_top_perms = {
            k: job_perm_maps[0][k]
            for k in common_keys
            if all(pm.get(k) == job_perm_maps[0][k] for pm in job_perm_maps[1:])
        }
    _compare_permission_map("permissions", base_workflow.get("permissions", {}), current_top_perms, findings)

    for job_id, base_job in base_jobs.items():
        current_job = current_jobs.get(job_id)
        if current_job is None:
            _finding(findings, "fail", "workflow-job-removed", f"validate.yml: job {job_id!r} was removed")
            continue
        if base_job.get("if") != current_job.get("if"):
            _finding(
                findings,
                "fail",
                "workflow-job-changed",
                f"validate.yml: job {job_id!r} if changed from {base_job.get('if')!r} to {current_job.get('if')!r}",
            )
        if _is_continue_on_error_enabled(current_job.get("continue-on-error")) and not _is_continue_on_error_enabled(
            base_job.get("continue-on-error")
        ):
            _finding(
                findings,
                "fail",
                "workflow-continue-on-error",
                f"validate.yml: job {job_id!r} now continues on error ({current_job.get('continue-on-error')!r})",
            )
        _compare_permission_map(
            f"jobs.{job_id}.permissions",
            base_job.get("permissions", {}),
            current_job.get("permissions", {}),
            findings,
        )
    for job_id in sorted(set(current_jobs) - set(base_jobs)):
        current_job = current_jobs[job_id]
        _compare_permission_map(f"jobs.{job_id}.permissions", {}, current_job.get("permissions", {}), findings)
        if _is_continue_on_error_enabled(current_job.get("continue-on-error")):
            _finding(
                findings,
                "fail",
                "workflow-continue-on-error",
                f"validate.yml: job {job_id!r} continues on error ({current_job.get('continue-on-error')!r})",
            )
        if "jobs" not in base_workflow and current_job.get("if") is not None:
            _finding(
                findings,
                "fail",
                "workflow-job-changed",
                f"validate.yml: job {job_id!r} sets if={current_job.get('if')!r} under a schema-v1 baseline",
            )
        if "jobs" in base_workflow:
            _finding(findings, "review", "workflow-job-added", f"validate.yml: new job {job_id!r}")

    base_step_list = base_workflow.get("steps", [])
    job_scoped = any("job" in step for step in base_step_list)
    legacy_v1_steps = not job_scoped
    base_steps = _index_workflow_steps(base_step_list, job_scoped=job_scoped, strip_comments=legacy_v1_steps)
    current_steps = _index_workflow_steps(
        current_workflow.get("steps", []), job_scoped=job_scoped, strip_comments=legacy_v1_steps, findings=findings
    )
    for key, base_step in base_steps.items():
        scope, step_name = key
        label = f"{scope}/{step_name}" if scope else step_name
        current_step = current_steps.get(key)
        if current_step is None:
            _finding(findings, "fail", "workflow-step-removed", f"validate.yml: step {label!r} was removed")
            continue
        for field in ("run", "if", "uses"):
            base_val = base_step.get(field)
            curr_val = current_step.get(field)
            if legacy_v1_steps and field == "uses" and base_val is not None:
                base_val = _unquote_yaml_scalar(base_val)
            if base_val != curr_val:
                _finding(
                    findings,
                    "fail",
                    "workflow-step-changed",
                    f"validate.yml: step {label!r} {field} changed from {base_val!r} "
                    f"to {curr_val!r}",
                )
        if "with.persist-credentials" in base_step and base_step.get("with.persist-credentials") != current_step.get(
            "with.persist-credentials"
        ):
            _finding(
                findings,
                "fail",
                "workflow-step-changed",
                f"validate.yml: step {label!r} with.persist-credentials changed from "
                f"{base_step.get('with.persist-credentials')!r} to {current_step.get('with.persist-credentials')!r}",
            )
        if _is_continue_on_error_enabled(current_step.get("continue-on-error")) and not _is_continue_on_error_enabled(
            base_step.get("continue-on-error")
        ):
            _finding(
                findings,
                "fail",
                "workflow-continue-on-error",
                f"validate.yml: step {label!r} now continues on error ({current_step.get('continue-on-error')!r})",
            )
    for key in sorted(set(current_steps) - set(base_steps), key=lambda item: (item[0] or "", item[1])):
        scope, step_name = key
        label = f"{scope}/{step_name}" if scope else step_name
        _finding(findings, "review", "workflow-step-added", f"validate.yml: new step {label!r}")


def _compare_scripts(baseline: dict, state: dict, findings: list[dict]) -> None:
    for relative, base_info in baseline.get("scripts", {}).items():
        current = state["scripts"].get(relative)
        if current is None:
            _finding(findings, "fail", "script-removed", f"{relative}: baseline script is missing")
            continue
        for name in base_info.get("functions", []):
            if name not in current.get("functions", []):
                _finding(findings, "fail", "script-function-removed", f"{relative}: function {name} was removed")
        for flag in base_info.get("cli_flags", []):
            if flag not in current.get("cli_flags", []):
                _finding(findings, "fail", "script-cli-option-removed", f"{relative}: CLI option {flag} was removed")
        current_constants = current.get("constants", {})
        for name, base_value in base_info.get("constants", {}).items():
            if name not in current_constants:
                _finding(findings, "fail", "script-constant-removed", f"{relative}: constant {name} was removed")
                continue
            current_value = current_constants[name]
            if current_value == base_value:
                continue
            if (
                isinstance(base_value, (int, float))
                and isinstance(current_value, (int, float))
                and not isinstance(base_value, bool)
                and not isinstance(current_value, bool)
            ):
                if current_value < base_value:
                    _finding(
                        findings,
                        "fail",
                        "script-constant-lowered",
                        f"{relative}: constant {name} lowered from {base_value} to {current_value}",
                    )
                else:
                    _finding(
                        findings,
                        "review",
                        "script-constant-raised",
                        f"{relative}: constant {name} raised from {base_value} to {current_value}",
                    )
            elif isinstance(base_value, list) and isinstance(current_value, list):
                base_items = {json.dumps(item) for item in base_value}
                current_items = {json.dumps(item) for item in current_value}
                if current_items < base_items:
                    _finding(
                        findings,
                        "fail",
                        "script-constant-narrowed",
                        f"{relative}: constant {name} narrowed from {base_value} to {current_value}",
                    )
                else:
                    _finding(
                        findings,
                        "review",
                        "script-constant-changed",
                        f"{relative}: constant {name} changed from {base_value} to {current_value}",
                    )
            else:
                _finding(
                    findings,
                    "review",
                    "script-constant-changed",
                    f"{relative}: constant {name} changed from {base_value!r} to {current_value!r}",
                )


def _compare_watch_phrases(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_phrases = baseline.get("watch_phrases", {})
    for relative, counts in state.get("watch_phrases", {}).items():
        for phrase, count in counts.items():
            base_count = int(base_phrases.get(relative, {}).get(phrase, 0) or 0)
            if count > base_count:
                _finding(
                    findings,
                    "review",
                    "watch-phrase",
                    f"{relative}: phrase {phrase!r} occurs {count} time(s) (baseline {base_count})",
                )


def _check_history(root: Path, commits: list[str], ref_label: str, findings: list[dict]) -> None:
    if not commits:
        return
    if any(not isinstance(sha, str) or not FULL_SHA_RE.fullmatch(sha) for sha in commits):
        raise ScopeCheckError("expected a full commit SHA for the ancestry check")
    inside = _git(root, ["rev-parse", "--is-inside-work-tree"])
    if inside is None or inside.returncode != 0 or inside.stdout.strip() != "true":
        if (root / ".git").exists():
            raise ScopeCheckError("could not verify the Git work tree for the history check")
        _finding(findings, "review", "history-check-skipped", "git history is unavailable: skipped ancestry check")
        return
    shallow = _git(root, ["rev-parse", "--is-shallow-repository"])
    if shallow is None or shallow.returncode != 0 or shallow.stdout.strip() not in ("true", "false"):
        raise ScopeCheckError("could not determine whether the Git checkout is shallow")
    if shallow.stdout.strip() == "true":
        _finding(findings, "review", "history-check-skipped", "shallow clone: skipped ancestry check")
        return
    for commit in dict.fromkeys(commits):
        ancestor = _git(root, ["merge-base", "--is-ancestor", commit, "HEAD"])
        if ancestor is None:
            raise ScopeCheckError(f"could not check ancestry for {commit[:12]}")
        if ancestor.returncode == 0:
            continue
        if ancestor.returncode == 1:
            reason = "is not an ancestor of HEAD"
            missing = False
        else:
            present = _git(root, ["cat-file", "-e", f"{commit}^{{commit}}"])
            if present is None or present.returncode == 0:
                raise ScopeCheckError(f"git merge-base failed for {commit[:12]}")
            reason = "is missing from git history"
            missing = True
        _finding(findings, "fail", "history-rewritten", f"baseline commit {commit[:12]} {reason} ({ref_label})")
        if missing:
            # A squash, rebase or content filter also removes the object. Keep the failure
            # and add the likely cause plus the recovery path for the reader.
            _finding(
                findings,
                "review",
                "history-squashed",
                f"baseline commit {commit[:12]} is absent from this checkout's object database: "
                "a squash, rebase or filtered clone does this (see README, squash recovery). "
                "Restore the original commit, or review the full diff and regenerate the baseline "
                "with --write-baseline --force",
            )


def _review_git_trees(root: Path, commit: str, findings: list[dict]) -> None:
    """Compare what is committed and staged separately from the working files."""
    diff = [
        "diff", "--name-only", "-z", "--no-renames", "--no-relative",
        "--no-ext-diff", "--no-textconv", "--ignore-submodules=none",
    ]
    changed: dict[str, list[str]] = {}
    for location, operands in (("HEAD", [commit, "HEAD"]), ("Git index", ["--cached", commit])):
        compared = _git(root, [*diff, *operands, "--"])
        if compared is None or compared.returncode != 0:
            raise ScopeCheckError(f"could not compare {location} to the saved commit")
        for relative in compared.stdout.split("\0"):
            if relative:
                changed.setdefault(relative, []).append(location)
    for relative, locations in sorted(changed.items()):
        _finding(
            findings, "review", "git-tree-changed",
            f"{relative!r}: differs from {commit[:12]} in {' and '.join(locations)}",
        )


def check_repository(
    root: Path, baseline: dict, ref_label: str = BASELINE_FILENAME, *, pinned_commit: str | None = None
) -> list[dict]:
    findings: list[dict] = []
    state = collect_state(root)
    base_files = baseline.get("protected_files", {})
    for relative, digest in base_files.items():
        current_digest = state["protected_files"].get(relative)
        if current_digest is None:
            _finding(findings, "fail", "file-removed", f"{relative}: baseline file is missing")
            continue
        if current_digest == digest:
            continue
        if relative in baseline.get("frozen_evidence", {}):
            _finding(
                findings,
                "fail",
                "frozen-evidence",
                f"{relative}: frozen evidence hash changed (baseline {digest[:16]}..., now {current_digest[:16]}...)",
            )
        elif relative == "tools/check_scope_drift.py":
            _finding(
                findings,
                "fail",
                "checker-modified",
                f"{relative}: scope checker changed since baseline; review the diff before trusting this run",
            )
        else:
            _finding(findings, "review", "file-changed", f"{relative}: changed since baseline")
    for relative in sorted(set(state["protected_files"]) - set(base_files)):
        _finding(findings, "review", "file-added", f"{relative}: new protected scope file")
    _compare_reports(baseline, state, findings)
    _compare_ledger_and_candidates(baseline, state, findings)
    _compare_tests(baseline, state, findings)
    _compare_validator(baseline, state, findings)
    _compare_workflow(baseline, state, findings)
    _compare_scripts(baseline, state, findings)
    _compare_watch_phrases(baseline, state, findings)

    # Generation normally predates the commit that actually contains the manifest.
    commits = [sha for sha in (baseline.get("head_commit_at_generation"), pinned_commit) if sha is not None]
    _check_history(root, commits, ref_label, findings)
    if pinned_commit is not None:
        _review_git_trees(root, pinned_commit, findings)
    return findings


def _is_string(value: object) -> bool:
    return isinstance(value, str)


def _is_string_list(value: object) -> bool:
    return isinstance(value, list) and all(_is_string(item) for item in value)


def _is_string_map(value: object) -> bool:
    return isinstance(value, dict) and all(_is_string(item) for item in value.values())


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _require_record(value: object, label: str, **fields: Callable[[object], bool]) -> None:
    if not isinstance(value, dict):
        raise ScopeCheckError(f"{label}: expected an object")
    for name, valid in fields.items():
        if name not in value or not valid(value[name]):
            raise ScopeCheckError(f"{label}.{name}: missing or invalid field")


def _is_workflow_jobs_map(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    for job_id, job in value.items():
        if not _is_string(job_id) or not isinstance(job, dict):
            return False
        if not _is_string_map(job.get("permissions")):
            return False
        for key in ("if", "continue-on-error"):
            if key in job and not _is_string(job[key]):
                return False
    return True


def _validate_baseline_records(baseline: dict, label: str) -> None:
    files = baseline["protected_files"]
    schema_version = baseline["schema_version"]
    for section, paths in _file_groups(list(files), schema_version=schema_version).items():
        expected, recorded = set(paths), set(baseline[section])
        if recorded != expected:
            raise ScopeCheckError(
                f"{label}.{section}: does not match the protected file inventory "
                f"({len(expected - recorded)} missing, {len(recorded - expected)} unexpected)"
            )

    for path, digest in baseline["frozen_evidence"].items():
        if digest != files[path]:
            raise ScopeCheckError(f"{label}.frozen_evidence[{path!r}]: digest does not match the protected file")
    for path, report in baseline["reports"].items():
        where = f"{label}.reports[{path!r}]"
        kind = report.get("kind", "experiment") if isinstance(report, dict) else "experiment"
        if kind == "review":
            # A review note pins its cited hashes, headings and bytes; experiment verdict
            # fields do not apply to it and must not be required.
            _require_record(report, where, sha256=_is_digest, headings=_is_string_list,
                            claimed_hashes=_is_string_list)
            if report["sha256"] != files[path]:
                raise ScopeCheckError(f"{where}.sha256: digest does not match the protected file")
            continue
        if kind != "experiment":
            raise ScopeCheckError(f"{where}.kind: expected 'experiment' or 'review'")
        _require_record(
            report, where, sha256=_is_digest, verdict=_is_string, project_decision=_is_string,
            execution_type=_is_string, human_review=_is_string, thresholds=_is_string_list,
            preregistered_text=_is_string_map, limitations_length=_is_count, change_decision_length=_is_count,
            headings=_is_string_list, claimed_hashes=_is_string_list,
        )
        if report["sha256"] != files[path]:
            raise ScopeCheckError(f"{where}.sha256: digest does not match the protected file")
        if not all(name in report["preregistered_text"] for name in PREREGISTERED_FIELDS):
            raise ScopeCheckError(f"{where}.preregistered_text: missing required fields")
    for entry, row in baseline["ledger"].items():
        _require_record(row, f"{label}.ledger[{entry!r}]", project=_is_string, execution=_is_string, verdict=_is_string)
    for path, test in baseline["tests"].items():
        _require_record(
            test, f"{label}.tests[{path!r}]", methods=_is_string_list, assertions=_is_count, skip_markers=_is_count,
        )
    _require_record(
        baseline["validator"], f"{label}.validator", diagnostic_codes=_is_string_list,
        sha256=lambda value: value == files.get("tools/validate_experiments.py"),
    )
    workflow_fields: dict[str, Callable[[object], bool]] = {
        "permissions": _is_string_map,
        "steps": lambda value: isinstance(value, list) and all(_is_string_map(step) for step in value),
    }
    if schema_version >= 2 or "jobs" in baseline["workflow"]:
        workflow_fields["jobs"] = _is_workflow_jobs_map
    _require_record(baseline["workflow"], f"{label}.workflow", **workflow_fields)
    for path, script in baseline["scripts"].items():
        _require_record(
            script, f"{label}.scripts[{path!r}]", functions=_is_string_list, cli_flags=_is_string_list,
            constants=lambda value: isinstance(value, dict),
        )
    for path, counts in baseline["watch_phrases"].items():
        if path not in files or not isinstance(counts, dict) or not all(_is_count(count) for count in counts.values()):
            raise ScopeCheckError(f"{label}.watch_phrases[{path!r}]: expected counts for a protected file")


def _validate_baseline(baseline: object, label: str) -> dict:
    if not isinstance(baseline, dict):
        raise ScopeCheckError(f"{label}: baseline schema must be an object")
    if type(baseline.get("schema_version")) is not int or baseline["schema_version"] not in SUPPORTED_SCHEMA_VERSIONS:
        raise ScopeCheckError(f"{label}: missing or unsupported baseline schema")
    missing = [key for key in BASELINE_REQUIRED_KEYS if key not in baseline]
    if missing:
        raise ScopeCheckError(f"{label}: incomplete baseline, missing {', '.join(missing)}")
    for key in ("generated_at_utc", "note"):
        if not isinstance(baseline[key], str):
            raise ScopeCheckError(f"{label}: {key} must be a string")
    head = baseline["head_commit_at_generation"]
    if head is not None and (not isinstance(head, str) or not FULL_SHA_RE.fullmatch(head)):
        raise ScopeCheckError(f"{label}: head_commit_at_generation must be null or a full commit SHA")
    for key in BASELINE_DICT_KEYS:
        if not isinstance(baseline[key], dict):
            raise ScopeCheckError(f"{label}: {key} must be an object")
    if not _is_string_list(baseline["candidates"]):
        raise ScopeCheckError(f"{label}: candidates must be a list of strings")
    protected_files = baseline["protected_files"]
    if not protected_files:
        raise ScopeCheckError(f"{label}: missing or empty protected file inventory")
    for relative, digest in protected_files.items():
        if not isinstance(relative, str) or not relative:
            raise ScopeCheckError(f"{label}: protected file paths must be non-empty strings")
        if not _is_digest(digest):
            raise ScopeCheckError(f"{label}: invalid SHA-256 digest for {relative!r}")
    _validate_baseline_records(baseline, label)
    return baseline


def _parse_baseline(text: str, label: str) -> dict:
    try:
        baseline = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise ScopeCheckError(f"{label} is not valid JSON: {error}") from error
    return _validate_baseline(baseline, label)


def _load_baseline(root: Path, path: Path, ref: str | None) -> tuple[dict, str | None, list[dict]]:
    if ref is None:
        if not path.is_file():
            raise ScopeCheckError(f"baseline manifest not found: {path}")
        return _parse_baseline(path.read_text(encoding="utf-8"), str(path)), None, []

    # Resolve once so the blob, history check and any diagnostic all refer to the same commit.
    commit = _resolve_commit(root, ref)
    shown = _git_show_file(root, commit, BASELINE_FILENAME) if commit else None
    if shown is None:
        raise ScopeCheckError(f"could not read {BASELINE_FILENAME} from git ref {ref!r}")
    baseline = _parse_baseline(shown, f"{BASELINE_FILENAME} at {ref!r}")
    findings: list[dict] = []
    if not path.is_file():
        _finding(findings, "fail", "baseline-missing", f"{path}: on-disk manifest is missing")
    elif path.read_text(encoding="utf-8") != shown:
        _finding(findings, "fail", "baseline-modified", f"{path}: on-disk manifest differs from git ref {ref!r}")
    if not FULL_SHA_RE.fullmatch(ref):
        _finding(
            findings,
            "review",
            "baseline-ref-movable",
            f"{ref!r} can be moved and now points to {commit}; "
            "compare that with the full commit SHA you recorded, or pass the SHA itself",
        )
    return baseline, commit, findings


def _report_findings(findings: list[dict], stream=None) -> tuple[int, int]:
    if stream is None:
        stream = sys.stdout
    fails = [item for item in findings if item["severity"] == "fail"]
    reviews = [item for item in findings if item["severity"] == "review"]
    if fails:
        print(f"FAIL ({len(fails)}):", file=stream)
        for item in fails:
            print(f"  - [{item['code']}] {item['message']}", file=stream)
    if reviews:
        print(f"REVIEW ({len(reviews)}):", file=stream)
        for item in reviews:
            print(f"  - [{item['code']}] {item['message']}", file=stream)
    return len(fails), len(reviews)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root to inspect (default: script's repository)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=f"baseline manifest path (default: <root>/{BASELINE_FILENAME})",
    )
    parser.add_argument(
        "--baseline-ref",
        default=None,
        help="read the baseline manifest from this git ref instead of the working tree",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="record the current reviewed state as the new baseline manifest",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="with --write-baseline: overwrite even when checks against the existing baseline fail",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 on review findings as well as failures",
    )
    parser.add_argument(
        "--review-ignored",
        action="store_true",
        help="also list Git-ignored paths for local review (names only, directories collapsed)",
    )
    arguments = parser.parse_args(argv)
    if arguments.write_baseline and (arguments.baseline_ref is not None or arguments.review_ignored):
        parser.error("--write-baseline cannot be combined with --baseline-ref or --review-ignored")
    try:
        return _run(arguments)
    except (ScopeCheckError, OSError, UnicodeError, SyntaxError) as error:
        print(f"Scope check incomplete: {error}", file=sys.stderr)
        return 2


def _run(arguments: argparse.Namespace) -> int:
    root = arguments.root.resolve()
    baseline_path = arguments.baseline or (root / BASELINE_FILENAME)
    if baseline_path.is_symlink():
        raise ScopeCheckError(f"refusing a symbolic link as the baseline: {baseline_path}")

    if arguments.write_baseline:
        if baseline_path.is_file():
            try:
                existing = _parse_baseline(baseline_path.read_text(encoding="utf-8"), str(baseline_path))
            except ScopeCheckError as error:
                print(f"Invalid existing baseline: {error}", file=sys.stderr)
                if not arguments.force:
                    return 2
                existing = None
            findings = check_repository(root, existing) if existing is not None else []
            fails = [item for item in findings if item["severity"] == "fail"]
            if fails and arguments.force:
                print("Overriding these scope failures because of --force:", file=sys.stderr)
                _report_findings(fails, stream=sys.stderr)
            elif fails:
                print("Refusing to overwrite the baseline while scope checks fail:", file=sys.stderr)
                _report_findings(findings, stream=sys.stderr)
                print("Resolve them, or rerun with --force after an intentional review.", file=sys.stderr)
                return 2
        baseline = _validate_baseline(build_baseline(root), str(baseline_path))
        payload = json.dumps(baseline, indent=2, sort_keys=True) + "\n"
        baseline_path.write_text(payload, encoding="utf-8", newline="\n")
        print(f"Wrote {baseline_path} (sha256 {sha256_bytes(payload.encode('utf-8'))})")
        return 0

    baseline, commit, findings = _load_baseline(root, baseline_path, arguments.baseline_ref)
    ref_label = arguments.baseline_ref or str(baseline_path.name)
    findings.extend(check_repository(root, baseline, ref_label=ref_label, pinned_commit=commit))
    if arguments.review_ignored:
        _review_ignored(root, findings)
    generated = baseline.get("generated_at_utc", "unknown")
    recorded_head = baseline.get("head_commit_at_generation") or "unknown"
    print(f"Scope drift check: root={root} baseline={ref_label} (recorded {generated}, head {str(recorded_head)[:12]})")
    fails, reviews = _report_findings(findings)
    if not findings:
        print("Result: no scope-narrowing signals found.")
    else:
        print(f"Result: {fails} failure(s), {reviews} review item(s).")
    if fails or (arguments.strict and reviews):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
