#!/usr/bin/env python3
"""Check a working tree for scope-narrowing drift against a recorded baseline.

This is a read-only, standard-library audit helper. It compares the current
repository state with a baseline manifest (``scope-baseline.json``) that pins
the reviewed state of the project's scope documents: experiment reports and
their preregistered thresholds, verdicts, decisions and artifact hashes; the
experiment index; candidate ideas; test methods and skip markers; validator
diagnostic rules; CI workflow steps and permissions; experiment-runner limits;
and agent instruction files.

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

SCHEMA_VERSION = 1
BASELINE_FILENAME = "scope-baseline.json"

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
WORKFLOW_TRACKED_KEYS = ("name", "if", "run", "uses", "continue-on-error")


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


def parse_report(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    fields = _field_values(text)
    threshold_rows = _markdown_table_rows(text, "useful threshold")
    thresholds: list[str] = []
    for row in threshold_rows:
        for key, cell in row.items():
            if "useful threshold" in key and cell:
                thresholds.append(_normalize(cell))
    headings = [title.strip() for title in HEADING_RE.findall(text)]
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
        "claimed_hashes": sorted({digest.lower() for digest in HASH_RE.findall(text)}),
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
        return []
    return [name for name in listed.stdout.split("\0") if name and (root / name).is_file()]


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


def _parse_step_block(
    lines: list[str], start: int, list_indent: int | None, steps_indent: int
) -> tuple[list[dict], int]:
    steps: list[dict] = []
    current: dict | None = None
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
        if stripped.startswith("- ") and (list_indent is None or indent == list_indent):
            list_indent = indent
            current = {}
            steps.append(current)
            key, separator, value = stripped[2:].strip().partition(":")
            if separator and key.strip() in WORKFLOW_TRACKED_KEYS:
                current[key.strip()] = _normalize(value)
            index += 1
            continue
        if current is not None and indent > (list_indent or 0):
            key, separator, value = stripped.partition(":")
            key = key.strip()
            value = value.strip()
            if separator and key in WORKFLOW_TRACKED_KEYS:
                if value in {">-", ">", "|", "|-"}:
                    style = value[0]
                    block: list[str] = []
                    index += 1
                    while index < total:
                        following = lines[index]
                        if not following.strip():
                            index += 1
                            continue
                        if _indent(following) <= indent:
                            break
                        block.append(following.strip())
                        index += 1
                    current[key] = (" ".join(block) if style == ">" else "\n".join(block)).strip()
                    continue
                current[key] = _normalize(value)
        index += 1
    return steps, index


def parse_workflow(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    permissions: dict[str, str] = {}
    steps: list[dict] = []
    index = 0
    total = len(lines)
    while index < total:
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        base_indent = _indent(line)
        if re.fullmatch(r"permissions:\s*", stripped):
            index += 1
            while index < total:
                following = lines[index]
                if not following.strip() or following.lstrip().startswith("#"):
                    index += 1
                    continue
                if _indent(following) <= base_indent:
                    break
                key, separator, value = following.strip().partition(":")
                if separator:
                    permissions[key.strip()] = _normalize(value)
                index += 1
            continue
        if re.fullmatch(r"steps:\s*", stripped):
            parsed, index = _parse_step_block(lines, index + 1, None, base_indent)
            steps.extend(parsed)
            continue
        index += 1
    return {"permissions": permissions, "steps": steps}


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
            if not name.isupper():
                continue
            try:
                constants[name] = _literal(node.value)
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


def collect_state(root: Path) -> dict:
    protected = discover_protected_files(root)
    protected_files = {relative: sha256_file(root / relative) for relative in protected}
    frozen_evidence = {
        relative: protected_files[relative]
        for relative in protected
        if relative.startswith("experiments/") and relative.endswith(".json") and relative.count("/") >= 2
    }
    reports = {
        relative: parse_report(root / relative)
        for relative in protected
        if relative.startswith("experiments/") and relative.endswith(".md") and relative.count("/") == 1
    }
    ledger = parse_ledger(root / "EXPERIMENTS.md")
    candidates = parse_candidates(root / "CANDIDATES.md")
    tests = {
        relative: parse_test_file(root / relative)
        for relative in protected
        if (relative.startswith("tests/test_") or "/test_" in relative) and relative.endswith(".py")
    }
    validator_path = root / "tools" / "validate_experiments.py"
    validator = parse_validator(validator_path) if validator_path.is_file() else {"sha256": None, "diagnostic_codes": []}
    workflow_path = root / ".github" / "workflows" / "validate.yml"
    workflow = parse_workflow(workflow_path) if workflow_path.is_file() else {"permissions": {}, "steps": []}
    scripts = {
        relative: parse_script(root / relative)
        for relative in protected
        if relative.startswith("experiments/")
        and relative.endswith(".py")
        and not Path(relative).name.startswith("test_")
    }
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
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None


def _git_head(root: Path) -> str | None:
    inside = _git(root, ["rev-parse", "--is-inside-work-tree"])
    if inside is None or inside.returncode != 0 or inside.stdout.strip() != "true":
        return None
    head = _git(root, ["rev-parse", "HEAD"])
    if head is None or head.returncode != 0:
        return None
    return head.stdout.strip() or None


def _resolve_commit(root: Path, ref: str) -> str | None:
    resolved = _git(root, ["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"])
    if resolved is None or resolved.returncode != 0:
        return None
    return resolved.stdout.strip() or None


def _git_show_file(root: Path, ref: str, relative: str) -> str | None:
    shown = _git(root, ["show", f"{ref}:{relative}"])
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


def _step_key(step: dict) -> str:
    return step.get("name") or step.get("uses") or json.dumps(step, sort_keys=True)


def _first_execution(before: str | None, after: str | None) -> bool:
    return before == "planned" and after in EXECUTED_VERDICTS


def _compare_reports(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_reports = baseline.get("reports", {})
    for relative, base_report in base_reports.items():
        current = state["reports"].get(relative)
        if current is None:
            _finding(findings, "fail", "report-removed", f"{relative}: baseline report is missing")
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


def _compare_workflow(baseline: dict, state: dict, findings: list[dict]) -> None:
    base_workflow = baseline.get("workflow", {})
    current_workflow = state["workflow"]
    base_permissions = base_workflow.get("permissions", {})
    current_permissions = current_workflow.get("permissions", {})
    for key, value in base_permissions.items():
        if current_permissions.get(key) != value:
            _finding(
                findings,
                "fail",
                "workflow-permission-changed",
                f"validate.yml: permissions.{key} changed from {value!r} to {current_permissions.get(key)!r}",
            )
    for key, value in current_permissions.items():
        if "write" in value and "write" not in base_permissions.get(key, ""):
            _finding(findings, "fail", "workflow-permission-write", f"validate.yml: permissions.{key} grants {value!r}")
    base_steps = {_step_key(step): step for step in base_workflow.get("steps", [])}
    current_steps = {_step_key(step): step for step in current_workflow.get("steps", [])}
    for key, base_step in base_steps.items():
        current_step = current_steps.get(key)
        if current_step is None:
            _finding(findings, "fail", "workflow-step-removed", f"validate.yml: step {key!r} was removed")
            continue
        for field in ("run", "if", "uses"):
            if base_step.get(field) != current_step.get(field):
                _finding(
                    findings,
                    "fail",
                    "workflow-step-changed",
                    f"validate.yml: step {key!r} {field} changed from {base_step.get(field)!r} "
                    f"to {current_step.get(field)!r}",
                )
        if current_step.get("continue-on-error", "false").lower() == "true" and base_step.get(
            "continue-on-error", "false"
        ).lower() != "true":
            _finding(findings, "fail", "workflow-continue-on-error", f"validate.yml: step {key!r} now continues on error")
    for key in sorted(set(current_steps) - set(base_steps)):
        _finding(findings, "review", "workflow-step-added", f"validate.yml: new step {key!r}")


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


def check_repository(root: Path, baseline: dict, ref_label: str = BASELINE_FILENAME) -> list[dict]:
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

    recorded_head = baseline.get("head_commit_at_generation")
    if recorded_head:
        inside = _git(root, ["rev-parse", "--is-inside-work-tree"])
        if inside is None or inside.returncode != 0 or inside.stdout.strip() != "true":
            _finding(
                findings,
                "review",
                "history-check-skipped",
                f"git history is unavailable: skipped ancestry check for baseline commit {recorded_head[:12]}",
            )
        else:
            shallow = _git(root, ["rev-parse", "--is-shallow-repository"])
            if shallow is not None and shallow.returncode == 0 and shallow.stdout.strip() == "true":
                _finding(
                    findings,
                    "review",
                    "history-check-skipped",
                    f"shallow clone: skipped ancestry check for baseline commit {recorded_head[:12]}",
                )
            else:
                present = _git(root, ["cat-file", "-e", f"{recorded_head}^{{commit}}"])
                if present is None or present.returncode != 0:
                    _finding(
                        findings,
                        "fail",
                        "history-rewritten",
                        f"baseline commit {recorded_head[:12]} is missing from git history ({ref_label})",
                    )
                else:
                    ancestor = _git(root, ["merge-base", "--is-ancestor", recorded_head, "HEAD"])
                    if ancestor is not None and ancestor.returncode != 0:
                        _finding(
                            findings,
                            "fail",
                            "history-rewritten",
                            f"baseline commit {recorded_head[:12]} is not an ancestor of HEAD ({ref_label})",
                        )
    return findings


def _load_baseline(root: Path, baseline_path: Path, ref: str | None) -> tuple[dict | None, str | None]:
    if ref:
        shown = _git_show_file(root, ref, BASELINE_FILENAME)
        if shown is None:
            return None, f"could not read {BASELINE_FILENAME} from git ref {ref!r}"
        try:
            baseline = json.loads(shown)
        except json.JSONDecodeError as error:
            return None, f"{BASELINE_FILENAME} at {ref!r} is not valid JSON: {error}"
        extra: list[dict] = []
        if baseline_path.is_file():
            try:
                on_disk = json.loads(baseline_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return None, f"{baseline_path} is not valid JSON"
            if on_disk != baseline:
                extra.append({"severity": "fail", "code": "baseline-modified", "message": f"{BASELINE_FILENAME}: on-disk manifest differs from git ref {ref!r}"})
        if not FULL_SHA_RE.fullmatch(ref):
            _finding(
                extra,
                "review",
                "baseline-ref-movable",
                f"{ref!r} can be moved and now points to {_resolve_commit(root, ref)}; "
                "compare that with the full commit SHA you recorded, or pass the SHA itself",
            )
        baseline["_extra_findings"] = extra
        return baseline, None
    if not baseline_path.is_file():
        return None, f"baseline manifest not found: {baseline_path}"
    try:
        return json.loads(baseline_path.read_text(encoding="utf-8")), None
    except json.JSONDecodeError as error:
        return None, f"{baseline_path} is not valid JSON: {error}"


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
    arguments = parser.parse_args(argv)
    root = arguments.root.resolve()
    baseline_path = arguments.baseline or (root / BASELINE_FILENAME)

    if arguments.write_baseline:
        if arguments.baseline_ref:
            parser.error("--write-baseline cannot be combined with --baseline-ref")
        if baseline_path.is_file():
            try:
                existing = json.loads(baseline_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                print(f"Existing baseline is not valid JSON: {error}", file=sys.stderr)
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
        baseline = build_baseline(root)
        payload = json.dumps(baseline, indent=2, sort_keys=True) + "\n"
        baseline_path.write_text(payload, encoding="utf-8", newline="\n")
        print(f"Wrote {baseline_path} (sha256 {sha256_bytes(payload.encode('utf-8'))})")
        return 0

    baseline, error = _load_baseline(root, baseline_path, arguments.baseline_ref)
    if error is not None:
        print(error, file=sys.stderr)
        return 2
    assert baseline is not None
    ref_label = arguments.baseline_ref or str(baseline_path.name)
    findings = list(baseline.pop("_extra_findings", []))
    findings.extend(check_repository(root, baseline, ref_label=ref_label))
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
