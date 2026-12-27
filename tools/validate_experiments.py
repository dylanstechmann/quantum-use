#!/usr/bin/env python3
"""Validate the structure and consistency of the local experiment ledger.

This is a read-only structural check. It does not execute experiments, access a
network or quantum provider, or assess scientific validity, fairness, review
authenticity, or quantum advantage.
"""

from __future__ import annotations

import argparse
import errno
import os
import re
import stat
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from urllib.parse import unquote, urlsplit


__all__ = (
    "DECISIONS",
    "EXECUTION_TYPES",
    "REQUIRED_RECORD_FIELDS",
    "REQUIRED_RESULT_FIELDS",
    "REQUIRED_SECTIONS",
    "VERDICTS",
    "ExperimentReport",
    "FieldValue",
    "IndexEntry",
    "MetricRow",
    "ValidationIssue",
    "main",
    "parse_index",
    "parse_report",
    "validate_index",
    "validate_report",
    "validate_repository",
)


VERDICTS = (
    "planned",
    "worked-no-advantage",
    "helpful-in-project",
    "failed",
    "inconclusive",
)
EXECUTION_TYPES = (
    "ideal simulator",
    "noisy simulator",
    "classical GPU simulation",
    "physical QPU",
)
DECISIONS = (
    "adopt",
    "continue research",
    "defer",
    "stop",
)

REQUIRED_RECORD_FIELDS = (
    "ID",
    "Date (UTC)",
    "Project",
    "Project revision / commit",
    "Owner or agent contributors",
    "Human review",
    "Verdict",
)
REQUIRED_SECTIONS = (
    "Record",
    "Project question and hypothesis",
    "Method and execution",
    "Baseline and measurements",
    "Results",
    "Decision",
)
REQUIRED_RESULT_FIELDS = (
    "Execution outcome",
    "Task-validity outcome",
    "Comparison outcome",
    "Artifacts",
    "Limitations",
)

_QUESTION_FIELDS = (
    "Project task",
    "Current classical method",
    "Hypothesis",
    "Success threshold",
    "Why quantum is a candidate",
)
_METHOD_FIELDS = (
    "Algorithm / model",
    "Execution type",
    "Framework and version",
    "Provider, device, and device/calibration date",
    "Problem size",
    "Circuit details",
    "Input and evaluation data",
    "Reproduction command / notebook",
)
_DECISION_FIELDS = (
    "Project decision",
    "Reason",
    "What would change the decision",
    "Next step and owner",
)
_SECTION_FIELDS = {
    "Record": REQUIRED_RECORD_FIELDS,
    "Project question and hypothesis": _QUESTION_FIELDS,
    "Method and execution": _METHOD_FIELDS,
    "Results": REQUIRED_RESULT_FIELDS,
    "Decision": _DECISION_FIELDS,
}
_FIELD_EXPECTED_SECTION = {
    field: section
    for section, names in _SECTION_FIELDS.items()
    for field in names
}
_ALL_FIELDS = (
    REQUIRED_RECORD_FIELDS
    + _QUESTION_FIELDS
    + _METHOD_FIELDS
    + REQUIRED_RESULT_FIELDS
    + _DECISION_FIELDS
)
_ALL_FIELDS_SET = frozenset(_ALL_FIELDS)

_SCALAR_FIELDS = frozenset({
    "ID",
    "Date (UTC)",
    "Project",
    "Verdict",
    "Execution type",
    "Project decision",
})
_MULTILINE_FIELDS = _ALL_FIELDS_SET - _SCALAR_FIELDS

_EXECUTED_VERDICTS = frozenset({
    "worked-no-advantage",
    "helpful-in-project",
    "failed",
    "inconclusive",
})
_POSITIVE_VERDICTS = frozenset({
    "worked-no-advantage",
    "helpful-in-project",
})
_QPU_TIMED_VERDICTS = frozenset({
    "worked-no-advantage",
    "helpful-in-project",
    "inconclusive",
})

_POST_EXECUTION_FIELDS = frozenset(
    ("Reproduction command / notebook",) + _DECISION_FIELDS
)
_ALWAYS_SUBSTANTIVE_FIELDS = frozenset(
    (
        "Project",
        "Project revision / commit",
        "Owner or agent contributors",
        "Human review",
    )
    + _QUESTION_FIELDS
    + (
        "Algorithm / model",
        "Framework and version",
        "Problem size",
        "Circuit details",
        "Input and evaluation data",
    )
)

_RESULT_EVIDENCE_RULES = {
    "Execution outcome": (_EXECUTED_VERDICTS, "MISSING_EXECUTION_EVIDENCE"),
    "Limitations": (_EXECUTED_VERDICTS, "MISSING_LIMITATIONS"),
    "Task-validity outcome": (_POSITIVE_VERDICTS, "MISSING_TASK_VALIDITY"),
    "Comparison outcome": (_POSITIVE_VERDICTS, "MISSING_COMPARISON"),
    "Artifacts": (_POSITIVE_VERDICTS, "MISSING_ARTIFACTS"),
}

_METRIC_HEADER = (
    "Metric",
    "Quantum result",
    "Classical baseline",
    "Useful threshold",
    "Notes / uncertainty",
)
_INDEX_HEADER = ("ID", "Project", "Question", "Execution", "Verdict", "Report")
_INDEX_PLACEHOLDER = ("—", "—", "No experiment runs recorded", "—", "—", "—")
_REQUIRED_METRICS = (
    "Task quality / validity",
    "Wall-clock time (include queue time)",
    "Compute or provider cost",
    "Reliability / run-to-run variation",
)

_PLACEHOLDER_TOKENS = frozenset({
    "",
    "unknown",
    "—",
    "–",
    "-",
    "n/a",
    "na",
    "not applicable",
    "tbd",
    "todo",
})
_PLACEHOLDER_ANGLE_PATTERN = re.compile(r"^<[A-Za-z][A-Za-z0-9 _/\-]*>$")


def _normalize_prompt(text: str) -> str:
    return " ".join(text.replace("`", "").strip().lower().split())


_RAW_TEMPLATE_PROMPTS: dict[str, tuple[str, ...]] = {
    "Human review": (
        "not reviewed or name, scope, and reviewed revision",
    ),
    "Hypothesis": (
        "What specific capability might the quantum approach add?",
    ),
    "Success threshold": (
        "What measurable change would be useful to the project?",
    ),
    "Problem size": (
        "Include qubits, variables, constraints, active space, or other relevant dimensions.",
    ),
    "Circuit details": (
        "Depth, gates, shots, and compilation/transpilation details, as applicable.",
        "Depth, gates, shots (or annealing reads/num_reads), and compilation/transpilation details, as applicable.",
    ),
    "Input and evaluation data": (
        "Identify public or synthetic sources and immutable versions/hashes. Do not include sensitive data.",
    ),
    "Execution outcome": (
        "Did the job complete? What evidence supports this?",
    ),
    "Task-validity outcome": (
        "Was the answer correct and useful for the intended task?",
    ),
    "Comparison outcome": (
        "Did the quantum approach meet the pre-stated threshold against the baseline?",
    ),
    "Artifacts": (
        "Link code, raw results, plots, logs, and relevant project issue/PR/commit.",
    ),
    "Limitations": (
        "Include simulator assumptions, hardware noise, missing baselines, data limitations, and reproducibility gaps.",
    ),
    "Project decision": (
        "Adopt / continue research / defer / stop.",
        "adopt / continue research / defer / stop",
        "adopt / continue research / defer / stop (or unknown while planned)",
    ),
    "What would change the decision": (
        "State a concrete technical or project trigger.",
    ),
}
_TEMPLATE_PROMPTS: dict[str, frozenset[str]] = {
    field: frozenset(_normalize_prompt(prompt) for prompt in prompts)
    for field, prompts in _RAW_TEMPLATE_PROMPTS.items()
}

_SECTION_PATTERN = re.compile(r"^ {0,3}##[ \t]+(.*)$")
_TOP_FIELD_PATTERN = re.compile(
    r"^-[ \t]+\*\*(?P<name>[^*:]+?)(?::\*\*|\*\*[ \t]*:)[ \t]*(?P<value>.*)$"
)
_LIST_ITEM_PREFIX_PATTERN = re.compile(r"^(?:[-*+]|\d+[.)])[ \t]+")
_LIST_ITEM_MARKER_PATTERN = re.compile(r"^(?:[-*+]|\d{1,9}[.)])(?:[ \t]+|$)")
_EMPTY_LIST_MARKER_PATTERN = re.compile(r"^(?:[*+]|\d+[.)])$")
_BACKTICK_FENCE_PATTERN = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,})[^`]*$")
_TILDE_FENCE_PATTERN = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>~{3,}).*$")
_LINK_PATTERN = re.compile(
    r'^\[([^\]]+)\]\(([^()\s<>]+)(?:[ \t]+(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'))?\)$'
)
_SEPARATOR_PATTERN = re.compile(r"^:?-+:?$")
_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_FORMATTED_LABEL_PATTERN = re.compile(
    r"^(?:"
    r"\*\*(?P<b_in>[^*:]+?):\*\*"
    r"|\*\*(?P<b_out>[^*:]+?)\*\*[ \t]*:"
    r"|\*(?P<i_in>[^*:]+?):\*"
    r"|\*(?P<i_out>[^*:]+?)\*[ \t]*:"
    r"|`(?P<c>[^`:]+?)`[ \t]*:"
    r"|(?P<plain>[A-Za-z][A-Za-z0-9 /\-]*?):"
    r")(?P<ws>[ \t]*)(?P<val>.*)$"
)
_INLINE_EMPHASIS_PATTERN = re.compile(
    r"\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|`([^`\n]+)`"
)
_QPU_PROVIDER_LABELS = frozenset({"provider"})
_QPU_DEVICE_LABELS = frozenset({"device"})
_QPU_DATE_LABELS = frozenset({
    "calibration date",
    "run date",
    "device/calibration date",
    "device / calibration date",
    "device date",
    "calibration/run date",
    "calibration / run date",
    "calibration",
    "date",
})
_GPU_HARDWARE_LABELS = frozenset({
    "device",
    "gpu",
    "gpu model",
    "accelerator",
    "accelerator / gpu",
    "hardware",
    "processor",
})
_QPU_RECOGNIZED_LABELS = _QPU_PROVIDER_LABELS | _QPU_DEVICE_LABELS | _QPU_DATE_LABELS
_GPU_RECOGNIZED_LABELS = _QPU_RECOGNIZED_LABELS | _GPU_HARDWARE_LABELS

_POS_INT = (
    r"(?:"
    r"[1-9][0-9]*[eE]\+?[0-9]+"
    r"|[1-9][0-9]{0,2}(?:,[0-9]{3})+"
    r"|[1-9][0-9]{0,2}(?:_[0-9]{3})+"
    r"|[1-9][0-9]*"
    r")"
)
_NUM_BEFORE = r"(?<![0-9A-Za-z_.,+-])"
_INT_AFTER = r"(?![0-9A-Za-z_]|[.,][0-9])"
_SHOT_FLEX_UNIT = r"(?:num_shots|num_reads|(?:shots?|reads?)[ \t]+count|shots)"
_SHOT_COLON_UNIT = r"(?:reads|shot|read)"
_SHOT_QUALIFIER_SINGLE = (
    r"(?:"
    r"(?:[ \t]+per[ \t]+|/)[A-Za-z][A-Za-z0-9_-]*"
    r"|[ \t]*\([^()\n]{1,40}\)"
    r")?"
)
_SHOT_QUALIFIER = (
    r"(?:"
    r"(?:[ \t]+per[ \t]+|/)[A-Za-z][A-Za-z0-9_-]*(?:[ \t]+[A-Za-z][A-Za-z0-9_-]*){0,3}"
    r"|[ \t]*\([^()\n]{1,40}\)"
    r")?"
)
_SHOT_APPROX = r"(?:(?:~|≈|<=?|>=?|≤|≥)[ \t]*)?"
_SHOTS_AFTER_PLURAL_PATTERN = re.compile(
    rf"\b{_SHOT_FLEX_UNIT}(?:{_SHOT_QUALIFIER}[ \t]*[:=][ \t]*|{_SHOT_QUALIFIER_SINGLE}[ \t]+){_SHOT_APPROX}{_NUM_BEFORE}{_POS_INT}{_INT_AFTER}",
    re.IGNORECASE,
)
_SHOTS_AFTER_SINGULAR_PATTERN = re.compile(
    rf"\b{_SHOT_COLON_UNIT}{_SHOT_QUALIFIER}[ \t]*[:=][ \t]*{_SHOT_APPROX}{_NUM_BEFORE}{_POS_INT}{_INT_AFTER}",
    re.IGNORECASE,
)
_SHOTS_BEFORE_PATTERN = re.compile(
    rf"{_NUM_BEFORE}{_POS_INT}{_INT_AFTER}(?:[ \t]+|-)"
    r"(?:"
    r"num_shots|num_reads|shots?(?!-)"
    r"|reads(?!-)(?![ \t]+(?:the|a|an|from|in|into|of|to|out)\b)"
    r"|read(?!-)(?=[ \t]*(?:$|[^A-Za-z0-9_ \t])|[ \t]+(?:per|total|each)\b)"
    r")\b",
    re.IGNORECASE,
)

_TIME_SCALAR = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_TIME_RANGE = rf"{_TIME_SCALAR}(?:[ \t]*(?:[-–]|±|\+/-)[ \t]*{_TIME_SCALAR})?"
_TIME_UNIT = r"(?:ns|us|µs|μs|ms|secs?|seconds?|s|mins?|minutes?|m|hrs?|hours?|h|days?|d)(?![A-Za-z0-9_])"
_TIME_UNIT_COMPACT = r"(?:hrs?|hours?|h|mins?|minutes?|m|secs?|seconds?|s|ms|us|µs|μs|ns|days?|d)"
_COMPOUND_DURATION = rf"[0-9]+(?:\.[0-9]+)?{_TIME_UNIT_COMPACT}(?:[ \t]*[0-9]+(?:\.[0-9]+)?{_TIME_UNIT_COMPACT}){{1,2}}(?![A-Za-z0-9_])"
_CLOCK_CORE = r"[0-9]{1,2}:[0-5][0-9](?::[0-5][0-9](?:\.[0-9]+)?)?"
_WALL_CLOCK_SUFFIX = (
    rf"(?:[ \t]*(?:[-–]|to)[ \t]*{_CLOCK_CORE})?"
    r"[ \t]*(?:"
    r"(?:\([ \t]*)?(?:a\.?m\.?|p\.?m\.?|utc|gmt|est(?!\.)|edt|et|cst|cdt|ct|mst|mdt|mt|pst|pdt|pt|cet|cest|bst|ist|jst)(?![A-Za-z0-9_])"
    r"|z(?![A-Za-z0-9_-])"
    r"|[+-][0-2][0-9](?::?[0-5][0-9])?(?![0-9A-Za-z_])"
    r")"
)
_CLOCK_DURATION = (
    rf"{_CLOCK_CORE}"
    rf"(?![0-9A-Za-z_:-]|\.[0-9]|{_WALL_CLOCK_SUFFIX})"
)
_DURATION = rf"(?:(?:~|≈|<=?|>=?|≤|≥)[ \t]*)?{_NUM_BEFORE}(?:{_CLOCK_DURATION}|{_COMPOUND_DURATION}|{_TIME_RANGE}[ \t]*{_TIME_UNIT})"
_QUEUE_WORD_AFTER = r"(?:queue(?:[ \t]+(?:wait(?:[ \t]+time)?|delay|time))?|queued(?:[ \t]+(?:time|for))?|queue?ing(?:[ \t]+time)?)"
_QUEUE_WORD_BEFORE = r"(?:queue(?:[ \t]+(?:wait(?:[ \t]+time)?|delay|time))?|queued(?:[ \t]+time)?|queue?ing(?:[ \t]+time)?)"
_QUEUE_STAT_WORD = r"(?:median|mean|avg|average|min|max|p50|p90|p95|p99|total|est\.?|estimated|approx\.?)"
_QUEUE_QUALIFIER = rf"(?:[ \t]*\([^()\n]{{1,30}}\)|[ \t]+{_QUEUE_STAT_WORD})?"
_QUEUE_QUALIFIER_INNER = rf"(?:\([^()\n]{{1,30}}\)|{_QUEUE_STAT_WORD}(?![A-Za-z0-9_]))"
_QUEUE_SEP = r"(?:[ \t]*[:=][ \t]*|[ \t]+(?:was|is|of)[ \t]+|[ \t]+)"
_QUEUE_AFTER_PATTERN = re.compile(
    rf"\b{_QUEUE_WORD_AFTER}{_QUEUE_QUALIFIER}{_QUEUE_SEP}{_DURATION}",
    re.IGNORECASE,
)
_QUEUE_MISSING_TERM = (
    r"(?:"
    r"unknown|n/a|na|tbd|todo|none|excluded|omitted|unavailable|missing"
    r"|not[ \t]+(?:recorded|measured|available|included|reported|tracked|captured|logged|known|applicable|provided)"
    r")"
)
_QUEUE_CLOCK_APPROX = rf"(?:(?:~|≈|<=?|>=?|≤|≥)[ \t]*)?{_CLOCK_CORE}{_WALL_CLOCK_SUFFIX}"
_QUEUE_BEFORE_PATTERN = re.compile(
    rf"{_DURATION}[ \t]+(?:in[ \t]+(?:the[ \t]+)?)?{_QUEUE_WORD_BEFORE}\b"
    r"(?![ \t]*(?:(?:wait(?:[ \t]+time)?|delay|time)\b[ \t]*)?"
    r"(?:"
    rf"\([ \t]*{_QUEUE_MISSING_TERM}[ \t]*\)"
    rf"|(?:{_QUEUE_QUALIFIER_INNER}[ \t]*)?[:=][ \t]*(?:\([ \t]*{_QUEUE_MISSING_TERM}[ \t]*\)|{_QUEUE_MISSING_TERM}\b|—|–|-|<|{_QUEUE_CLOCK_APPROX})"
    rf"|(?:{_QUEUE_QUALIFIER_INNER}[ \t]+)?(?:(?:is|was|of)[ \t]+|[-–—][ \t]+)?(?:{_QUEUE_MISSING_TERM}\b|{_QUEUE_CLOCK_APPROX})"
    r"))",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FieldValue:
    value: str
    line: int


@dataclass(frozen=True)
class MetricRow:
    name: str
    quantum: str
    classical: str
    threshold: str
    notes: str
    line: int


@dataclass(frozen=True)
class ExperimentReport:
    path: Path
    fields: Mapping[str, FieldValue]
    sections: Mapping[str, int]
    metric_rows: tuple[MetricRow, ...]

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        object.__setattr__(self, "sections", MappingProxyType(dict(self.sections)))
        object.__setattr__(self, "metric_rows", tuple(self.metric_rows))


@dataclass(frozen=True)
class IndexEntry:
    id: str
    project: str
    question: str
    execution: str
    verdict: str
    report_target: str
    line: int
    report_linked: bool = False
    invalid_link: bool = False


def _escape_diagnostic_text(text: str) -> str:
    if text.isprintable():
        return text
    out: list[str] = []
    for ch in text:
        if ch.isprintable():
            out.append(ch)
        else:
            code = ord(ch)
            if code < 0x100:
                out.append(f"\\x{code:02x}")
            elif code < 0x10000:
                out.append(f"\\u{code:04x}")
            else:
                out.append(f"\\U{code:08x}")
    return "".join(out)


def _preview(text: str, limit: int = 120) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    line: int
    code: str
    message: str

    def __str__(self):
        return f"{_escape_diagnostic_text(self.path)}:{self.line}: {self.code}: {_escape_diagnostic_text(self.message)}"


def _issue(path, line, code, message):
    return ValidationIssue(str(path), int(line), code, message)


def _unwrap_inline_code(value: str) -> str:
    """Strip one matching inline-code backtick span when it wraps the whole value."""
    stripped = value.strip()
    if not stripped.startswith("`") or not stripped.endswith("`"):
        return stripped
    if not stripped.strip("`"):
        return ""
    ticks = len(stripped) - len(stripped.lstrip("`"))
    delim = "`" * ticks
    if len(stripped) >= 2 * ticks and stripped.endswith(delim):
        inner = stripped[ticks:-ticks]
        if delim not in inner and not inner.startswith("`") and not inner.endswith("`"):
            return inner.strip()
    return stripped


def _strip_all_inline_code(value: str) -> str:
    """Repeatedly unwrap whole-value inline-code and bold/italic spans (bounded)."""
    current = value.strip()
    for _ in range(16):
        unwrapped = _unwrap_inline_code(current)
        if unwrapped == current:
            if not current.strip("*"):
                return ""
            if len(current) >= 4 and current.startswith("**") and current.endswith("**") and "**" not in current[2:-2]:
                unwrapped = current[2:-2].strip()
            elif (
                len(current) >= 2
                and current.startswith("*")
                and current.endswith("*")
                and not current.startswith("**")
                and "*" not in current[1:-1]
            ):
                unwrapped = current[1:-1].strip()
        if unwrapped == current:
            return current
        current = unwrapped
    return current


def _strip_inline_emphasis(text: str) -> str:
    """Strip inline Markdown bold, italic, and backtick markers for token matching."""
    return _INLINE_EMPHASIS_PATTERN.sub(
        lambda m: m.group(1) if m.group(1) is not None else (m.group(2) if m.group(2) is not None else m.group(3)),
        text,
    )


def _strip_bullet_line(line: str) -> str:
    stripped = line.strip()
    if stripped == "-":
        return "-"
    if _EMPTY_LIST_MARKER_PATTERN.fullmatch(stripped):
        return ""
    stripped = _LIST_ITEM_PREFIX_PATTERN.sub("", stripped, count=1).strip()
    if _EMPTY_LIST_MARKER_PATTERN.fullmatch(stripped):
        return ""
    return stripped


def _is_single_missing(value: str) -> bool:
    token = _strip_all_inline_code(value).lower()
    return token in _PLACEHOLDER_TOKENS or bool(_PLACEHOLDER_ANGLE_PATTERN.fullmatch(token))


def _is_missing_value(value: str) -> bool:
    items = [_strip_bullet_line(line) for line in value.splitlines()]
    non_empty = [item for item in items if item]
    return not non_empty or all(_is_single_missing(item) for item in non_empty)


def _is_unknown_value(value: str) -> bool:
    items = [_strip_bullet_line(line) for line in value.splitlines()]
    non_empty = [item for item in items if item]
    return bool(non_empty) and all(_unwrap_inline_code(item).lower() == "unknown" for item in non_empty)


def _is_blank_value(value: str) -> bool:
    items = [_strip_bullet_line(line) for line in value.splitlines()]
    return not any(_strip_all_inline_code(item) for item in items)


def _is_template_prompt(field_name: str, value: str) -> bool:
    prompts = _TEMPLATE_PROMPTS.get(field_name)
    if not prompts:
        return False
    if _normalize_prompt(value) in prompts:
        return True
    items = [_strip_bullet_line(line) for line in value.splitlines()]
    non_empty = [item for item in items if item]
    if non_empty and all(_normalize_prompt(item) in prompts for item in non_empty):
        return True
    return False


def _is_valid_iso_date(value: str) -> bool:
    token = _unwrap_inline_code(value)
    if not _ISO_DATE_PATTERN.fullmatch(token):
        return False
    try:
        parsed = datetime.strptime(token, "%Y-%m-%d")
    except ValueError:
        return False
    return parsed.strftime("%Y-%m-%d") == token


def _match_fence_open(line: str) -> tuple[str, int, int] | None:
    """Return (fence_char, fence_len, indent_width) if line opens a fenced code block."""
    match = _BACKTICK_FENCE_PATTERN.match(line) or _TILDE_FENCE_PATTERN.match(line)
    if not match:
        return None
    indent = match.group("indent")
    fence = match.group("fence")
    indent_width = len(indent.expandtabs(4))
    return fence[0], len(fence), indent_width


def _is_fence_close(line: str, fence_char: str, fence_len: int, max_indent: int) -> bool:
    leading = len(line) - len(line.lstrip(" \t"))
    indent_width = len(line[:leading].expandtabs(4))
    if indent_width > max_indent:
        return False
    stripped = line.strip()
    return (
        len(stripped) >= fence_len
        and stripped.startswith(fence_char * fence_len)
        and set(stripped) == {fence_char}
    )


def _parse_table_row(line: str) -> tuple[tuple[str, ...] | None, bool]:
    """Parse a pipe-delimited Markdown table row, unescaping '\\|' to '|'.

    Returns (cells, is_table_candidate):
    - (None, False): line is indented >= 4 spaces (indented code block) or does not start with '|'.
    - (None, True): line starts with '|' but is unterminated or malformed.
    - (cells, True): properly delimited cell tuple.
    """
    leading = len(line) - len(line.lstrip(" \t"))
    if len(line[:leading].expandtabs(4)) >= 4:
        return None, False
    stripped = line.strip()
    if not stripped.startswith("|"):
        return None, False

    cells = []
    current = []
    i = 1
    n = len(stripped)
    closed = False

    while i < n:
        ch = stripped[i]
        if ch == "\\":
            j = i
            while j < n and stripped[j] == "\\":
                j += 1
            count = j - i
            if j < n and stripped[j] == "|":
                if count % 2 == 1:
                    if count > 1:
                        current.append("\\" * (count - 1))
                    current.append("|")
                    i = j + 1
                    continue
                current.append("\\" * count)
                i = j
                continue
            current.append("\\" * count)
            i = j
            continue
        if ch == "|":
            cells.append("".join(current).strip())
            current = []
            if i == n - 1:
                closed = True
            i += 1
            continue
        current.append(ch)
        i += 1

    if not closed or not cells:
        return None, True
    return tuple(cells), True


def _is_separator(cells) -> bool:
    return bool(cells) and all(_SEPARATOR_PATTERN.fullmatch(cell) for cell in cells)


def _is_auxiliary_table(block: list[tuple[int, tuple[str, ...] | None]]) -> bool:
    if len(block) < 2:
        return False
    header_cells = block[0][1]
    sep_cells = block[1][1]
    if header_cells is None or sep_cells is None:
        return False
    if _is_separator(header_cells) or not _is_separator(sep_cells):
        return False
    width = len(header_cells)
    if width == 0 or len(sep_cells) != width:
        return False
    for _, row_cells in block[2:]:
        if row_cells is None or _is_separator(row_cells) or len(row_cells) != width:
            return False
    return True


_MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB safety ceiling for Markdown ledger files
_READ_CHUNK_BYTES = 65536


def _read_text(path: Path, display_path: str):
    try:
        pre_st = path.lstat()
    except OSError as error:
        return None, _issue(display_path, 0, "READ_ERROR", f"cannot read UTF-8 file: {error}")
    if _is_symlink_or_junction(path, pre_st) or not stat.S_ISREG(pre_st.st_mode):
        return None, _issue(display_path, 0, "READ_ERROR", "cannot read UTF-8 file: not a regular file")

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as error:
        return None, _issue(display_path, 0, "READ_ERROR", f"cannot read UTF-8 file: {error}")

    chunks: list[bytes] = []
    total = 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, _issue(display_path, 0, "READ_ERROR", "cannot read UTF-8 file: not a regular file")
        if st.st_size > _MAX_FILE_BYTES:
            return None, _issue(display_path, 0, "READ_ERROR", f"cannot read UTF-8 file: exceeds {_MAX_FILE_BYTES} bytes")
        while total <= _MAX_FILE_BYTES:
            chunk = os.read(fd, min(_READ_CHUNK_BYTES, _MAX_FILE_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError as error:
        return None, _issue(display_path, 0, "READ_ERROR", f"cannot read UTF-8 file: {error}")
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    if total > _MAX_FILE_BYTES:
        return None, _issue(display_path, 0, "READ_ERROR", f"cannot read UTF-8 file: exceeds {_MAX_FILE_BYTES} bytes")
    try:
        return b"".join(chunks).decode("utf-8-sig"), None
    except UnicodeError as error:
        return None, _issue(display_path, 0, "READ_ERROR", f"cannot read UTF-8 file: {error}")


def _extract_expected_table_rows(
    block: list[tuple[int, tuple[str, ...] | None]],
    expected_header: tuple[str, ...],
    header_seen: bool,
    row_code: str,
    dup_header_code: str,
    table_label: str,
    row_noun: str,
    col_word: str,
    display: str,
    issues: list[ValidationIssue],
) -> tuple[bool, list[tuple[int, tuple[str, ...]]]]:
    """Validate one contiguous Markdown table block and return valid data rows."""
    if not block:
        return header_seen, []

    has_expected_header = any(cells == expected_header for _, cells in block)
    if not has_expected_header:
        if _is_auxiliary_table(block):
            return header_seen, []
        for line_no, cells in block:
            if cells is None:
                issues.append(_issue(display, line_no, row_code, "unterminated Markdown table row"))
            elif _is_separator(cells):
                issues.append(_issue(display, line_no, row_code, f"unexpected Markdown separator row without a valid {table_label} table header"))
            elif not header_seen:
                issues.append(_issue(display, line_no, row_code, f"{row_noun} row precedes the required table header"))
            else:
                issues.append(_issue(display, line_no, row_code, "malformed or stray Markdown table row"))
        return header_seen, []

    valid_rows: list[tuple[int, tuple[str, ...]]] = []
    in_expected_table = False
    expect_separator = False
    last_index = len(block) - 1

    for idx, (line_no, cells) in enumerate(block):
        if cells == expected_header:
            if expect_separator:
                issues.append(_issue(display, block[idx - 1][0], row_code, f"{table_label} table header must be followed by a {col_word}-column Markdown separator row"))
            if header_seen:
                issues.append(_issue(display, line_no, dup_header_code, f"duplicate {table_label} table header"))
            header_seen = True
            in_expected_table = True
            expect_separator = True
            if idx == last_index:
                issues.append(_issue(display, line_no, row_code, f"{table_label} table header must be followed by a {col_word}-column Markdown separator row"))
            continue

        if not in_expected_table:
            if cells is None:
                issues.append(_issue(display, line_no, row_code, "unterminated Markdown table row"))
            else:
                issues.append(_issue(display, line_no, row_code, f"{row_noun} row precedes the required table header"))
            continue

        if expect_separator:
            expect_separator = False
            if cells is None:
                issues.append(_issue(display, line_no, row_code, f"unterminated {table_label} table separator row"))
                continue
            if _is_separator(cells):
                if len(cells) != len(expected_header):
                    issues.append(_issue(display, line_no, row_code, f"{table_label} table separator row must have {col_word} columns"))
                continue
            issues.append(_issue(display, line_no, row_code, f"{table_label} table header must be followed by a {col_word}-column Markdown separator row"))
            # Fall through to validate this line as a data row.

        if cells is None:
            issues.append(_issue(display, line_no, row_code, "unterminated Markdown table row"))
            continue
        if _is_separator(cells):
            issues.append(_issue(display, line_no, row_code, f"unexpected Markdown separator row inside {table_label} table"))
            continue
        if len(cells) != len(expected_header):
            issues.append(_issue(display, line_no, row_code, f"{table_label} rows must have {col_word} columns"))
            continue

        valid_rows.append((line_no, cells))

    return header_seen, valid_rows


def _flush_metric_block(
    block: list[tuple[int, tuple[str, ...] | None]],
    display: str,
    metric_header_seen: bool,
    metric_names: set[str],
    metric_rows: list[MetricRow],
    issues: list[ValidationIssue],
) -> bool:
    metric_header_seen, valid_rows = _extract_expected_table_rows(
        block,
        _METRIC_HEADER,
        metric_header_seen,
        "INVALID_METRIC_ROW",
        "DUPLICATE_METRIC_TABLE",
        "baseline",
        "metric",
        "five",
        display,
        issues,
    )
    for line_no, cells in valid_rows:
        row = MetricRow(*cells, line_no)
        if row.name in metric_names:
            issues.append(_issue(display, line_no, "DUPLICATE_METRIC_ROW", f"duplicate metric row {_preview(row.name)!r}"))
            continue
        metric_names.add(row.name)
        metric_rows.append(row)
    return metric_header_seen


def _strip_trailing_atx_hashes(heading: str) -> str:
    """Strip an optional CommonMark closing '#' sequence in linear time."""
    stripped = heading.strip()
    if not stripped:
        return ""
    without_hashes = stripped.rstrip("#")
    if without_hashes != stripped and without_hashes and without_hashes[-1] in (" ", "\t"):
        return without_hashes.rstrip(" \t").strip()
    return stripped


def _list_item_content_indent(line: str, leading: int, marker_match: re.Match[str]) -> int:
    raw_marker = marker_match.group(0).rstrip(" \t")
    marker_end_col = len(line[: leading + len(raw_marker)].expandtabs(4))
    content_col = len(line[: leading + len(marker_match.group(0))].expandtabs(4))
    if content_col == marker_end_col or content_col - marker_end_col > 4:
        return marker_end_col + 1
    return content_col


def _top_field_content_indent(line: str) -> int:
    marker_match = _LIST_ITEM_PREFIX_PATTERN.match(line)
    if marker_match is None:
        return 2
    return _list_item_content_indent(line, 0, marker_match)


def parse_report(path, display_path=None):
    """Return the parsed report and non-fatal Markdown parsing issues.

    Requires a regular non-symlink UTF-8 file up to 10 MiB; otherwise returns
    an empty report and a READ_ERROR issue.
    """
    path = Path(path)
    display = path.name if display_path is None else str(display_path)
    text, error = _read_text(path, display)
    if error is not None:
        return ExperimentReport(path, {}, {}, ()), [error]

    raw_fields: dict[str, tuple[int, list[str]]] = {}
    sections: dict[str, int] = {}
    metric_rows: list[MetricRow] = []
    issues: list[ValidationIssue] = []

    current_section: str | None = None
    active_field: str | None = None
    container_indents: list[int] = []
    metric_header_seen = False
    metric_names: set[str] = set()
    table_block: list[tuple[int, tuple[str, ...] | None]] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_in_active_field = False
    fence_max_close_indent = 3

    def close_active_field():
        nonlocal active_field
        active_field = None
        container_indents.clear()

    def flush_table():
        nonlocal metric_header_seen
        if table_block:
            metric_header_seen = _flush_metric_block(
                table_block,
                display,
                metric_header_seen,
                metric_names,
                metric_rows,
                issues,
            )
            table_block.clear()

    for line_number, line in enumerate(text.splitlines(), 1):
        if in_fence:
            if _is_fence_close(line, fence_char, fence_len, fence_max_close_indent):
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_in_active_field = False
                fence_max_close_indent = 3
            elif fence_in_active_field and active_field is not None:
                stripped = line.strip()
                if stripped:
                    raw_fields[active_field][1].append(stripped)
            continue

        fence_open = _match_fence_open(line)
        if fence_open is not None:
            cand_char, cand_len, indent_width = fence_open
            if active_field is not None and container_indents and indent_width >= container_indents[0]:
                while len(container_indents) > 1 and indent_width < container_indents[-1]:
                    container_indents.pop()
                active_indent = container_indents[-1]
                if active_indent <= indent_width <= active_indent + 3:
                    flush_table()
                    in_fence = True
                    fence_char = cand_char
                    fence_len = cand_len
                    fence_in_active_field = True
                    fence_max_close_indent = active_indent + 3
                    continue
            elif indent_width <= 3:
                flush_table()
                in_fence = True
                fence_char = cand_char
                fence_len = cand_len
                close_active_field()
                fence_in_active_field = False
                fence_max_close_indent = 3
                continue

        if current_section == "Baseline and measurements":
            cells, is_candidate = _parse_table_row(line)
            if is_candidate:
                close_active_field()
                table_block.append((line_number, cells))
                continue
            flush_table()

        section_match = _SECTION_PATTERN.match(line)
        if section_match:
            close_active_field()
            name = _strip_trailing_atx_hashes(section_match.group(1))
            if not name or set(name) == {"#"}:
                continue
            if name in sections:
                issues.append(_issue(display, line_number, "DUPLICATE_SECTION", f"duplicate section {_preview(name)!r}"))
            else:
                sections[name] = line_number
            current_section = name
            continue

        field_match = _TOP_FIELD_PATTERN.match(line)
        if field_match:
            name = field_match.group("name").strip()
            value = (field_match.group("value") or "").strip()
            if name in _ALL_FIELDS_SET:
                expected_section = _FIELD_EXPECTED_SECTION[name]
                if current_section != expected_section:
                    actual = repr(_preview(current_section)) if current_section is not None else "before any section"
                    issues.append(
                        _issue(
                            display,
                            line_number,
                            "WRONG_SECTION",
                            f"field {name!r} must appear under section {expected_section!r}, not {actual}",
                        )
                    )
                if name in raw_fields:
                    issues.append(_issue(display, line_number, "DUPLICATE_FIELD", f"duplicate field {name!r}"))
                    close_active_field()
                else:
                    parts = [value] if value else []
                    raw_fields[name] = (line_number, parts)
                    if name in _MULTILINE_FIELDS:
                        active_field = name
                        container_indents = [_top_field_content_indent(line)]
                    else:
                        close_active_field()
            else:
                # Non-schema top-level bold bullet: allowed prose, terminates any open schema field.
                close_active_field()
            continue

        if not line.strip():
            continue

        leading = len(line) - len(line.lstrip(" \t"))
        indent_width = len(line[:leading].expandtabs(4))
        if active_field is not None and container_indents and indent_width >= container_indents[0]:
            while len(container_indents) > 1 and indent_width < container_indents[-1]:
                container_indents.pop()
            stripped = line.strip()
            sub_bullet = _LIST_ITEM_MARKER_PATTERN.match(stripped)
            if sub_bullet and indent_width <= container_indents[-1] + 3:
                container_indents.append(_list_item_content_indent(line, leading, sub_bullet))
            raw_fields[active_field][1].append(stripped)
            continue

        # Any other non-continuation line (unindented or shallower than field indent) closes active field.
        close_active_field()

    flush_table()

    fields = {
        name: FieldValue("\n".join(parts), line_no)
        for name, (line_no, parts) in raw_fields.items()
    }
    return ExperimentReport(path, fields, sections, tuple(metric_rows)), issues


def _is_placeholder(entry: IndexEntry) -> bool:
    return (
        not entry.report_linked
        and not entry.invalid_link
        and (
            entry.id,
            entry.project,
            entry.question,
            entry.execution,
            entry.verdict,
            entry.report_target,
        )
        == _INDEX_PLACEHOLDER
    )


def _flush_index_block(
    block: list[tuple[int, tuple[str, ...] | None]],
    display: str,
    header_seen: bool,
    rows_seen: set[tuple[str, ...]],
    ids_seen: set[str],
    entries: list[IndexEntry],
    issues: list[ValidationIssue],
) -> bool:
    header_seen, valid_rows = _extract_expected_table_rows(
        block,
        _INDEX_HEADER,
        header_seen,
        "INVALID_INDEX_ROW",
        "DUPLICATE_INDEX_HEADER",
        "index",
        "index",
        "six",
        display,
        issues,
    )
    for line_no, cells in valid_rows:
        is_exact_placeholder = cells == _INDEX_PLACEHOLDER
        if not is_exact_placeholder:
            if cells in rows_seen:
                issues.append(_issue(display, line_no, "DUPLICATE_INDEX_ROW", "duplicate index row"))
            rows_seen.add(cells)
        link_match = _LINK_PATTERN.fullmatch(cells[5])
        raw_id = cells[0]
        norm_id = raw_id if is_exact_placeholder else _unwrap_inline_code(raw_id)
        norm_project = cells[1] if is_exact_placeholder else _unwrap_inline_code(cells[1])
        question = cells[2]
        norm_execution = cells[3] if is_exact_placeholder else _unwrap_inline_code(cells[3])
        norm_verdict = cells[4] if is_exact_placeholder else _unwrap_inline_code(cells[4])

        invalid_link = False
        report_linked = link_match is not None
        if link_match is not None:
            target = link_match.group(2).strip()
            link_label = _unwrap_inline_code(link_match.group(1).strip())
            if norm_id and link_label != norm_id:
                issues.append(_issue(display, line_no, "INDEX_LINK_MISMATCH", "report link label must exactly match the index ID"))
        else:
            target = cells[5]
            if not is_exact_placeholder:
                invalid_link = True
                issues.append(
                    _issue(
                        display,
                        line_no,
                        "INVALID_REPORT_LINK",
                        "report cell must be one Markdown link without unencoded spaces (optional quoted title allowed), or the empty-ledger em dash",
                    )
                )

        entry = IndexEntry(
            norm_id,
            norm_project,
            question,
            norm_execution,
            norm_verdict,
            target,
            line_no,
            report_linked=report_linked,
            invalid_link=invalid_link,
        )
        entries.append(entry)

        if not is_exact_placeholder and _is_missing_value(entry.question):
            issues.append(_issue(display, line_no, "EMPTY_INDEX_QUESTION", "index question must contain a substantive question, not be blank or a placeholder"))

        if not entry.id:
            issues.append(_issue(display, line_no, "INVALID_INDEX_ROW", "index ID must be nonempty"))
        elif entry.id == "—":
            if not _is_placeholder(entry):
                issues.append(_issue(display, line_no, "INVALID_PLACEHOLDER", "em-dash ID is only valid in the empty-ledger placeholder"))
        else:
            if entry.id in ids_seen:
                issues.append(_issue(display, line_no, "DUPLICATE_INDEX_ID", f"duplicate index ID {_preview(entry.id)!r}"))
            ids_seen.add(entry.id)

    return header_seen


def parse_index(path, display_path=None):
    """Return six-column index entries, including an em-dash placeholder.

    Requires a regular non-symlink UTF-8 file up to 10 MiB; otherwise returns
    an empty entry list and a READ_ERROR issue.
    """
    path = Path(path)
    display = path.name if display_path is None else str(display_path)
    text, error = _read_text(path, display)
    if error is not None:
        return [], [error]

    entries: list[IndexEntry] = []
    issues: list[ValidationIssue] = []
    rows_seen: set[tuple[str, ...]] = set()
    ids_seen: set[str] = set()
    header_seen = False
    table_block: list[tuple[int, tuple[str, ...] | None]] = []

    in_fence = False
    fence_char = ""
    fence_len = 0

    def flush_table():
        nonlocal header_seen
        if table_block:
            header_seen = _flush_index_block(
                table_block,
                display,
                header_seen,
                rows_seen,
                ids_seen,
                entries,
                issues,
            )
            table_block.clear()

    for line_number, line in enumerate(text.splitlines(), 1):
        if in_fence:
            if _is_fence_close(line, fence_char, fence_len, 3):
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue

        fence_open = _match_fence_open(line)
        if fence_open is not None:
            cand_char, cand_len, indent_width = fence_open
            if indent_width <= 3:
                flush_table()
                in_fence = True
                fence_char = cand_char
                fence_len = cand_len
                continue

        cells, is_candidate = _parse_table_row(line)
        if is_candidate:
            table_block.append((line_number, cells))
            continue
        flush_table()

    flush_table()

    if not header_seen:
        issues.append(_issue(display, 0, "MISSING_INDEX_HEADER", "missing six-column experiment index header"))
    return entries, issues


def _field(report: ExperimentReport, name: str) -> FieldValue | None:
    return report.fields.get(name)


def _value(report: ExperimentReport, name: str) -> str:
    field = _field(report, name)
    return field.value if field is not None else ""


def _normalized_value(report: ExperimentReport, name: str) -> str:
    return _unwrap_inline_code(_value(report, name))


def _line(report: ExperimentReport, name: str) -> int:
    field = _field(report, name)
    if field is not None:
        return field.line
    expected = _FIELD_EXPECTED_SECTION.get(name, "Record")
    return report.sections.get(expected, report.sections.get("Record", 0))


def _metrics(report: ExperimentReport) -> dict[str, MetricRow]:
    return {row.name: row for row in report.metric_rows}


def _split_metadata_components(value: str) -> list[str]:
    unwrapped = _strip_all_inline_code(value)
    lines = unwrapped.splitlines()
    if len(lines) <= 1:
        cleaned = unwrapped.strip()
        if cleaned.endswith(";") and not cleaned.endswith(";;"):
            cleaned = cleaned[:-1].strip()
        return [component.strip() for component in cleaned.split(";")]
    components: list[str] = []
    for raw_line in lines:
        cleaned = _strip_bullet_line(raw_line)
        if not cleaned:
            continue
        if cleaned.endswith(";") and not cleaned.endswith(";;"):
            cleaned = cleaned[:-1].strip()
        if cleaned:
            components.extend(part.strip() for part in cleaned.split(";"))
    return components


def _extract_label(
    component: str,
    known_labels: frozenset[str],
    allow_unknown_labels: bool,
) -> tuple[str, str] | None:
    normalized = _strip_all_inline_code(component)
    match = _FORMATTED_LABEL_PATTERN.match(normalized)
    if not match:
        return None
    raw_label = (
        match.group("b_in")
        or match.group("b_out")
        or match.group("i_in")
        or match.group("i_out")
        or match.group("c")
        or match.group("plain")
        or ""
    )
    sep_ws = match.group("ws")
    val = match.group("val").strip()
    if val.startswith("//"):
        return None
    label = " ".join(raw_label.lower().split())
    if label in known_labels:
        return label, val
    # Unrecognized labels require whitespace, an empty value, or a missing/placeholder value
    # so colon-delimited identifiers such as AWS ARNs remain excluded.
    if allow_unknown_labels and (bool(sep_ws) or not val or _is_missing_value(val)):
        return label, val
    return None


def _collect_labeled_dates(
    parsed_labels: list[tuple[str, str] | None],
) -> tuple[list[str], bool]:
    cal_dates: list[str] = []
    seen_date_labels: set[str] = set()
    duplicate_date_label = False
    for item in parsed_labels:
        if item is None or item[0] not in _QPU_DATE_LABELS:
            continue
        label, val = item
        if label in seen_date_labels:
            duplicate_date_label = True
        else:
            seen_date_labels.add(label)
            cal_dates.append(val)
    return cal_dates, duplicate_date_label


def _parse_qpu_metadata(value: str) -> tuple[str, str, tuple[str, ...], frozenset[str]]:
    """Parse labeled or positional provider, device, and calibration/run dates.

    When any recognized provider/device label is present or component 0 is
    labeled (or component 1 is a recognized label), labeled mode is enforced
    so unrecognized labels cannot silently fall back to positional fields.
    Otherwise positional 'Provider; device; [date]' parsing is preserved
    (including colon device names like 'IBM Quantum; Heron r2: 156q' and
    trailing recognized date labels like 'calibration date: 2026-11-14'),
    while rejecting placeholder values behind a colon label in the device slot
    (such as 'IBM Quantum; hardware: unknown; 2026-11-14').
    """
    components = _split_metadata_components(value)
    parsed_labels: list[tuple[str, str] | None] = []
    has_provider_or_device_label = False

    for component in components:
        extracted = _extract_label(component, _QPU_RECOGNIZED_LABELS, allow_unknown_labels=True)
        if extracted is not None and (
            extracted[0] in _QPU_PROVIDER_LABELS or extracted[0] in _QPU_DEVICE_LABELS
        ):
            has_provider_or_device_label = True
        parsed_labels.append(extracted)

    comp0_unlabeled = bool(components) and parsed_labels[0] is None
    comp1_is_recognized = (
        len(components) >= 2
        and parsed_labels[1] is not None
        and parsed_labels[1][0] in _QPU_RECOGNIZED_LABELS
    )
    use_positional = comp0_unlabeled and not has_provider_or_device_label and not comp1_is_recognized

    if not use_positional:
        provider = ""
        device = ""
        seen_kinds: set[str] = set()
        duplicate_kinds: set[str] = set()
        for item in parsed_labels:
            if item is None:
                continue
            label, val = item
            if label in _QPU_PROVIDER_LABELS:
                if "provider" in seen_kinds:
                    provider = ""
                    duplicate_kinds.add("provider")
                else:
                    provider = val
                seen_kinds.add("provider")
            elif label in _QPU_DEVICE_LABELS:
                if "device" in seen_kinds:
                    device = ""
                    duplicate_kinds.add("device")
                else:
                    device = val
                seen_kinds.add("device")
        cal_dates, duplicate_date_label = _collect_labeled_dates(parsed_labels)
        if duplicate_date_label:
            duplicate_kinds.add("date")
        return provider, device, tuple(cal_dates), frozenset(duplicate_kinds)

    provider = components[0] if len(components) >= 1 else ""
    if len(components) >= 2:
        if parsed_labels[1] is not None and _is_missing_value(parsed_labels[1][1]):
            device = ""
        else:
            device = components[1]
    else:
        device = ""

    trailing_dates, duplicate_date_label = _collect_labeled_dates(parsed_labels[2:])
    if trailing_dates or duplicate_date_label:
        if len(components) >= 3 and parsed_labels[2] is None and components[2]:
            trailing_dates.insert(0, components[2])
        dups = frozenset({"date"}) if duplicate_date_label else frozenset()
        return provider, device, tuple(trailing_dates), dups

    cal_dates_tuple = (components[2],) if len(components) >= 3 else ()
    return provider, device, cal_dates_tuple, frozenset()


def _has_concrete_gpu_hardware(value: str) -> bool:
    """Return True if a classical GPU simulation metadata string names concrete hardware.

    When any recognized hardware label (device, gpu, gpu model, accelerator,
    hardware, processor) appears, every present hardware label must appear once
    with a non-placeholder value. Otherwise positional fallback validates slot 1
    (when >=2 components, rejecting recognized non-hardware labels in slot 1) or
    slot 0 (single component), stripping unrecognized 'label: value' prefixes.
    """
    if _is_missing_value(value):
        return False
    components = _split_metadata_components(value)
    hardware_values: dict[str, list[str]] = {}
    recognized_indices: set[int] = set()

    for idx, component in enumerate(components):
        extracted = _extract_label(component, _GPU_RECOGNIZED_LABELS, allow_unknown_labels=False)
        if extracted is not None:
            recognized_indices.add(idx)
            label, val = extracted
            if label in _GPU_HARDWARE_LABELS:
                hardware_values.setdefault(label, []).append(val)

    if hardware_values:
        return all(
            len(vals) == 1 and not _is_missing_value(vals[0])
            for vals in hardware_values.values()
        )

    if len(components) >= 2:
        if 1 in recognized_indices:
            return False
        target = components[1]
    elif components:
        if 0 in recognized_indices:
            return False
        target = components[0]
    else:
        return False

    unknown_label = _extract_label(target, _GPU_RECOGNIZED_LABELS, allow_unknown_labels=True)
    if unknown_label is not None:
        return not _is_missing_value(unknown_label[1])
    return not _is_missing_value(target)


def _has_positive_shots_or_reads(text: str) -> bool:
    cleaned = _strip_inline_emphasis(text)
    return bool(
        _SHOTS_AFTER_PLURAL_PATTERN.search(cleaned)
        or _SHOTS_AFTER_SINGULAR_PATTERN.search(cleaned)
        or _SHOTS_BEFORE_PATTERN.search(cleaned)
    )


def _has_queue_time(text: str) -> bool:
    cleaned = _strip_inline_emphasis(text)
    return bool(
        _QUEUE_AFTER_PATTERN.search(cleaned)
        or _QUEUE_BEFORE_PATTERN.search(cleaned)
    )


_QPU_FORMAT_HINT = "(e.g. 'Provider: ...; device: ...; calibration date: YYYY-MM-DD' or 'Provider; device; YYYY-MM-DD')"


def _validate_provider_device_field(
    display: str,
    field: FieldValue,
    verdict: str,
    verdict_valid: bool,
    is_planned: bool,
    execution: str,
    issues: list[ValidationIssue],
) -> None:
    value = field.value
    if _is_blank_value(value):
        issues.append(_issue(display, field.line, "MISSING_FIELD", "empty required field 'Provider, device, and device/calibration date'"))
        return
    if execution == "physical QPU":
        provider, device, cal_dates, duplicate_labels = _parse_qpu_metadata(value)
        if "provider" in duplicate_labels:
            issues.append(_issue(display, field.line, "QPU_PROVIDER_REQUIRED", f"duplicate physical QPU provider label; provide the provider at most once {_QPU_FORMAT_HINT}"))
        elif _is_missing_value(provider):
            issues.append(_issue(display, field.line, "QPU_PROVIDER_REQUIRED", f"physical QPU reports must provide a substantive provider component {_QPU_FORMAT_HINT}"))
        if "device" in duplicate_labels:
            issues.append(_issue(display, field.line, "QPU_DEVICE_REQUIRED", f"duplicate physical QPU device label; provide the device at most once {_QPU_FORMAT_HINT}"))
        elif _is_missing_value(device):
            issues.append(_issue(display, field.line, "QPU_DEVICE_REQUIRED", f"physical QPU reports must provide a substantive device component {_QPU_FORMAT_HINT}"))
        duplicate_date_label = "date" in duplicate_labels
        non_empty_dates = [d for d in cal_dates if d]
        has_bad_date_value = any(
            not _is_valid_iso_date(d) and not _is_unknown_value(d)
            for d in non_empty_dates
        )
        if verdict in _EXECUTED_VERDICTS:
            if duplicate_date_label:
                issues.append(_issue(display, field.line, "QPU_DATE_REQUIRED", "duplicate physical QPU date label; use each date label at most once (e.g. 'calibration date:' and 'run date:')"))
            elif has_bad_date_value or not any(_is_valid_iso_date(d) for d in non_empty_dates):
                issues.append(_issue(display, field.line, "QPU_DATE_REQUIRED", f"executed physical QPU reports must record a valid YYYY-MM-DD calibration or run date {_QPU_FORMAT_HINT}"))
        elif is_planned:
            if duplicate_date_label:
                issues.append(_issue(display, field.line, "QPU_DATE_REQUIRED", "duplicate physical QPU date label; use each date label at most once (e.g. 'calibration date:' and 'run date:')"))
            elif has_bad_date_value:
                issues.append(_issue(display, field.line, "QPU_DATE_REQUIRED", f"physical QPU calibration or run date must be a valid YYYY-MM-DD date or 'unknown' while planned {_QPU_FORMAT_HINT}"))
    elif execution == "classical GPU simulation":
        if not _has_concrete_gpu_hardware(value):
            issues.append(
                _issue(
                    display,
                    field.line,
                    "GPU_HARDWARE_REQUIRED",
                    "classical GPU simulation reports must record concrete, non-contradictory GPU/hardware details without duplicate hardware labels (e.g. 'Provider; GPU model; N/A' or 'Provider: ...; GPU: ...; calibration date: N/A')",
                )
            )
    elif execution in {"ideal simulator", "noisy simulator"}:
        norm_sim = _strip_all_inline_code(value).lower()
        allowed_na = norm_sim in {"n/a", "na", "not applicable"}
        allowed_unknown = (is_planned or not verdict_valid) and _is_unknown_value(value)
        if _is_missing_value(value) and not allowed_na and not allowed_unknown:
            msg = (
                "simulator Provider, device, and device/calibration date must be 'N/A', 'unknown' while planned, or concrete host hardware"
                if is_planned
                else "simulator Provider, device, and device/calibration date must be 'N/A' or concrete host hardware"
            )
            issues.append(_issue(display, field.line, "MISSING_FIELD", msg))


def _validate_report_fields(
    report: ExperimentReport,
    display: str,
    verdict: str,
    verdict_valid: bool,
    is_planned: bool,
    execution: str,
    issues: list[ValidationIssue],
) -> None:
    for name in _ALL_FIELDS:
        field = _field(report, name)
        if field is None:
            issues.append(_issue(display, _line(report, name), "MISSING_FIELD", f"missing required field {name!r}"))
            continue

        value = field.value
        blank = _is_blank_value(value)

        if name == "Verdict":
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", "empty required field 'Verdict'"))
            elif verdict not in VERDICTS:
                issues.append(_issue(display, field.line, "INVALID_VERDICT", f"verdict must be one of: {', '.join(VERDICTS)}"))
            continue

        if name == "Execution type":
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", "empty required field 'Execution type'"))
            elif execution not in EXECUTION_TYPES:
                issues.append(_issue(display, field.line, "INVALID_EXECUTION", f"execution type must be one of: {', '.join(EXECUTION_TYPES)}"))
            continue

        if name == "Date (UTC)":
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", "empty required field 'Date (UTC)'"))
            elif not _is_valid_iso_date(value):
                issues.append(_issue(display, field.line, "INVALID_DATE", "Date (UTC) must be a valid YYYY-MM-DD date"))
            continue

        if name == "ID":
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", "empty required field 'ID'"))
            elif _is_missing_value(value):
                issues.append(_issue(display, field.line, "MISSING_FIELD", "ID must contain a concrete identifier, not a placeholder"))
            else:
                report_id = _unwrap_inline_code(value)
                if report.path.stem != report_id:
                    issues.append(_issue(display, field.line, "FILENAME_ID_MISMATCH", "report filename stem must exactly match ID"))
            continue

        if _is_template_prompt(name, value):
            issues.append(_issue(display, field.line, "TEMPLATE_PLACEHOLDER", f"{name} still contains untouched template prompt text"))
            continue

        if name == "Provider, device, and device/calibration date":
            _validate_provider_device_field(display, field, verdict, verdict_valid, is_planned, execution, issues)
            continue

        if name in _RESULT_EVIDENCE_RULES:
            required_verdicts, evidence_code = _RESULT_EVIDENCE_RULES[name]
            if verdict in required_verdicts:
                if blank or _is_missing_value(value):
                    issues.append(_issue(display, field.line, evidence_code, f"{name} must contain recorded information for verdict {verdict!r}"))
            elif verdict_valid:
                if blank:
                    issues.append(_issue(display, field.line, "MISSING_FIELD", f"empty required field {name!r}"))
                elif _is_missing_value(value) and not _is_unknown_value(value):
                    issues.append(_issue(display, field.line, "MISSING_FIELD", f"{name} must contain recorded information or 'unknown'"))
            elif blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", f"empty required field {name!r}"))
            continue

        if name == "Project decision":
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", "empty required field 'Project decision'"))
            elif not verdict_valid:
                if not _is_missing_value(value) and _unwrap_inline_code(value).lower() not in DECISIONS:
                    issues.append(_issue(display, field.line, "INVALID_DECISION", f"Project decision must be one of: {', '.join(DECISIONS)}"))
            elif is_planned and _is_unknown_value(value):
                pass
            elif _is_missing_value(value):
                issues.append(_issue(display, field.line, "MISSING_FIELD", "Project decision must contain a recorded decision, not a placeholder"))
            elif _unwrap_inline_code(value).lower() not in DECISIONS:
                issues.append(_issue(display, field.line, "INVALID_DECISION", f"Project decision must be one of: {', '.join(DECISIONS)}"))
            continue

        if name in _POST_EXECUTION_FIELDS:
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", f"empty required field {name!r}"))
            elif verdict in _EXECUTED_VERDICTS:
                if _is_missing_value(value):
                    issues.append(_issue(display, field.line, "MISSING_FIELD", f"{name} must contain recorded information, not an unknown placeholder"))
            elif is_planned:
                if _is_missing_value(value) and not _is_unknown_value(value):
                    issues.append(_issue(display, field.line, "MISSING_FIELD", f"{name} must contain recorded information or 'unknown' while planned"))
            continue

        if name in _ALWAYS_SUBSTANTIVE_FIELDS:
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", f"empty required field {name!r}"))
            elif _is_missing_value(value):
                issues.append(_issue(display, field.line, "MISSING_FIELD", f"{name} must contain recorded information, not an unknown placeholder"))
            elif name == "Circuit details" and execution == "physical QPU":
                if not _has_positive_shots_or_reads(value):
                    issues.append(_issue(display, field.line, "QPU_SHOTS_REQUIRED", "physical QPU reports must record a positive shot count or annealing reads/num_reads count"))
            continue


def _validate_metric_table(
    report: ExperimentReport,
    display: str,
    verdict: str,
    verdict_valid: bool,
    is_planned: bool,
    execution: str,
    issues: list[ValidationIssue],
) -> None:
    metrics = _metrics(report)
    if not report.metric_rows:
        line = report.sections.get("Baseline and measurements", 0)
        issues.append(_issue(display, line, "MISSING_BASELINE_TABLE", "missing required baseline metric table"))
        return

    other_row = metrics.get("Other project-specific measure")
    if other_row is not None and all(
        _is_missing_value(cell)
        for cell in (other_row.quantum, other_row.classical, other_row.threshold, other_row.notes)
    ):
        issues.append(
            _issue(
                display,
                other_row.line,
                "TEMPLATE_PLACEHOLDER",
                "untouched 'Other project-specific measure' row contains only blank or placeholder cells; populate it or remove the optional row",
            )
        )

    qpu_timed = execution == "physical QPU" and verdict in _QPU_TIMED_VERDICTS
    for name in _REQUIRED_METRICS:
        row = metrics.get(name)
        if row is None:
            issues.append(_issue(display, report.sections.get("Baseline and measurements", 0), "MISSING_METRIC_ROW", f"missing metric row {name!r}"))
            continue

        if _is_missing_value(row.threshold):
            issues.append(_issue(display, row.line, "MISSING_THRESHOLD", f"{name} requires a preregistered useful threshold"))

        if verdict in _EXECUTED_VERDICTS:
            if _is_missing_value(row.classical):
                issues.append(_issue(display, row.line, "MISSING_BASELINE", f"{name} requires a populated classical baseline"))
        elif is_planned:
            if _is_blank_value(row.classical) or (_is_missing_value(row.classical) and not _is_unknown_value(row.classical)):
                issues.append(_issue(display, row.line, "MISSING_BASELINE", f"{name} requires a populated classical baseline or 'unknown' while planned"))
        elif _is_blank_value(row.classical):
            issues.append(_issue(display, row.line, "MISSING_BASELINE", f"{name} requires a populated classical baseline"))

        if qpu_timed and name == "Wall-clock time (include queue time)":
            if _is_missing_value(row.quantum):
                issues.append(_issue(display, row.line, "QPU_TIME_REQUIRED", "physical QPU reports must record wall-clock time"))
            elif not (_has_queue_time(row.quantum) or _has_queue_time(row.notes)):
                issues.append(_issue(display, row.line, "QPU_QUEUE_REQUIRED", "physical QPU reports must record queue time with time units"))
        elif qpu_timed and name == "Compute or provider cost":
            if _is_missing_value(row.quantum):
                issues.append(_issue(display, row.line, "QPU_COST_REQUIRED", "physical QPU reports must record provider or compute cost"))
        elif verdict in _POSITIVE_VERDICTS:
            if _is_missing_value(row.quantum):
                issues.append(_issue(display, row.line, "MISSING_MEASUREMENT", f"{name} requires a populated quantum result for verdict {verdict!r}"))
        elif verdict_valid:
            if _is_blank_value(row.quantum) or (_is_missing_value(row.quantum) and not _is_unknown_value(row.quantum)):
                issues.append(_issue(display, row.line, "MISSING_MEASUREMENT", f"{name} requires a populated quantum result or 'unknown'"))
        elif _is_blank_value(row.quantum):
            issues.append(_issue(display, row.line, "MISSING_MEASUREMENT", f"{name} requires a populated quantum result"))


def validate_report(report: ExperimentReport, display_path=None):
    """Validate one parsed report without reading or changing any files."""
    display = report.path.name if display_path is None else str(display_path)
    issues: list[ValidationIssue] = []

    for section in REQUIRED_SECTIONS:
        if section not in report.sections:
            issues.append(_issue(display, 0, "MISSING_SECTION", f"missing required section {section!r}"))

    verdict_field = _field(report, "Verdict")
    verdict = _unwrap_inline_code(verdict_field.value) if verdict_field is not None else ""
    verdict_valid = verdict in VERDICTS
    is_planned = verdict == "planned"
    execution_field = _field(report, "Execution type")
    execution = _unwrap_inline_code(execution_field.value) if execution_field is not None else ""

    _validate_report_fields(report, display, verdict, verdict_valid, is_planned, execution, issues)
    _validate_metric_table(report, display, verdict, verdict_valid, is_planned, execution, issues)
    return issues


def _is_symlink_or_junction(path: Path, st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if hasattr(st, "st_reparse_tag"):
        mount_point = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
        return bool(st.st_reparse_tag and st.st_reparse_tag == mount_point)
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction):
        try:
            return bool(is_junction())
        except OSError:
            pass
    return False


def _check_directory_searchable(path: Path, display: str, label: str) -> ValidationIssue | None:
    """Verify POSIX directory search (+x) permission via stat('<dir>/.').

    On POSIX, stat(dir) checks parent permissions and succeeds on chmod 0400/0000
    directories, while Path(dir) / '.' normalizes away trailing '.', so os.path.join
    is required. On Windows, Win32 disables '.' normalization on verbatim '\\\\?\\'
    extended-length paths, so stat(path) is used directly.
    """
    raw = os.fspath(path)
    target = raw if os.name == "nt" else os.path.join(raw, ".")
    try:
        os.stat(target)
    except OSError as error:
        return _issue(display, 0, "READ_ERROR", f"cannot inspect {label}: {error}")
    return None


def _resolve_root(root):
    try:
        resolved = Path(root).resolve(strict=True)
        is_dir = resolved.is_dir()
    except FileNotFoundError:
        return None, _issue(".", 0, "INVALID_ROOT", f"repository root does not exist: {root}")
    except PermissionError as error:
        return None, _issue(".", 0, "READ_ERROR", f"cannot inspect repository root: {error}")
    except (OSError, RuntimeError) as error:
        return None, _issue(".", 0, "INVALID_ROOT", f"cannot resolve repository root: {error}")
    if not is_dir:
        return None, _issue(".", 0, "INVALID_ROOT", f"repository root is not a directory: {root}")
    searchable_error = _check_directory_searchable(resolved, ".", "repository root")
    if searchable_error is not None:
        return None, searchable_error
    return resolved, None


def _resolve_report_link(
    root: Path,
    target: str,
) -> tuple[Path | None, str | None, str | None, str | None]:
    if not target or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in target):
        return None, None, "INVALID_REPORT_LINK", None
    if "<" in target or ">" in target:
        return None, None, "INVALID_REPORT_LINK", None
    if "\\" in target or re.search(r"%(?:5c|2f)", target, re.IGNORECASE):
        return None, None, "INVALID_REPORT_LINK", None
    try:
        parts = urlsplit(target)
    except ValueError:
        return None, None, "INVALID_REPORT_LINK", None
    if parts.scheme or parts.netloc or parts.query or parts.fragment:
        return None, None, "INVALID_REPORT_LINK", None

    decoded = unquote(parts.path)
    if (
        not decoded
        or "\\" in decoded
        or ":" in decoded
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in decoded)
        or any(ch.isspace() for ch in parts.path)
    ):
        return None, None, "INVALID_REPORT_LINK", None

    candidate = Path(decoded)
    if decoded.startswith("/") or candidate.is_absolute() or candidate.drive:
        return None, None, "REPORT_PATH_ESCAPE", None

    segments = decoded.split("/")
    depth = 0
    has_parent_segment = False
    canonical_segments: list[str] = []
    for idx, segment in enumerate(segments):
        if segment == "":
            return None, None, "INVALID_REPORT_LINK", None
        if segment == ".":
            if idx == 0 and len(segments) > 1:
                continue
            return None, None, "INVALID_REPORT_LINK", None
        if segment == "..":
            has_parent_segment = True
            depth -= 1
            if depth < 0:
                return None, None, "REPORT_PATH_ESCAPE", None
        else:
            depth += 1
            canonical_segments.append(segment)

    if has_parent_segment or not canonical_segments or re.search(r"%2e", parts.path, re.IGNORECASE):
        return None, None, "INVALID_REPORT_LINK", None

    # Check symlink/junction segments before calling .resolve() so symlink loops and
    # escaping symlinks report UNSAFE_REPORT_PATH rather than REPORT_PATH_ESCAPE.
    canonical_rel = "/".join(canonical_segments)
    current = root
    for segment in canonical_segments:
        current = current / segment
        try:
            st = current.lstat()
        except (FileNotFoundError, NotADirectoryError):
            break
        except OSError as error:
            if (
                error.errno == getattr(errno, "ENAMETOOLONG", None)
                or getattr(error, "winerror", None) in {123, 161}
            ):
                break
            if error.errno == getattr(errno, "ELOOP", None):
                return None, canonical_rel, "UNSAFE_REPORT_PATH", None
            return None, canonical_rel, "READ_ERROR", f"{canonical_rel!r}: {error}"
        if _is_symlink_or_junction(current, st):
            return None, canonical_rel, "UNSAFE_REPORT_PATH", None

    try:
        resolved = (root / candidate).resolve(strict=False)
    except RuntimeError:
        return None, canonical_rel, "UNSAFE_REPORT_PATH", None
    except OSError as error:
        if error.errno == getattr(errno, "ELOOP", None):
            return None, canonical_rel, "UNSAFE_REPORT_PATH", None
        return None, canonical_rel, "READ_ERROR", f"{canonical_rel!r}: {error}"

    try:
        resolved.relative_to(root)
    except ValueError:
        return None, None, "REPORT_PATH_ESCAPE", None

    return resolved, canonical_rel, None, None


def _exact_report_relpath(resolved_report: Path, resolved_root: Path) -> str | None:
    try:
        return resolved_report.relative_to(resolved_root).as_posix()
    except ValueError:
        return None


def _safe_resolve_report_path(path: Path, root: Path) -> tuple[Path | None, bool]:
    try:
        if path.is_absolute():
            return path.resolve(strict=False), True
        under_root = root / path
        if under_root.exists() or under_root.is_symlink():
            return under_root.resolve(strict=False), True
        if path.exists() or path.is_symlink():
            return path.resolve(strict=False), True
        return under_root.resolve(strict=False), True
    except (OSError, RuntimeError):
        return None, False


def _select_matching_report(
    entry: IndexEntry,
    matching_reports: list[ExperimentReport],
    resolved_target: Path | None,
    root: Path,
) -> ExperimentReport | None:
    if not matching_reports:
        return None
    if len(matching_reports) == 1:
        return matching_reports[0]
    if resolved_target is not None:
        for report in matching_reports:
            resolved_report, ok = _safe_resolve_report_path(report.path, root)
            if ok and resolved_report == resolved_target:
                return report
    for report in matching_reports:
        if report.path.stem == entry.id:
            return report
    return matching_reports[0]


def _link_error_issue(
    display: str,
    line: int,
    link_error: str,
    detail: str | None = None,
) -> ValidationIssue:
    if link_error == "UNSAFE_REPORT_PATH":
        msg = "report link must target a real path without symlinks or junctions"
    elif link_error == "READ_ERROR":
        msg = (
            f"cannot inspect report link target {detail}"
            if detail
            else "cannot inspect report link target"
        )
    else:
        msg = "report link must be a canonical GitHub-compatible local link inside the explicit root"
    return _issue(display, line, link_error, msg)


def _validate_index_entries(
    display: str,
    entries,
    reports,
    root: Path,
    unreadable_reports: frozenset[str] = frozenset(),
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    placeholders = [entry for entry in entries if _is_placeholder(entry)]
    normal_entries = [entry for entry in entries if not _is_placeholder(entry)]

    reports_by_id: dict[str, list[ExperimentReport]] = {}
    for report in reports:
        report_id = _normalized_value(report, "ID")
        if report_id and not _is_missing_value(report_id):
            reports_by_id.setdefault(report_id, []).append(report)

    if reports and placeholders:
        for entry in placeholders:
            issues.append(_issue(display, entry.line, "PLACEHOLDER_WITH_REPORTS", "em-dash placeholder is only valid when no reports exist"))
    if len(placeholders) > 1:
        for entry in placeholders[1:]:
            issues.append(_issue(display, entry.line, "DUPLICATE_INDEX_ROW", "duplicate index row"))
    if not reports and not normal_entries and not placeholders:
        issues.append(_issue(display, 0, "MISSING_PLACEHOLDER", "an empty ledger requires an em-dash placeholder row"))

    indexed_ids = {entry.id for entry in normal_entries if entry.id}
    for report in reports:
        report_id = _normalized_value(report, "ID")
        if not report_id or _is_missing_value(report_id):
            continue
        if report_id not in indexed_ids:
            issues.append(_issue(display, 0, "MISSING_INDEX_ROW", f"report {_preview(report.path.name)!r} has no matching index row"))

    for entry in normal_entries:
        resolved = None
        link_rel = None
        link_error = None
        link_detail = None
        if not entry.invalid_link:
            resolved, link_rel, link_error, link_detail = _resolve_report_link(root, entry.report_target)

        targets_unreadable = link_rel is not None and link_rel in unreadable_reports
        suppress_link_error = targets_unreadable and link_error == "READ_ERROR"

        if not entry.id:
            if link_error is not None and not suppress_link_error:
                issues.append(_link_error_issue(display, entry.line, link_error, link_detail))
            continue

        matching_reports = reports_by_id.get(entry.id, [])
        report = _select_matching_report(entry, matching_reports, resolved, root)

        if report is None:
            if not targets_unreadable and link_error != "READ_ERROR":
                issues.append(_issue(display, entry.line, "ORPHAN_INDEX_ROW", f"index ID {_preview(entry.id)!r} has no matching report"))
        else:
            expected = (
                ("project", entry.project, _normalized_value(report, "Project")),
                ("execution", entry.execution, _normalized_value(report, "Execution type")),
                ("verdict", entry.verdict, _normalized_value(report, "Verdict")),
            )
            for name, actual, wanted in expected:
                if actual != wanted:
                    issues.append(_issue(display, entry.line, "INDEX_FIELD_MISMATCH", f"index {name} {_preview(actual)!r} does not match report value {_preview(wanted)!r}"))

        if link_error is not None:
            if not suppress_link_error:
                issues.append(_link_error_issue(display, entry.line, link_error, link_detail))
        elif not entry.invalid_link and report is not None:
            resolved_report, ok = _safe_resolve_report_path(report.path, root)
            report_rel = _exact_report_relpath(resolved_report, root) if (ok and resolved_report is not None) else None
            if not ok:
                issues.append(_issue(display, entry.line, "UNSAFE_REPORT_PATH", f"cannot resolve report path for {_preview(entry.id)!r}"))
            elif resolved != resolved_report or (report_rel is not None and link_rel != report_rel):
                issues.append(_issue(display, entry.line, "INDEX_LINK_MISMATCH", "index report link must target the matching report file"))

    return issues


def validate_index(index_path, entries, reports, root, display_path=None):
    """Check bidirectional index/report consistency and local report links."""
    index_path = Path(index_path)
    display = index_path.name if display_path is None else str(display_path)
    root, root_error = _resolve_root(root)
    if root_error is not None:
        return [root_error]
    return _validate_index_entries(display, entries, reports, root)


def _sorted_issues(issues):
    return sorted(set(issues), key=lambda item: (item.path, item.line, item.code, item.message))


def _check_regular_file(
    path: Path,
    display: str,
    label: str,
    code: str,
    missing_issue: ValidationIssue | None = None,
) -> ValidationIssue | None:
    try:
        st = path.lstat()
    except FileNotFoundError as error:
        if missing_issue is not None:
            return missing_issue
        return _issue(display, 0, "READ_ERROR", f"cannot inspect {label}: {error}")
    except OSError as error:
        return _issue(display, 0, "READ_ERROR", f"cannot inspect {label}: {error}")
    if _is_symlink_or_junction(path, st):
        return _issue(display, 0, code, f"{label} must be a regular file, not a symlink or junction")
    if stat.S_ISDIR(st.st_mode):
        return _issue(display, 0, code, f"{label} must be a regular file, not a directory")
    if not stat.S_ISREG(st.st_mode):
        return _issue(display, 0, code, f"{label} must be a regular file")
    return None


def _load_index(root: Path, issues: list[ValidationIssue]) -> tuple[list[IndexEntry], bool]:
    index_path = root / "EXPERIMENTS.md"
    unsafe = _check_regular_file(
        index_path,
        "EXPERIMENTS.md",
        "index",
        "UNSAFE_INDEX_PATH",
        missing_issue=_issue("EXPERIMENTS.md", 0, "MISSING_INDEX", "missing EXPERIMENTS.md"),
    )
    if unsafe is not None:
        issues.append(unsafe)
        return [], False

    entries, parsed_issues = parse_index(index_path, display_path="EXPERIMENTS.md")
    issues.extend(parsed_issues)
    parsed_codes = {item.code for item in parsed_issues}
    index_loaded = "READ_ERROR" not in parsed_codes and "MISSING_INDEX_HEADER" not in parsed_codes
    return entries, index_loaded


def _load_reports(
    root: Path,
    issues: list[ValidationIssue],
) -> tuple[list[ExperimentReport], bool, frozenset[str]]:
    reports: list[ExperimentReport] = []
    unreadable_reports: set[str] = set()
    experiments = root / "experiments"

    try:
        exp_st = experiments.lstat()
    except FileNotFoundError:
        return reports, True, frozenset()
    except OSError as error:
        issues.append(_issue("experiments", 0, "READ_ERROR", f"cannot inspect experiments directory: {error}"))
        return reports, False, frozenset()

    if _is_symlink_or_junction(experiments, exp_st):
        issues.append(_issue("experiments", 0, "UNSAFE_REPORT_PATH", "experiments must be a real directory, not a symlink or junction"))
        return reports, False, frozenset()
    if not stat.S_ISDIR(exp_st.st_mode):
        kind = "a regular file" if stat.S_ISREG(exp_st.st_mode) else "a non-directory"
        issues.append(_issue("experiments", 0, "UNSAFE_REPORT_PATH", f"experiments must be a real directory, not {kind}"))
        return reports, False, frozenset()

    searchable_error = _check_directory_searchable(experiments, "experiments", "experiments directory")
    if searchable_error is not None:
        issues.append(searchable_error)
        return reports, False, frozenset()

    try:
        experiments_resolved = experiments.resolve(strict=True)
    except RuntimeError:
        issues.append(_issue("experiments", 0, "UNSAFE_REPORT_PATH", "experiments must be a real directory inside the explicit root"))
        return reports, False, frozenset()
    except OSError as error:
        if error.errno == getattr(errno, "ELOOP", None):
            issues.append(_issue("experiments", 0, "UNSAFE_REPORT_PATH", "experiments must be a real directory inside the explicit root"))
        else:
            issues.append(_issue("experiments", 0, "READ_ERROR", f"cannot inspect experiments directory: {error}"))
        return reports, False, frozenset()

    if experiments_resolved != root / "experiments":
        issues.append(_issue("experiments", 0, "UNSAFE_REPORT_PATH", "experiments must be a real directory inside the explicit root"))
        return reports, False, frozenset()

    try:
        report_paths = sorted(
            (path for path in experiments.iterdir() if path.name.endswith(".md")),
            key=lambda path: path.name,
        )
    except OSError as error:
        issues.append(_issue("experiments", 0, "READ_ERROR", f"cannot list reports: {error}"))
        return reports, False, frozenset()

    for path in report_paths:
        display = path.relative_to(root).as_posix()
        unsafe = _check_regular_file(path, display, "report", "UNSAFE_REPORT_PATH")
        if unsafe is not None:
            issues.append(unsafe)
            if unsafe.code == "READ_ERROR":
                unreadable_reports.add(display)
            continue
        try:
            resolved = path.resolve(strict=True)
        except RuntimeError:
            issues.append(_issue(display, 0, "UNSAFE_REPORT_PATH", "report must be a regular file inside the explicit root"))
            continue
        except OSError as error:
            if error.errno == getattr(errno, "ELOOP", None):
                issues.append(_issue(display, 0, "UNSAFE_REPORT_PATH", "report must be a regular file inside the explicit root"))
            else:
                issues.append(_issue(display, 0, "READ_ERROR", f"cannot inspect report: {error}"))
                unreadable_reports.add(display)
            continue
        try:
            resolved.relative_to(root)
            resolved.relative_to(experiments_resolved)
        except ValueError:
            issues.append(_issue(display, 0, "UNSAFE_REPORT_PATH", "report must be a regular file inside the explicit root"))
            continue
        report, parsed_issues = parse_report(path, display_path=display)
        issues.extend(parsed_issues)
        if any(item.code == "READ_ERROR" for item in parsed_issues):
            unreadable_reports.add(display)
        else:
            reports.append(report)

    return reports, True, frozenset(unreadable_reports)


def _check_duplicate_report_ids(
    reports: list[ExperimentReport],
    root: Path,
    issues: list[ValidationIssue],
) -> None:
    reports_by_id: dict[str, list[ExperimentReport]] = {}
    for report in reports:
        report_id = _normalized_value(report, "ID")
        if not report_id or _is_missing_value(report_id):
            continue
        reports_by_id.setdefault(report_id, []).append(report)
    for report_id, group in reports_by_id.items():
        if len(group) <= 1:
            continue
        primary = next((item for item in group if item.path.stem == report_id), group[0])
        for report in group:
            if report is primary:
                continue
            display = report.path.relative_to(root).as_posix()
            issues.append(_issue(display, _line(report, "ID"), "DUPLICATE_REPORT_ID", f"duplicate report ID {_preview(report_id)!r}"))


def validate_repository(root):
    """Validate only EXPERIMENTS.md and direct experiments/*.md children."""
    root, root_error = _resolve_root(root)
    if root_error is not None:
        return [root_error]

    issues: list[ValidationIssue] = []
    entries, index_loaded = _load_index(root, issues)
    reports, experiments_readable, unreadable_reports = _load_reports(root, issues)

    for report in reports:
        display = report.path.relative_to(root).as_posix()
        issues.extend(validate_report(report, display_path=display))

    _check_duplicate_report_ids(reports, root, issues)

    if index_loaded and experiments_readable:
        issues.extend(
            _validate_index_entries(
                "EXPERIMENTS.md",
                entries,
                reports,
                root,
                unreadable_reports=unreadable_reports,
            )
        )
    return _sorted_issues(issues)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root containing EXPERIMENTS.md (default: script's repository)",
    )
    arguments = parser.parse_args(argv)
    issues = validate_repository(arguments.root)
    for issue in issues:
        text = str(issue)
        try:
            print(text)
        except UnicodeEncodeError:
            encoding = getattr(sys.stdout, "encoding", None) or "ascii"
            print(text.encode(encoding, errors="backslashreplace").decode(encoding, errors="replace"))
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
