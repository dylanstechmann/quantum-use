#!/usr/bin/env python3
"""Validate the structure and consistency of the local experiment ledger.

This is a read-only structural check. It does not execute experiments, access a
network or quantum provider, or assess scientific validity, fairness, review
authenticity, or quantum advantage.
"""

from __future__ import annotations

import argparse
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
_TRAILING_ATX_HASHES_PATTERN = re.compile(r"[ \t]+#+$")
_TOP_FIELD_PATTERN = re.compile(
    r"^-[ \t]+\*\*(?P<name>[^*:]+?)(?::\*\*|\*\*[ \t]*:)(?:[ \t]*(?P<value>.*?))?[ \t]*$"
)
_LIST_ITEM_PREFIX_PATTERN = re.compile(r"^(?:[-*+]|\d+[.)])[ \t]+")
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
_GPU_PRIMARY_DEVICE_LABELS = frozenset({
    "device",
    "gpu",
    "gpu model",
    "accelerator",
    "accelerator / gpu",
})
_GPU_SECONDARY_HARDWARE_LABELS = frozenset({
    "hardware",
    "processor",
})
_GPU_EXTRA_DEVICE_LABELS = (_GPU_PRIMARY_DEVICE_LABELS - _QPU_DEVICE_LABELS) | _GPU_SECONDARY_HARDWARE_LABELS
_QPU_RECOGNIZED_LABELS = _QPU_PROVIDER_LABELS | _QPU_DEVICE_LABELS | _QPU_DATE_LABELS
_GPU_RECOGNIZED_LABELS = _QPU_RECOGNIZED_LABELS | _GPU_EXTRA_DEVICE_LABELS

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
_SHOT_QUALIFIER = r"(?:(?:[ \t]+per[ \t]+|/)[A-Za-z][A-Za-z0-9_-]*|[ \t]*\([^()\n]{1,40}\))?"
_SHOT_APPROX = r"(?:(?:~|≈|<=?|>=?|≤|≥)[ \t]*)?"
_SHOTS_AFTER_PLURAL_PATTERN = re.compile(
    rf"\b{_SHOT_FLEX_UNIT}{_SHOT_QUALIFIER}(?:[ \t]*[:=][ \t]*|[ \t]+){_SHOT_APPROX}{_NUM_BEFORE}{_POS_INT}{_INT_AFTER}",
    re.IGNORECASE,
)
_SHOTS_AFTER_SINGULAR_PATTERN = re.compile(
    rf"\b{_SHOT_COLON_UNIT}{_SHOT_QUALIFIER}[ \t]*[:=][ \t]*{_SHOT_APPROX}{_NUM_BEFORE}{_POS_INT}{_INT_AFTER}",
    re.IGNORECASE,
)
_SHOTS_BEFORE_PATTERN = re.compile(
    rf"{_NUM_BEFORE}{_POS_INT}{_INT_AFTER}(?:[ \t]+|-)"
    r"(?:num_shots|num_reads|shots?|reads?(?!-out\b)(?![ \t]+(?:the|a|an|from|in|into|of|to|out)\b))\b",
    re.IGNORECASE,
)

_TIME_SCALAR = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE]\+?[0-9]+)?"
_TIME_RANGE = rf"{_TIME_SCALAR}(?:[ \t]*(?:[-–]|±|\+/-)[ \t]*{_TIME_SCALAR})?"
_TIME_UNIT = r"(?:ns|us|µs|μs|ms|secs?|seconds?|s|mins?|minutes?|m|hrs?|hours?|h|days?|d)(?![A-Za-z0-9_])"
_TIME_UNIT_COMPACT = r"(?:hrs?|hours?|h|mins?|minutes?|m|secs?|seconds?|s|ms|us|µs|μs|ns|days?|d)"
_COMPOUND_DURATION = rf"[0-9]+(?:\.[0-9]+)?{_TIME_UNIT_COMPACT}(?:[ \t]*[0-9]+(?:\.[0-9]+)?{_TIME_UNIT_COMPACT}){{1,2}}(?![A-Za-z0-9_])"
_CLOCK_DURATION = r"[0-9]{1,2}:[0-5][0-9](?::[0-5][0-9](?:\.[0-9]+)?)?(?![0-9A-Za-z_:-]|\.[0-9])"
_DURATION = rf"(?:(?:~|≈|<=?|>=?|≤|≥)[ \t]*)?{_NUM_BEFORE}(?:{_CLOCK_DURATION}|{_COMPOUND_DURATION}|{_TIME_RANGE}[ \t]*{_TIME_UNIT})"
_QUEUE_WORD_AFTER = r"(?:queue(?:[ \t]+(?:wait(?:[ \t]+time)?|delay|time))?|queued(?:[ \t]+(?:time|for))?|queue?ing(?:[ \t]+time)?)"
_QUEUE_WORD_BEFORE = r"(?:queue(?:[ \t]+(?:wait(?:[ \t]+time)?|delay|time))?|queued(?:[ \t]+time)?|queue?ing(?:[ \t]+time)?)"
_QUEUE_QUALIFIER = r"(?:[ \t]*\([^()\n]{1,30}\))?"
_QUEUE_SEP = r"(?:[ \t]*[:=][ \t]*|[ \t]+(?:was|is)[ \t]+|[ \t]+)"
_QUEUE_AFTER_PATTERN = re.compile(
    rf"\b{_QUEUE_WORD_AFTER}{_QUEUE_QUALIFIER}{_QUEUE_SEP}{_DURATION}",
    re.IGNORECASE,
)
_QUEUE_BEFORE_PATTERN = re.compile(
    rf"{_DURATION}[ \t]+(?:in[ \t]+(?:the[ \t]+)?)?{_QUEUE_WORD_BEFORE}\b"
    r"(?![ \t]*(?:(?:wait(?:[ \t]+time)?|delay|time)\b[ \t]*)?"
    r"(?:[:=]|(?:(?:is|was)[ \t]+|[-–—][ \t]+)?(?:\([ \t]*)?(?:unknown|n/a|na|tbd|todo|none|not|excluded|omitted|unavailable|missing)\b))",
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


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    line: int
    code: str
    message: str

    def __str__(self):
        return f"{self.path}:{self.line}: {self.code}: {self.message}"


def _issue(path, line, code, message):
    return ValidationIssue(str(path), int(line), code, message)


def _unwrap_inline_code(value: str) -> str:
    """Strip one matching inline-code backtick span when it wraps the whole value."""
    stripped = value.strip()
    if not stripped.startswith("`") or not stripped.endswith("`"):
        return stripped
    if set(stripped) == {"`"}:
        return ""
    ticks = len(stripped) - len(stripped.lstrip("`"))
    delim = "`" * ticks
    if len(stripped) >= 2 * ticks and stripped.endswith(delim):
        inner = stripped[ticks:-ticks]
        if delim not in inner and not inner.startswith("`") and not inner.endswith("`"):
            return inner.strip()
    return stripped


def _strip_all_inline_code(value: str) -> str:
    """Repeatedly unwrap whole-value inline-code and bold/italic spans."""
    current = value.strip()
    while True:
        unwrapped = _unwrap_inline_code(current)
        if unwrapped == current:
            if set(current) == {"*"}:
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


def _read_text(path: Path, display_path: str):
    try:
        return path.read_text(encoding="utf-8-sig"), None
    except (OSError, UnicodeError) as error:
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
            issues.append(_issue(display, line_no, "DUPLICATE_METRIC_ROW", f"duplicate metric row {row.name!r}"))
            continue
        metric_names.add(row.name)
        metric_rows.append(row)
    return metric_header_seen


def parse_report(path, display_path=None):
    """Return the parsed report and non-fatal Markdown parsing issues."""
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
    active_field_indent = 2
    metric_header_seen = False
    metric_names: set[str] = set()
    table_block: list[tuple[int, tuple[str, ...] | None]] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_in_active_field = False
    fence_max_close_indent = 3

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
            if active_field is not None and active_field_indent <= indent_width <= active_field_indent + 3:
                flush_table()
                in_fence = True
                fence_char = cand_char
                fence_len = cand_len
                fence_in_active_field = True
                fence_max_close_indent = active_field_indent + 3
                continue
            if indent_width <= 3:
                flush_table()
                in_fence = True
                fence_char = cand_char
                fence_len = cand_len
                active_field = None
                active_field_indent = 2
                fence_in_active_field = False
                fence_max_close_indent = 3
                continue

        if current_section == "Baseline and measurements":
            cells, is_candidate = _parse_table_row(line)
            if is_candidate:
                active_field = None
                active_field_indent = 2
                table_block.append((line_number, cells))
                continue
            flush_table()

        section_match = _SECTION_PATTERN.match(line)
        if section_match:
            active_field = None
            active_field_indent = 2
            raw_heading = section_match.group(1).strip()
            name = _TRAILING_ATX_HASHES_PATTERN.sub("", raw_heading).strip()
            if not name or set(name) == {"#"}:
                continue
            if name in sections:
                issues.append(_issue(display, line_number, "DUPLICATE_SECTION", f"duplicate section {name!r}"))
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
                    actual = repr(current_section) if current_section is not None else "before any section"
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
                    active_field = None
                    active_field_indent = 2
                else:
                    parts = [value] if value else []
                    raw_fields[name] = (line_number, parts)
                    active_field = name if name in _MULTILINE_FIELDS else None
                    active_field_indent = 2
            else:
                # Non-schema top-level bold bullet: allowed prose, terminates any open schema field.
                active_field = None
                active_field_indent = 2
            continue

        if not line.strip():
            continue

        if line.startswith(("  ", "\t")):
            if active_field is not None:
                leading = len(line) - len(line.lstrip(" \t"))
                indent_width = len(line[:leading].expandtabs(4))
                stripped = line.strip()
                sub_bullet = _LIST_ITEM_PREFIX_PATTERN.match(stripped)
                if sub_bullet and indent_width <= active_field_indent + 3:
                    active_field_indent = indent_width + len(sub_bullet.group(0))
                raw_fields[active_field][1].append(stripped)
            continue

        # Any other non-continuation line (unindented or single-space indented) closes active field.
        active_field = None
        active_field_indent = 2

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
        if cells in rows_seen:
            issues.append(_issue(display, line_no, "DUPLICATE_INDEX_ROW", "duplicate index row"))
        rows_seen.add(cells)

        is_exact_placeholder = cells == _INDEX_PLACEHOLDER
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
                issues.append(_issue(display, line_no, "DUPLICATE_INDEX_ID", f"duplicate index ID {entry.id!r}"))
            ids_seen.add(entry.id)

    return header_seen


def parse_index(path, display_path=None):
    """Return six-column index entries, including an em-dash placeholder."""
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
    unwrapped = _unwrap_inline_code(value)
    lines = unwrapped.splitlines()
    if len(lines) <= 1:
        return [component.strip() for component in unwrapped.split(";")]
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
    allow_unknown_with_space: bool,
) -> tuple[str, str] | None:
    normalized = _unwrap_inline_code(component)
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
    if allow_unknown_with_space and (bool(sep_ws) or not val):
        return label, val
    return None


def _parse_qpu_metadata(value: str) -> tuple[str, str, tuple[str, ...], bool]:
    """Parse labeled or positional provider, device, and calibration/run dates.

    If any component uses a recognized label or 'label: value' prefix (with
    whitespace after ':'), labeled mode is enforced so unrecognized labels
    cannot silently fall back to positional fields — except when component 0
    is unlabeled, no recognized QPU label is present, and component 2 is a
    valid ISO date or 'unknown' (preserving positional strings such as
    'IBM Quantum; Heron r2: 156q; 2026-11-14'). Duplicate identical labels
    invalidate that component; distinct date labels are preserved.
    """
    components = _split_metadata_components(value)
    parsed_labels: list[tuple[str, str] | None] = []
    any_labeled = False
    any_recognized = False

    for component in components:
        extracted = _extract_label(component, _QPU_RECOGNIZED_LABELS, allow_unknown_with_space=True)
        if extracted is not None:
            any_labeled = True
            if extracted[0] in _QPU_RECOGNIZED_LABELS:
                any_recognized = True
        parsed_labels.append(extracted)

    if any_labeled and not any_recognized:
        comp0_unlabeled = bool(components) and parsed_labels[0] is None
        comp2_is_date = len(components) >= 3 and (
            _is_valid_iso_date(components[2]) or _is_unknown_value(components[2])
        )
        if comp0_unlabeled and comp2_is_date:
            any_labeled = False

    if any_labeled:
        provider = ""
        device = ""
        cal_dates: list[str] = []
        seen_kinds: set[str] = set()
        seen_date_labels: set[str] = set()
        duplicate_date_label = False
        for item in parsed_labels:
            if item is None:
                continue
            label, val = item
            if label in _QPU_PROVIDER_LABELS:
                provider = "" if "provider" in seen_kinds else val
                seen_kinds.add("provider")
            elif label in _QPU_DEVICE_LABELS:
                device = "" if "device" in seen_kinds else val
                seen_kinds.add("device")
            elif label in _QPU_DATE_LABELS:
                if label in seen_date_labels:
                    duplicate_date_label = True
                else:
                    seen_date_labels.add(label)
                    cal_dates.append(val)
        return provider, device, tuple(cal_dates), duplicate_date_label

    provider = components[0] if len(components) >= 1 else ""
    device = components[1] if len(components) >= 2 else ""
    cal_dates_tuple = (components[2],) if len(components) >= 3 else ()
    return provider, device, cal_dates_tuple, False


def _has_concrete_gpu_hardware(value: str) -> bool:
    if _is_missing_value(value):
        return False
    components = _split_metadata_components(value)
    any_recognized = False
    label_values: dict[str, list[str]] = {}
    for component in components:
        extracted = _extract_label(component, _GPU_RECOGNIZED_LABELS, allow_unknown_with_space=False)
        if extracted is not None:
            any_recognized = True
            label, val = extracted
            label_values.setdefault(label, []).append(val)

    if any_recognized:
        primary_labels = [lbl for lbl in label_values if lbl in _GPU_PRIMARY_DEVICE_LABELS]
        if primary_labels:
            return any(
                len(label_values[lbl]) == 1 and not _is_missing_value(label_values[lbl][0])
                for lbl in primary_labels
            )
        secondary_labels = [lbl for lbl in label_values if lbl in _GPU_SECONDARY_HARDWARE_LABELS]
        if secondary_labels:
            return any(
                len(label_values[lbl]) == 1 and not _is_missing_value(label_values[lbl][0])
                for lbl in secondary_labels
            )
        return False

    target = components[1] if len(components) >= 2 else (components[0] if components else "")
    unknown_label = _extract_label(target, _GPU_RECOGNIZED_LABELS, allow_unknown_with_space=True)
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
            if blank:
                issues.append(_issue(display, field.line, "MISSING_FIELD", f"empty required field {name!r}"))
            elif execution == "physical QPU":
                provider, device, cal_dates, duplicate_date_label = _parse_qpu_metadata(value)
                if _is_missing_value(provider):
                    issues.append(_issue(display, field.line, "QPU_PROVIDER_REQUIRED", "physical QPU reports must provide a substantive provider component"))
                if _is_missing_value(device):
                    issues.append(_issue(display, field.line, "QPU_DEVICE_REQUIRED", "physical QPU reports must provide a substantive device component"))
                non_empty_dates = [d for d in cal_dates if d]
                has_malformed_date = duplicate_date_label or any(
                    not _is_valid_iso_date(d) and not _is_unknown_value(d)
                    for d in non_empty_dates
                )
                if verdict in _EXECUTED_VERDICTS:
                    if has_malformed_date or not any(_is_valid_iso_date(d) for d in non_empty_dates):
                        issues.append(_issue(display, field.line, "QPU_DATE_REQUIRED", "executed physical QPU reports must record a valid YYYY-MM-DD calibration or run date"))
                elif is_planned and has_malformed_date:
                    issues.append(_issue(display, field.line, "QPU_DATE_REQUIRED", "physical QPU calibration or run date must be a valid YYYY-MM-DD date or 'unknown' while planned"))
            elif execution == "classical GPU simulation":
                if not _has_concrete_gpu_hardware(value):
                    issues.append(_issue(display, field.line, "GPU_HARDWARE_REQUIRED", "classical GPU simulation reports must record concrete GPU/hardware details"))
            elif execution in {"ideal simulator", "noisy simulator"}:
                norm_sim = _strip_all_inline_code(value).lower()
                allowed_na = norm_sim in {"n/a", "na", "not applicable"}
                allowed_planned_unknown = is_planned and _is_unknown_value(value)
                if _is_missing_value(value) and not allowed_na and not allowed_planned_unknown:
                    issues.append(
                        _issue(
                            display,
                            field.line,
                            "MISSING_FIELD",
                            "simulator Provider, device, and device/calibration date must be 'N/A' or concrete host hardware",
                        )
                    )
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

    metrics = _metrics(report)
    if not report.metric_rows:
        line = report.sections.get("Baseline and measurements", 0)
        issues.append(_issue(display, line, "MISSING_BASELINE_TABLE", "missing required baseline metric table"))
        return issues

    other_row = metrics.get("Other project-specific measure")
    if other_row is not None and all(
        _is_blank_value(cell)
        for cell in (other_row.quantum, other_row.classical, other_row.threshold, other_row.notes)
    ):
        issues.append(
            _issue(
                display,
                other_row.line,
                "TEMPLATE_PLACEHOLDER",
                "untouched blank 'Other project-specific measure' row; populate it or remove the optional row",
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

    return issues


def _resolve_root(root):
    try:
        resolved = Path(root).resolve(strict=True)
    except FileNotFoundError:
        return None, _issue(".", 0, "INVALID_ROOT", f"repository root does not exist: {root}")
    except (OSError, RuntimeError) as error:
        return None, _issue(".", 0, "INVALID_ROOT", f"cannot resolve repository root: {error}")
    if not resolved.is_dir():
        return None, _issue(".", 0, "INVALID_ROOT", f"repository root is not a directory: {root}")
    return resolved, None


def _resolve_report_link(root: Path, target: str) -> tuple[Path | None, str | None, str | None]:
    if not target or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in target):
        return None, None, "INVALID_REPORT_LINK"
    if "<" in target or ">" in target:
        return None, None, "INVALID_REPORT_LINK"
    if "\\" in target or re.search(r"%(?:5c|2f)", target, re.IGNORECASE):
        return None, None, "INVALID_REPORT_LINK"
    try:
        parts = urlsplit(target)
    except ValueError:
        return None, None, "INVALID_REPORT_LINK"
    if parts.scheme or parts.netloc or parts.query or parts.fragment:
        return None, None, "INVALID_REPORT_LINK"

    decoded = unquote(parts.path)
    if (
        not decoded
        or "\\" in decoded
        or ":" in decoded
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in decoded)
        or any(ch.isspace() for ch in parts.path)
    ):
        return None, None, "INVALID_REPORT_LINK"

    candidate = Path(decoded)
    if decoded.startswith("/") or candidate.is_absolute() or candidate.drive:
        return None, None, "REPORT_PATH_ESCAPE"

    segments = decoded.split("/")
    depth = 0
    has_parent_segment = False
    canonical_segments: list[str] = []
    for idx, segment in enumerate(segments):
        if segment == "":
            return None, None, "INVALID_REPORT_LINK"
        if segment == ".":
            if idx == 0 and len(segments) > 1:
                continue
            return None, None, "INVALID_REPORT_LINK"
        if segment == "..":
            has_parent_segment = True
            depth -= 1
            if depth < 0:
                return None, None, "REPORT_PATH_ESCAPE"
        else:
            depth += 1
            canonical_segments.append(segment)

    if has_parent_segment or not canonical_segments or re.search(r"%2e", parts.path, re.IGNORECASE):
        return None, None, "INVALID_REPORT_LINK"

    # Check symlink path segments before calling .resolve() so symlink loops and
    # escaping symlinks report UNSAFE_REPORT_PATH rather than REPORT_PATH_ESCAPE.
    current = root
    for segment in canonical_segments:
        current = current / segment
        try:
            if current.is_symlink():
                return None, None, "UNSAFE_REPORT_PATH"
        except OSError:
            return None, None, "UNSAFE_REPORT_PATH"

    try:
        resolved = (root / candidate).resolve(strict=False)
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return None, None, "REPORT_PATH_ESCAPE"

    return resolved, "/".join(canonical_segments), None


def _exact_report_relpath(report_path: Path, root: Path) -> str | None:
    if report_path.is_absolute():
        try:
            return report_path.relative_to(root).as_posix()
        except ValueError:
            return None
    parts = [seg for seg in report_path.parts if seg != "."]
    return "/".join(parts) if parts else None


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


def validate_index(index_path, entries, reports, root, display_path=None):
    """Check bidirectional index/report consistency and local report links."""
    index_path = Path(index_path)
    display = index_path.name if display_path is None else str(display_path)
    root, root_error = _resolve_root(root)
    if root_error is not None:
        return [root_error]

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
    if not reports and not normal_entries and len(placeholders) != 1:
        issues.append(_issue(display, 0, "MISSING_PLACEHOLDER", "an empty ledger requires exactly one em-dash placeholder row"))

    for report in reports:
        report_id = _normalized_value(report, "ID")
        if not report_id or _is_missing_value(report_id):
            continue
        matches = [entry for entry in normal_entries if entry.id == report_id]
        if not matches:
            issues.append(_issue(display, 0, "MISSING_INDEX_ROW", f"report {report.path.name!r} has no matching index row"))

    for entry in normal_entries:
        resolved = None
        link_rel = None
        link_error = None
        if not entry.invalid_link:
            resolved, link_rel, link_error = _resolve_report_link(root, entry.report_target)

        if not entry.id:
            if link_error is not None:
                msg = (
                    "report link must target a real path without symlinks"
                    if link_error == "UNSAFE_REPORT_PATH"
                    else "report link must be a canonical GitHub-compatible local link inside the explicit root"
                )
                issues.append(_issue(display, entry.line, link_error, msg))
            continue

        matching_reports = reports_by_id.get(entry.id, [])
        report = _select_matching_report(entry, matching_reports, resolved, root)

        if report is None:
            issues.append(_issue(display, entry.line, "ORPHAN_INDEX_ROW", f"index ID {entry.id!r} has no matching report"))
        else:
            expected = (
                ("project", entry.project, _normalized_value(report, "Project")),
                ("execution", entry.execution, _normalized_value(report, "Execution type")),
                ("verdict", entry.verdict, _normalized_value(report, "Verdict")),
            )
            for name, actual, wanted in expected:
                if actual != wanted:
                    issues.append(_issue(display, entry.line, "INDEX_FIELD_MISMATCH", f"index {name} {actual!r} does not match report value {wanted!r}"))

        if link_error is not None:
            msg = (
                "report link must target a real path without symlinks"
                if link_error == "UNSAFE_REPORT_PATH"
                else "report link must be a canonical GitHub-compatible local link inside the explicit root"
            )
            issues.append(_issue(display, entry.line, link_error, msg))
        elif not entry.invalid_link and report is not None:
            resolved_report, ok = _safe_resolve_report_path(report.path, root)
            report_rel = _exact_report_relpath(report.path, root)
            if not ok:
                issues.append(_issue(display, entry.line, "UNSAFE_REPORT_PATH", f"cannot resolve report path for {entry.id!r}"))
            elif resolved != resolved_report or (report_rel is not None and link_rel != report_rel):
                issues.append(_issue(display, entry.line, "INDEX_LINK_MISMATCH", "index report link must target the matching report file"))

    return issues


def _sorted_issues(issues):
    return sorted(set(issues), key=lambda item: (item.path, item.line, item.code, item.message))


def _check_regular_file(path: Path, display: str, label: str, code: str) -> ValidationIssue | None:
    if path.is_symlink():
        return _issue(display, 0, code, f"{label} must be a regular file, not a symlink")
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        return _issue(display, 0, "READ_ERROR", f"cannot inspect {label}: {error}")
    if stat.S_ISDIR(mode):
        return _issue(display, 0, code, f"{label} must be a regular file, not a directory")
    if not stat.S_ISREG(mode):
        return _issue(display, 0, code, f"{label} must be a regular file")
    return None


def validate_repository(root):
    """Validate only EXPERIMENTS.md and direct experiments/*.md children."""
    root, root_error = _resolve_root(root)
    if root_error is not None:
        return [root_error]

    issues: list[ValidationIssue] = []
    index_path = root / "EXPERIMENTS.md"
    entries: list[IndexEntry] = []
    index_loaded = False

    if index_path.is_symlink():
        issues.append(_issue("EXPERIMENTS.md", 0, "UNSAFE_INDEX_PATH", "index must be a regular file, not a symlink"))
    elif not index_path.exists():
        issues.append(_issue("EXPERIMENTS.md", 0, "MISSING_INDEX", "missing EXPERIMENTS.md"))
    else:
        unsafe = _check_regular_file(index_path, "EXPERIMENTS.md", "index", "UNSAFE_INDEX_PATH")
        if unsafe is not None:
            issues.append(unsafe)
        else:
            entries, parsed_issues = parse_index(index_path, display_path="EXPERIMENTS.md")
            issues.extend(parsed_issues)
            parsed_codes = {item.code for item in parsed_issues}
            if "READ_ERROR" not in parsed_codes and "MISSING_INDEX_HEADER" not in parsed_codes:
                index_loaded = True

    reports: list[ExperimentReport] = []
    experiments_readable = True
    experiments = root / "experiments"
    if experiments.is_symlink():
        experiments_readable = False
        issues.append(_issue("experiments", 0, "UNSAFE_REPORT_PATH", "experiments must be a real directory, not a symlink"))
    elif experiments.exists():
        try:
            exp_mode = experiments.lstat().st_mode
        except OSError as error:
            experiments_readable = False
            issues.append(_issue("experiments", 0, "READ_ERROR", f"cannot inspect experiments directory: {error}"))
            exp_mode = None
        if exp_mode is not None and not stat.S_ISDIR(exp_mode):
            experiments_readable = False
            kind = "a regular file" if stat.S_ISREG(exp_mode) else "a non-directory"
            issues.append(_issue("experiments", 0, "UNSAFE_REPORT_PATH", f"experiments must be a real directory, not {kind}"))
        elif exp_mode is not None:
            try:
                report_paths = sorted(
                    (path for path in experiments.iterdir() if path.name.endswith(".md")),
                    key=lambda path: path.name,
                )
                experiments_resolved = experiments.resolve()
            except OSError as error:
                report_paths = []
                experiments_resolved = None
                experiments_readable = False
                issues.append(_issue("experiments", 0, "READ_ERROR", f"cannot list reports: {error}"))
            for path in report_paths:
                display = path.relative_to(root).as_posix()
                unsafe = _check_regular_file(path, display, "report", "UNSAFE_REPORT_PATH")
                if unsafe is not None:
                    issues.append(unsafe)
                    continue
                try:
                    resolved = path.resolve(strict=True)
                    resolved.relative_to(root)
                    if experiments_resolved is not None:
                        resolved.relative_to(experiments_resolved)
                except (OSError, RuntimeError, ValueError):
                    issues.append(_issue(display, 0, "UNSAFE_REPORT_PATH", "report must be a regular file inside the explicit root"))
                    continue
                report, parsed_issues = parse_report(path, display_path=display)
                issues.extend(parsed_issues)
                if not any(item.code == "READ_ERROR" for item in parsed_issues):
                    reports.append(report)

    for report in reports:
        display = report.path.relative_to(root).as_posix()
        issues.extend(validate_report(report, display_path=display))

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
            issues.append(_issue(display, _line(report, "ID"), "DUPLICATE_REPORT_ID", f"duplicate report ID {report_id!r}"))

    if index_loaded and experiments_readable:
        issues.extend(validate_index(index_path, entries, reports, root, display_path="EXPERIMENTS.md"))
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
        print(issue)
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
