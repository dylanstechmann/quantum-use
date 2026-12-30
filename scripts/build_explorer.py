#!/usr/bin/env python3
"""Build a deterministic, zero-dependency offline HTML explorer at ``docs/index.html``.

Pure Python 3.10+ standard-library generator for the ``quantum-use`` evidence
ledger. Reads only local repository documents and frozen JSON receipts, validates
the ledger fail-closed via ``tools/validate_experiments.py`` and
``tools/export_ledger_summary.py``, and emits a self-contained single-file HTML
workbench with zero external CDN, font, script, or network dependencies.

Usage:
  python3 scripts/build_explorer.py
  python3 scripts/build_explorer.py --check
  python3 scripts/build_explorer.py --root . --out docs/index.html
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

import tools.export_ledger_summary as els  # noqa: E402
import tools.validate_experiments as ve  # noqa: E402


__all__ = (
    "DEFAULT_OUT_RELATIVE",
    "EXPLORER_SCHEMA",
    "MAX_INPUT_BYTES",
    "ExplorerBuildError",
    "build_explorer_payload",
    "render_explorer_html",
    "main",
)

EXPLORER_SCHEMA = "quantum-use/offline-explorer/1"
DEFAULT_OUT_RELATIVE = Path("docs") / "index.html"
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_HTML_BYTES = 4 * 1024 * 1024

_HEADING_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_HEADING_H2_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_NUMBERED_RULE_RE = re.compile(r"^\s*(\d+)\.\s+\*\*([^*]+?)\*\*\.?\s*(.*)$")
_SHA256_INLINE_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-f]{64})(?![0-9a-fA-F])")


class ExplorerBuildError(RuntimeError):
    """Raised when inputs fail safety, schema, or validation checks."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_regular_bytes(path: Path, label: str, max_bytes: int = MAX_INPUT_BYTES) -> bytes:
    try:
        lstat_info = path.lstat()
    except OSError as error:
        raise ExplorerBuildError(f"cannot inspect {label}: {error}") from error
    if stat.S_ISLNK(lstat_info.st_mode) or path.is_symlink():
        raise ExplorerBuildError(f"refusing symbolic link for {label}: {path}")
    if not stat.S_ISREG(lstat_info.st_mode):
        raise ExplorerBuildError(f"{label} must be a regular file: {path}")
    if lstat_info.st_size > max_bytes:
        raise ExplorerBuildError(f"{label} exceeds {max_bytes} bytes: {path}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except OSError as error:
        raise ExplorerBuildError(f"cannot open {label}: {error}") from error
    try:
        fstat_info = os.fstat(fd)
        if not stat.S_ISREG(fstat_info.st_mode):
            raise ExplorerBuildError(f"{label} must be a regular file: {path}")
        if fstat_info.st_size > max_bytes:
            raise ExplorerBuildError(f"{label} exceeds {max_bytes} bytes: {path}")
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise ExplorerBuildError(f"{label} exceeds {max_bytes} bytes: {path}")
    return data


def _read_text(path: Path, label: str) -> str:
    raw = _read_regular_bytes(path, label)
    try:
        return raw.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError as error:
        raise ExplorerBuildError(f"{label}: invalid UTF-8 ({error})") from error


def _read_json(path: Path, label: str) -> tuple[Any, str]:
    raw = _read_regular_bytes(path, label)
    digest = _sha256_bytes(raw)

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ExplorerBuildError(f"{label}: duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def reject_constant(token: str) -> Any:
        raise ExplorerBuildError(f"{label}: non-standard JSON constant {token!r}")

    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExplorerBuildError(f"{label}: invalid JSON ({error})") from error
    return parsed, digest


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _unwrap_code(text: str) -> str:
    val = _normalize(text)
    if len(val) >= 2 and val.startswith("`") and val.endswith("`") and "`" not in val[1:-1]:
        return val[1:-1].strip()
    return val


def _strip_md_links(text: str) -> str:
    """Render inline Markdown as plain text: drop link targets, code backticks, and bold markers."""
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return plain.replace("`", "").replace("**", "")


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped.startswith("|") or not stripped.endswith("|"):
        return []
    inner = stripped[1:-1]
    cells: list[str] = []
    current: list[str] = []
    escaped = False
    for ch in inner:
        if escaped:
            current.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "|":
            cells.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if escaped:
        current.append("\\")
    cells.append("".join(current).strip())
    return cells


def _is_sep_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c.strip()) for c in cells)


def _extract_tables(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    tables: list[dict[str, Any]] = []
    idx = 0
    while idx < len(lines) - 1:
        headers = _split_table_row(lines[idx])
        if headers:
            sep = _split_table_row(lines[idx + 1])
            if len(sep) == len(headers) and _is_sep_row(sep):
                rows: list[list[str]] = []
                idx += 2
                while idx < len(lines):
                    cells = _split_table_row(lines[idx])
                    if len(cells) != len(headers):
                        break
                    rows.append([_normalize(c) for c in cells])
                    idx += 1
                tables.append({"headers": [_normalize(h) for h in headers], "rows": rows})
                continue
        idx += 1
    return tables


def _extract_h2_sections(text: str) -> dict[str, str]:
    matches = list(_HEADING_H2_RE.finditer(text))
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        name = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections[name] = text[start:end].strip()
    return sections


def _parse_preregistered_rules(section_text: str) -> list[dict[str, str]]:
    rules: list[dict[str, str]] = []
    for line in section_text.splitlines():
        m = _NUMBERED_RULE_RE.match(line)
        if m:
            rules.append(
                {
                    "number": m.group(1),
                    "title": m.group(2).strip().rstrip("."),
                    "detail": _strip_md_links(_normalize(m.group(3))),
                }
            )
    return rules


def _parse_experiment_report(root: Path, report_path: Path) -> dict[str, Any]:
    relative = report_path.relative_to(root).as_posix()
    text = _read_text(report_path, relative)
    raw_bytes = _read_regular_bytes(report_path, relative)
    report, parse_issues = ve.parse_report(report_path, display_path=relative)
    if parse_issues:
        raise ExplorerBuildError(f"failed to parse {relative}: {parse_issues[0]}")

    title_match = _HEADING_H1_RE.search(text)
    title = _strip_md_links(title_match.group(1).strip()) if title_match else report_path.stem

    def fval(name: str) -> str:
        field = report.fields.get(name)
        return _strip_md_links(_unwrap_code(field.value)) if field is not None else ""

    sections = _extract_h2_sections(text)
    baseline_tables = _extract_tables(sections.get("Baseline and measurements", ""))
    metrics_rows: list[dict[str, str]] = []
    if baseline_tables:
        first_table = baseline_tables[0]
        hdrs = [h.lower() for h in first_table["headers"]]
        for row in first_table["rows"]:
            mapped = dict(zip(hdrs, row))
            metrics_rows.append(
                {
                    "metric": _strip_md_links(mapped.get("metric", "")),
                    "quantum": _strip_md_links(mapped.get("quantum result", "")),
                    "classical": _strip_md_links(mapped.get("classical baseline", "")),
                    "threshold": _strip_md_links(mapped.get("useful threshold", "")),
                    "notes": _strip_md_links(mapped.get("notes / uncertainty", "")),
                }
            )

    rules = _parse_preregistered_rules(sections.get("Preregistered analysis rules", ""))
    pre_exec_notes = _strip_md_links(_normalize(sections.get("Pre-execution notes", "")))
    robustness_notes = _strip_md_links(_normalize(sections.get("Robustness checks", "")))
    claimed_hashes = sorted(set(_SHA256_INLINE_RE.findall(text)))

    return {
        "id": fval("ID"),
        "title": title,
        "date_utc": fval("Date (UTC)"),
        "project": fval("Project"),
        "revision": fval("Project revision / commit"),
        "contributors": fval("Owner or agent contributors"),
        "human_review": fval("Human review"),
        "human_reviewed": fval("Human review").lower() != "not reviewed",
        "verdict": fval("Verdict"),
        "execution_type": fval("Execution type"),
        "project_decision": fval("Project decision").lower(),
        "report_path": relative,
        "report_sha256": _sha256_bytes(raw_bytes),
        "task": fval("Project task"),
        "classical_method": fval("Current classical method"),
        "hypothesis": fval("Hypothesis"),
        "success_threshold": fval("Success threshold"),
        "why_candidate": fval("Why quantum is a candidate"),
        "algorithm": fval("Algorithm / model"),
        "framework": fval("Framework and version"),
        "hardware": fval("Provider, device, and device/calibration date"),
        "problem_size": fval("Problem size"),
        "circuit_details": fval("Circuit details"),
        "input_data": fval("Input and evaluation data"),
        "execution_outcome": fval("Execution outcome"),
        "task_validity_outcome": fval("Task-validity outcome"),
        "comparison_outcome": fval("Comparison outcome"),
        "limitations": fval("Limitations"),
        "decision_reason": fval("Reason"),
        "what_would_change": fval("What would change the decision"),
        "next_step": fval("Next step and owner"),
        "metrics": metrics_rows,
        "preregistered_rules": rules,
        "pre_execution_notes": pre_exec_notes,
        "robustness_notes": robustness_notes,
        "claimed_hashes": claimed_hashes,
    }


def _parse_index_questions(root: Path) -> dict[str, str]:
    path = root / "EXPERIMENTS.md"
    if not path.is_file():
        return {}
    tables = _extract_tables(_read_text(path, "EXPERIMENTS.md"))
    questions: dict[str, str] = {}
    for table in tables:
        hdrs = [h.lower() for h in table["headers"]]
        if "id" in hdrs and "question" in hdrs:
            for row in table["rows"]:
                mapped = dict(zip(hdrs, row))
                exp_id = _unwrap_code(mapped.get("id", ""))
                if exp_id and exp_id not in ("—", "-"):
                    questions[exp_id] = _strip_md_links(mapped.get("question", ""))
    return questions


def _parse_candidates_full(root: Path) -> list[dict[str, str]]:
    path = root / "CANDIDATES.md"
    if not path.is_file():
        return []
    tables = _extract_tables(_read_text(path, "CANDIDATES.md"))
    result: list[dict[str, str]] = []
    for table in tables:
        hdrs = [h.lower() for h in table["headers"]]
        if "candidate" in hdrs:
            for row in table["rows"]:
                mapped = dict(zip(hdrs, row))
                candidate = _strip_md_links(_unwrap_code(mapped.get("candidate", "")))
                if candidate:
                    result.append(
                        {
                            "candidate": candidate,
                            "project": _strip_md_links(_unwrap_code(mapped.get("project", ""))),
                            "quantum_approach": _strip_md_links(mapped.get("possible quantum approach", "")),
                            "classical_comparison": _strip_md_links(mapped.get("classical comparison", "")),
                            "current_state": _strip_md_links(mapped.get("current state", "")),
                        }
                    )
            break
    return result


def _parse_roadmap_tiers(root: Path) -> dict[str, Any]:
    path = root / "ROADMAP.md"
    if not path.is_file():
        return {"present": False, "tiers": [], "non_goals": []}
    text = _read_text(path, "ROADMAP.md")
    sections = _extract_h2_sections(text)
    tiers: list[dict[str, str]] = []
    tier_tables = _extract_tables(sections.get("Compute-tier escalation ladder", ""))
    if tier_tables:
        hdrs = [h.lower() for h in tier_tables[0]["headers"]]
        for row in tier_tables[0]["rows"]:
            mapped = dict(zip(hdrs, row))
            tiers.append(
                {
                    "tier": _unwrap_code(mapped.get("tier", "")),
                    "execution_type": _strip_md_links(mapped.get("execution type", "")),
                    "spend_limit": _unwrap_code(mapped.get("spend limit", "")),
                    "entry_requirement": _strip_md_links(mapped.get("entry requirement", "")),
                    "stop_condition": _strip_md_links(mapped.get("stop / defer condition", "")),
                }
            )
    non_goals: list[str] = []
    for line in sections.get("Non-goals and standing guardrails", "").splitlines():
        if line.strip().startswith("- "):
            non_goals.append(_strip_md_links(_normalize(line.strip()[2:].replace("**", ""))))
    return {"present": True, "tiers": tiers, "non_goals": non_goals}


def _parse_reviews(root: Path) -> list[dict[str, Any]]:
    reviews_dir = root / "reviews"
    if not reviews_dir.is_dir():
        return []
    reviews: list[dict[str, Any]] = []
    for path in sorted(reviews_dir.iterdir(), key=lambda p: p.name):
        if not path.name.endswith(".md"):
            continue
        relative = path.relative_to(root).as_posix()
        raw = _read_regular_bytes(path, relative)
        text = raw.decode("utf-8").replace("\r\n", "\n")
        title_match = _HEADING_H1_RE.search(text)
        title = title_match.group(1).strip() if title_match else path.stem
        sections = _extract_h2_sections(text)
        tables = _extract_tables(text)
        bullets: list[str] = []
        for sec_name in ("Findings", "Inventory conclusion", "Conclusions for `quantum-use`"):
            sec_text = sections.get(sec_name, "")
            for line in sec_text.splitlines():
                stripped = line.strip()
                if stripped.startswith("- ") or re.match(r"^\d+\.\s+", stripped):
                    cleaned = re.sub(r"^(?:-\s+|\d+\.\s+)", "", stripped)
                    bullets.append(_strip_md_links(_normalize(cleaned.replace("**", ""))))
        reviews.append(
            {
                "path": relative,
                "sha256": _sha256_bytes(raw),
                "title": title,
                "purpose": _strip_md_links(_normalize(sections.get("Purpose", ""))),
                "method": _strip_md_links(_normalize(sections.get("Method", ""))),
                "attribution": _strip_md_links(_normalize(sections.get("Attribution and review", ""))),
                "highlights": bullets[:16],
                "tables": [
                    {
                        "headers": t["headers"],
                        "rows": [[_strip_md_links(c) for c in r] for r in t["rows"]],
                    }
                    for t in tables
                ],
            }
        )
    return reviews


def _extract_protocol_rules(root: Path) -> dict[str, Any]:
    readme_path = root / "README.md"
    ground_rules: list[str] = []
    verdicts: list[dict[str, str]] = []
    if readme_path.is_file():
        sections = _extract_h2_sections(_read_text(readme_path, "README.md"))
        for line in sections.get("Ground rules", "").splitlines():
            if line.strip().startswith("- "):
                ground_rules.append(_strip_md_links(_normalize(line.strip()[2:])))
        for line in sections.get("Verdicts", "").splitlines():
            m = re.match(r"^\s*-\s+`([^`]+)`\s*[—-]\s*(.+)$", line)
            if m:
                verdicts.append({"token": m.group(1).strip(), "description": _strip_md_links(_normalize(m.group(2)))})
    return {"ground_rules": ground_rules, "verdicts": verdicts}


def _extract_robotics_analytics(root: Path) -> dict[str, Any]:
    exp1_path = root / "experiments" / "EXP-001" / "results.json"
    exp2_path = root / "experiments" / "EXP-002" / "results.json"
    exp2_rob_path = root / "experiments" / "EXP-002" / "robustness.json"
    exp3_path = root / "experiments" / "EXP-003" / "results.json"

    data: dict[str, Any] = {"present": False, "exp001": None, "exp002": None, "exp003": None}

    if exp1_path.is_file():
        raw1, sha1 = _read_json(exp1_path, "experiments/EXP-001/results.json")
        depths = []
        for depth_key in ("p1", "p2", "p3"):
            item = raw1["qaoa_summary"][depth_key]
            depths.append(
                {
                    "depth": item["depth"],
                    "label": depth_key,
                    "mean_best_gap_pct": round(item["mean_best_restart_gap_pct"], 4),
                    "mean_all_seeds_gap_pct": round(item["mean_all_seeds_gap_pct"], 4),
                    "mean_raw_feasible_pct": round(item["mean_raw_shot_feasible_rate_pct"], 4),
                    "exact_feasible_prob_pct": round(item["mean_exact_feasible_prob_pct"], 4),
                    "exact_optimal_prob_pct": round(item["mean_exact_optimal_prob_pct"], 4),
                    "median_5_restart_time_s": round(item["median_instance_5_restart_time_s"], 4),
                    "median_single_restart_time_s": round(item["median_single_restart_time_s"], 4),
                    "mean_cx_gates": round(item["mean_two_qubit_cx_gates"], 1),
                    "seed_runs_feasible": item["seed_runs_with_feasible_shot"],
                    "total_seed_runs": item["total_seed_runs"],
                }
            )
        milp = raw1["milp_highs_summary"]
        data["exp001"] = {
            "receipt_sha256": sha1,
            "num_qubits": raw1["config"]["num_qubits"],
            "num_instances": raw1["config"]["num_instances"],
            "feasible_states": raw1["config"]["feasible_state_count"],
            "total_states": raw1["config"]["total_basis_states"],
            "shots": raw1["config"]["shots"],
            "thresholds": raw1["preregistered_thresholds"],
            "milp_highs": {
                "feasible_rate_pct": milp["feasible_rate_pct"],
                "mean_gap_pct": milp["mean_optimality_gap_pct"],
                "median_time_ms": round(milp["median_solve_time_s"] * 1000.0, 3),
                "mean_time_ms": round(milp["mean_solve_time_s"] * 1000.0, 3),
                "max_time_ms": round(milp["max_solve_time_s"] * 1000.0, 3),
                "total_time_s": round(milp["total_solve_time_s"], 4),
            },
            "qaoa_depths": depths,
        }
        data["present"] = True

    if exp2_path.is_file():
        raw2, sha2 = _read_json(exp2_path, "experiments/EXP-002/results.json")
        rob_summary = {}
        rob_sha = None
        if exp2_rob_path.is_file():
            raw2r, rob_sha = _read_json(exp2_rob_path, "experiments/EXP-002/robustness.json")
            rob_summary = raw2r.get("summary", {})

        classical_by_n: dict[str, Any] = {}
        for n_str, cl in raw2["summary"]["classical"].items():
            rnd = raw2["summary"]["random"][n_str]
            classical_by_n[n_str] = {
                "instances": cl["instances"],
                "enumeration_ms": round(cl["enumeration"]["median_time_s"] * 1000.0, 3),
                "highs_ms": round(cl["highs"]["median_time_s"] * 1000.0, 3),
                "cpsat_ms": round(cl["cpsat"]["median_time_s"] * 1000.0, 3),
                "local_search_candidates": round(cl["local_search_median_candidates"], 2),
                "random_candidates": round(rnd["median_candidates"], 2),
            }

        quantum_configs: dict[str, Any] = {}
        for cfg_name, by_n in raw2["summary"]["quantum"].items():
            rob_cfg = rob_summary.get(cfg_name, {})
            rob_sizes = rob_cfg.get("sizes", {})
            sizes_out: dict[str, Any] = {}
            for n_str, metrics in by_n.items():
                r = rob_sizes.get(n_str, {})
                sizes_out[n_str] = {
                    "median_ratio": round(metrics["median_ratio_to_local_search"], 4),
                    "ci95": [round(x, 4) for x in metrics["ratio_interval_95"]],
                    "median_shots": round(metrics["median_candidates"], 2),
                    "feasible_pct": round(metrics["mean_feasible_shot_rate"] * 100.0, 2),
                    "median_cx": int(round(metrics["median_two_qubit_gates"])),
                    "median_time_s": round(metrics["median_time_s"], 5),
                    "thresholds": metrics["thresholds"],
                    "robustness_no_repeats": round(r["no_repeats"], 4) if "no_repeats" in r else None,
                    "robustness_cost_layers": round(r["cost_layers"], 4) if "cost_layers" in r else None,
                    "robustness_both": round(r["both"], 4) if "both" in r else None,
                    "largest_gate_error": r.get("largest_gate_error"),
                }
            quantum_configs[cfg_name] = {
                "sizes": sizes_out,
                "passes_robustness_both": bool(rob_cfg.get("passes_at_every_size", {}).get("both", False)),
            }

        data["exp002"] = {
            "receipt_sha256": sha2,
            "robustness_sha256": rob_sha,
            "decision_rule_outcome": raw2.get("decision_rule_outcome", ""),
            "classical_by_n": classical_by_n,
            "quantum": quantum_configs,
        }
        data["present"] = True

    if exp3_path.is_file():
        raw3, sha3 = _read_json(exp3_path, "experiments/EXP-003/results.json")
        cl3: dict[str, Any] = {}
        for n_str, cl in raw3["summary"]["classical"].items():
            cl3[n_str] = {
                "instances": cl["instances"],
                "local_search_candidates": round(cl["local_search"], 2),
                "tabu_candidates": round(cl["tabu"], 2),
                "enumeration_ms": round(cl["enumeration"]["median_time_s"] * 1000.0, 3),
                "highs_ms": round(cl["highs"]["median_time_s"] * 1000.0, 3),
                "highs_proven": cl["highs"]["proven_optimal"],
                "cpsat_ms": round(cl["cpsat"]["median_time_s"] * 1000.0, 3),
                "cpsat_proven": cl["cpsat"]["proven_optimal"],
            }

        part_a: dict[str, Any] = {}
        part_b: dict[str, Any] = {}
        for cfg_name, cfg_obj in raw3["summary"]["quantum"].items():
            part_a[cfg_name] = {}
            for n_str, item in cfg_obj.get("part_a", {}).items():
                part_a[cfg_name][n_str] = {
                    "median_shots": round(item["median_shots"], 2),
                    "median_cx": int(round(item["median_cx"])),
                    "local_search_ratio": round(item["ratio"]["local_search"]["median"], 4),
                    "local_search_ci95": [round(x, 4) for x in item["ratio"]["local_search"]["interval_95"]],
                    "tabu_ratio": round(item["ratio"]["tabu"]["median"], 4),
                    "tabu_ci95": [round(x, 4) for x in item["ratio"]["tabu"]["interval_95"]],
                    "tabu_instances_within_05": item["ratio"]["tabu"]["instances_within"],
                    "mean_best_gap_pct": round(item["mean_best_gap_pct"], 4),
                    "seed_std_pp": round(item["seed_std_pp"], 4),
                }
            part_b[cfg_name] = {}
            for n_str, item in cfg_obj.get("part_b", {}).items():
                noise_rows = []
                for row in item.get("noise", []):
                    noise_rows.append(
                        {
                            "prepare": bool(row["prepare"]),
                            "cx_error": row["cx_error"],
                            "readout_error": row["readout_error"],
                            "median_cx": int(round(row["median_cx"])),
                            "feasible_pct": round(row["feasible_rate"] * 100.0, 3),
                            "optimum_kept_pct": round(row["optimum_kept"] * 100.0, 3)
                            if "optimum_kept" in row
                            else None,
                            "check5_bound_pct": round(row["check_5_survival"] * 100.0, 3)
                            if "check_5_survival" in row
                            else None,
                            "local_search_ratio": round(row["ratio"]["local_search"]["median"], 4),
                            "tabu_ratio": round(row["ratio"]["tabu"]["median"], 4),
                        }
                    )
                part_b[cfg_name][n_str] = noise_rows

        data["exp003"] = {
            "receipt_sha256": sha3,
            "decision_rule_outcome": raw3.get("decision_rule_outcome", ""),
            "cross_check_n3": raw3["summary"].get("cross_check_n3", {}),
            "classical_by_n": cl3,
            "part_a": part_a,
            "part_b": part_b,
        }
        data["present"] = True

    return data


def _extract_chemistry_analytics(root: Path) -> dict[str, Any]:
    tier0_path = root / "experiments" / "EXP-004" / "tier0_baseline.json"
    res4_path = root / "experiments" / "EXP-004" / "results.json"

    if not (tier0_path.is_file() and res4_path.is_file()):
        return {"present": False}

    t0, sha_t0 = _read_json(tier0_path, "experiments/EXP-004/tier0_baseline.json")
    r4, sha_r4 = _read_json(res4_path, "experiments/EXP-004/results.json")

    geoms_order = ("f00", "f05", "f10")
    spaces_order = ("cas4", "cas6", "cas8")
    ansatze_order = ("uccsd", "uccgsd2", "qnp_hea")
    ansatz_labels = {
        "uccsd": "UCCSD (D2h Ag)",
        "uccgsd2": "2-UCCGSD (D2h Ag)",
        "qnp_hea": "QNP-HEA (C1 singlet)",
    }

    tier0_rows: list[dict[str, Any]] = []
    for sp in spaces_order:
        for gm in geoms_order:
            g_obj = t0["geometries"][gm]
            sp_obj = g_obj["active_spaces"][sp]
            fci = sp_obj["fci"]
            ac = sp_obj["active_classical"]
            jw = sp_obj["jw_summary"]
            tier0_rows.append(
                {
                    "space": sp,
                    "geometry": gm,
                    "geometry_label": g_obj["label"],
                    "r_cu_cu_a": g_obj["r_cu_cu_angstrom"],
                    "r_o_o_a": g_obj["r_o_o_angstrom"],
                    "n_qubits": sp_obj["n_qubits"],
                    "c1_s0_ha": round(fci["energy_ha"], 6),
                    "d2h_ag_ha": round(fci["d2h_ag_singlet_energy_ha"], 6),
                    "t1_minus_s0_mha": round(fci["triplet_minus_singlet_gap_mha"], 2),
                    "ccsd_t_err_c1_mha": round(ac["ccsd_t"]["error_vs_fci_mha"], 2),
                    "ccsd_t_err_ag_mha": round(ac["ccsd_t"]["error_vs_ag_fci_mha"], 2),
                    "casci_time_s": round(fci["casci_wall_time_s"], 3),
                    "jw_terms": jw["num_pauli_terms"],
                    "lambda_ha": round(jw["one_norm_non_identity_ha"], 2),
                    "c0_sq_ag": round(fci["d2h_ag_hf_overlap_sq"], 4),
                    "c0_sq_c1": round(fci["hf_overlap_sq"], 4),
                }
            )

    iso_full = t0["isomerization_summary"]["full_basis"]
    iso_act = t0["isomerization_summary"]["active_spaces"]
    isomerization_gaps = [
        {"method": "Full-basis RHF", "delta_e_mha": round(iso_full["rhf"]["delta_e_mha"], 2), "category": "full_basis"},
        {"method": "Full-basis BS-UHF", "delta_e_mha": round(iso_full["bs_uhf"]["delta_e_mha"], 2), "category": "full_basis"},
        {"method": "Full-basis MP2", "delta_e_mha": round(iso_full["mp2_all_explicit"]["delta_e_mha"], 2), "category": "full_basis"},
        {"method": "Full-basis fc-CCSD", "delta_e_mha": round(iso_full["ccsd_fc10"]["delta_e_mha"], 2), "category": "full_basis"},
        {"method": "Full-basis fc-CCSD(T)", "delta_e_mha": round(iso_full["ccsd_t_fc10"]["delta_e_mha"], 2), "category": "full_basis"},
        {"method": "Active CASCI cas4 (8q)", "delta_e_mha": round(iso_act["cas4"]["fci"]["delta_e_mha"], 2), "category": "active_fci"},
        {"method": "Active CASCI cas6 (12q)", "delta_e_mha": round(iso_act["cas6"]["fci"]["delta_e_mha"], 2), "category": "active_fci"},
        {"method": "Active CASCI cas8 C1 (16q)", "delta_e_mha": round(iso_act["cas8"]["fci"]["delta_e_mha"], 2), "category": "active_fci"},
        {"method": "Active CASCI cas8 D2h Ag", "delta_e_mha": round(iso_act["cas8"]["fci_d2h_ag"]["delta_e_mha"], 2), "category": "active_fci"},
    ]

    vqe_matrix: list[dict[str, Any]] = []
    noise_sweeps: dict[str, Any] = {}
    qwc_caps = {"cas4": 1_000_000, "cas6": 2_000_000, "cas8": 5_000_000}

    for ans in ansatze_order:
        ans_scoring = r4["scoring"]["ansatze"][ans]["active_spaces"]
        ans_raw = r4["ansatze"][ans]["active_spaces"]
        for sp in spaces_order:
            sp_sc = ans_scoring[sp]
            ideal_pg = sp_sc["ideal"]["per_geometry"]
            noisy_pg = sp_sc["primary_noisy"]["per_geometry"]
            cx_counts = [ans_raw[sp]["geometries"][gm]["circuit_stats"]["n_2q_gates"] for gm in geoms_order]
            cx_depths = [ans_raw[sp]["geometries"][gm]["circuit_stats"]["cx_depth"] for gm in geoms_order]
            n_params = [ans_raw[sp]["geometries"][gm]["circuit_stats"]["n_params"] for gm in geoms_order]

            per_geom_out: dict[str, Any] = {}
            sweep_by_geom: dict[str, list[dict[str, Any]]] = {}
            for gm in geoms_order:
                ref_ha = ideal_pg[gm]["ref_energy_ha"]
                per_geom_out[gm] = {
                    "ideal_err_mha": round(ideal_pg[gm]["mean_error_mha"], 3),
                    "ideal_std_mha": round(ideal_pg[gm]["seed_std_sample_mha"], 3),
                    "ideal_qwc_max": int(ideal_pg[gm]["max_qwc_shots"]),
                    "ideal_s2_max": round(ideal_pg[gm]["max_abs_s_squared"], 6),
                    "ideal_seeds_pass": int(ideal_pg[gm]["seeds_within_1p6_mha"]),
                    "noisy_err_mha": round(noisy_pg[gm]["mean_error_mha"], 3),
                    "noisy_se_mha": round(noisy_pg[gm]["max_energy_se_mha"], 3),
                    "noisy_qwc_max": int(noisy_pg[gm]["max_qwc_shots"]),
                    "noisy_s2_max": round(noisy_pg[gm]["max_abs_s_squared"], 5),
                    "noisy_seeds_pass": int(noisy_pg[gm]["seeds_within_1p6_mha"]),
                }
                sw_list = []
                for pt in ans_raw[sp]["geometries"][gm]["noise_sweep"]:
                    sw_list.append(
                        {
                            "p_2q": pt["p_2q"],
                            "rem_err_mha": round((pt["energy_rem_p_ro_1e3_ha"] - ref_ha) * 1000.0, 3),
                            "raw_err_mha": round((pt["energy_raw_p_ro_1e3_ha"] - ref_ha) * 1000.0, 3),
                            "readout_bias_mha": round(pt["readout_bias_mha"], 3),
                            "s_squared": round(pt["s_squared"], 5),
                        }
                    )
                sweep_by_geom[gm] = sw_list

            noise_sweeps[f"{ans}:{sp}"] = sweep_by_geom
            vqe_matrix.append(
                {
                    "ansatz": ans,
                    "ansatz_label": ansatz_labels[ans],
                    "target_symmetry": r4["ansatze"][ans]["target_symmetry"],
                    "space": sp,
                    "cx_min": min(cx_counts),
                    "cx_max": max(cx_counts),
                    "cx_depth_min": min(cx_depths),
                    "cx_depth_max": max(cx_depths),
                    "params_min": min(n_params),
                    "params_max": max(n_params),
                    "qwc_cap": qwc_caps[sp],
                    "ideal_passed": bool(sp_sc["ideal"]["passed"]),
                    "ideal_delta_e_err_mha": round(sp_sc["ideal"]["delta_e_error_mha"], 3),
                    "noisy_passed": bool(sp_sc["primary_noisy"]["passed"]),
                    "noisy_delta_e_err_mha": round(sp_sc["primary_noisy"]["delta_e_error_mha"], 3),
                    "noisy_max_se_mha": round(max(noisy_pg[g]["max_energy_se_mha"] for g in geoms_order), 2),
                    "noisy_max_s2": round(max(noisy_pg[g]["max_abs_s_squared"] for g in geoms_order), 4),
                    "noisy_max_qwc": int(max(noisy_pg[g]["max_qwc_shots"] for g in geoms_order)),
                    "ideal_max_qwc": int(max(ideal_pg[g]["max_qwc_shots"] for g in geoms_order)),
                    "ideal_mean_err_mha": round(sum(ideal_pg[g]["mean_error_mha"] for g in geoms_order) / 3.0, 3),
                    "noisy_mean_err_mha": round(sum(noisy_pg[g]["mean_error_mha"] for g in geoms_order) / 3.0, 3),
                    "per_geometry": per_geom_out,
                    "ideal_gates": sp_sc["ideal"]["gates"],
                    "noisy_gates": sp_sc["primary_noisy"]["gates"],
                }
            )

    qpe_rows: list[dict[str, Any]] = []
    for sp in spaces_order:
        for gm in geoms_order:
            q = r4["qpe_resources"][sp][gm]
            qpe_rows.append(
                {
                    "space": sp,
                    "geometry": gm,
                    "n_system_qubits": q["n_system_qubits"],
                    "non_id_terms": q["num_non_identity_terms"],
                    "lambda_ha": round(q["one_norm_non_identity_ha"], 2),
                    "walk_queries": q["walk_operator_queries"],
                    "logical_qubits": q["logical_qubits_pauli_lcu"],
                    "total_toffolis": q["total_toffoli_pauli_lcu_upper"],
                    "total_t_gates": q["total_t_gates_pauli_lcu_upper"],
                    "hf_rep_ag": round(q["hf_repetition_factor_d2h_ag"], 2)
                    if q.get("hf_repetition_factor_d2h_ag") is not None
                    else None,
                    "hf_rep_c1": round(q["hf_repetition_factor_c1"], 2)
                    if q.get("hf_repetition_factor_c1") is not None
                    else None,
                }
            )

    return {
        "present": True,
        "tier0_sha256": sha_t0,
        "results_sha256": sha_r4,
        "chemical_accuracy_mha": 1.6,
        "operational": {
            "total_wall_time_s": round(r4["operational"]["total_wall_time_s"], 2),
            "total_cpu_time_s": round(r4["operational"]["total_cpu_time_s"], 2),
            "marginal_cloud_cost_usd": r4["operational"]["marginal_cloud_cost_usd"],
            "colab_compute_units": r4["operational"]["colab_compute_units"],
        },
        "tier0_rows": tier0_rows,
        "isomerization_gaps": isomerization_gaps,
        "vqe_matrix": vqe_matrix,
        "noise_sweeps": noise_sweeps,
        "qpe_rows": qpe_rows,
    }


def _extract_scope_inventory(root: Path) -> dict[str, Any]:
    path = root / "scope-baseline.json"
    if not path.is_file():
        return {"present": False, "frozen_evidence": []}
    parsed, digest = _read_json(path, "scope-baseline.json")
    frozen = parsed.get("frozen_evidence", {})
    frozen_list = [{"path": k, "sha256": v} for k, v in sorted(frozen.items())]
    return {
        "present": True,
        "sha256": digest,
        "schema_version": parsed.get("schema_version"),
        "generated_at_utc": parsed.get("generated_at_utc"),
        "head_commit_at_generation": parsed.get("head_commit_at_generation"),
        "protected_file_count": len(parsed.get("protected_files", {})),
        "frozen_evidence_count": len(frozen_list),
        "frozen_evidence": frozen_list,
    }


def build_explorer_payload(root: Path) -> dict[str, Any]:
    """Validate the repository ledger and assemble the canonical explorer payload."""
    resolved = Path(root).resolve()
    summary, issues = els.build_summary(resolved)
    if issues or summary is None:
        details = "; ".join(str(i) for i in issues[:5])
        raise ExplorerBuildError(f"ledger validation failed: {details}")

    questions = _parse_index_questions(resolved)
    experiments_dir = resolved / "experiments"
    reports: list[dict[str, Any]] = []
    if experiments_dir.is_dir():
        for path in sorted(experiments_dir.iterdir(), key=lambda p: p.name):
            if path.name.endswith(".md"):
                rec = _parse_experiment_report(resolved, path)
                rec["index_question"] = questions.get(rec["id"], rec["task"])
                reports.append(rec)
    reports.sort(key=lambda r: r["id"])

    return {
        "schema": EXPLORER_SCHEMA,
        "ledger_summary": summary,
        "experiments": reports,
        "candidates": _parse_candidates_full(resolved),
        "roadmap": _parse_roadmap_tiers(resolved),
        "reviews": _parse_reviews(resolved),
        "protocol": _extract_protocol_rules(resolved),
        "robotics": _extract_robotics_analytics(resolved),
        "chemistry": _extract_chemistry_analytics(resolved),
        "scope_inventory": _extract_scope_inventory(resolved),
    }


def _safe_embed_json(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


_CSS = r"""
:root {
  color-scheme: light dark;
  --bg: #f6f4ee;
  --surface: #ffffff;
  --surface-2: #efeae0;
  --surface-hover: #e7e0d2;
  --fg: #141921;
  --muted: #4e5766;
  --faint: #6f7887;
  --border: #dcd6c8;
  --border-strong: #bfb7a4;

  --teal: #0b6b53;
  --teal-soft: rgba(13, 122, 95, 0.11);
  --sky: #0369a1;
  --sky-soft: rgba(3, 105, 161, 0.12);
  --amber: #8a4f03;
  --amber-soft: rgba(180, 83, 9, 0.13);
  --rose: #b83227;
  --rose-soft: rgba(184, 50, 39, 0.12);
  --violet: #5b21b6;
  --violet-soft: rgba(91, 33, 182, 0.11);

  --shadow: 0 1px 2px rgba(20, 25, 33, 0.06), 0 4px 14px rgba(20, 25, 33, 0.04);
  --radius-sm: 6px;
  --radius-md: 12px;
  --radius-lg: 16px;

  --font-serif: "Iowan Old Style", "Palatino Linotype", Georgia, "Times New Roman", serif;
  --font-sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}

[data-theme="light"] {
  color-scheme: light;
}

[data-theme="dark"] {
  color-scheme: dark;
  --bg: #0b0e14;
  --surface: #131822;
  --surface-2: #1b2230;
  --surface-hover: #242e40;
  --fg: #eef1f6;
  --muted: #98a3b8;
  --faint: #758299;
  --border: #263042;
  --border-strong: #3b4963;

  --teal: #34d399;
  --teal-soft: rgba(52, 211, 153, 0.15);
  --sky: #38bdf8;
  --sky-soft: rgba(56, 189, 248, 0.17);
  --amber: #fbbf24;
  --amber-soft: rgba(251, 191, 36, 0.16);
  --rose: #fb7185;
  --rose-soft: rgba(251, 113, 133, 0.17);
  --violet: #a78bfa;
  --violet-soft: rgba(167, 139, 250, 0.17);

  --shadow: 0 2px 10px rgba(0, 0, 0, 0.38);
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0b0e14;
    --surface: #131822;
    --surface-2: #1b2230;
    --surface-hover: #242e40;
    --fg: #eef1f6;
    --muted: #98a3b8;
    --faint: #758299;
    --border: #263042;
    --border-strong: #3b4963;

    --teal: #34d399;
    --teal-soft: rgba(52, 211, 153, 0.15);
    --sky: #38bdf8;
    --sky-soft: rgba(56, 189, 248, 0.17);
    --amber: #fbbf24;
    --amber-soft: rgba(251, 191, 36, 0.16);
    --rose: #fb7185;
    --rose-soft: rgba(251, 113, 133, 0.17);
    --violet: #a78bfa;
    --violet-soft: rgba(167, 139, 250, 0.17);

    --shadow: 0 2px 10px rgba(0, 0, 0, 0.38);
  }
}

*, *::before, *::after { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: var(--font-sans);
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}

body {
  accent-color: var(--teal);
  min-height: 100dvh;
  display: flex;
  flex-direction: column;
}

.skip-link {
  position: absolute;
  left: -9999px;
  top: 8px;
  background: var(--fg);
  color: var(--bg);
  padding: 8px 14px;
  border-radius: var(--radius-sm);
  font-weight: 600;
  text-decoration: none;
  z-index: 200;
}
.skip-link:focus { left: 12px; }

.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip: rect(0, 0, 0, 0);
  white-space: nowrap;
  border: 0;
}

:focus-visible {
  outline: 2px solid var(--sky);
  outline-offset: 2px;
}

.site-header {
  position: sticky;
  top: 0;
  z-index: 40;
  background: var(--bg);
  border-bottom: 1px solid var(--border);
}

.header-inner {
  width: min(1240px, 100%);
  margin: 0 auto;
  padding: 12px 18px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 16px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.brand-mark {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  display: grid;
  place-items: center;
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 0.92rem;
  color: var(--teal);
  flex-shrink: 0;
}

.brand-title {
  margin: 0;
  font-family: var(--font-serif);
  font-size: 1.25rem;
  font-weight: 700;
  letter-spacing: -0.015em;
  line-height: 1.2;
}

.brand-sub {
  margin: 2px 0 0;
  font-size: 0.82rem;
  color: var(--muted);
}

.header-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--fg);
  border-radius: var(--radius-sm);
  padding: 6px 12px;
  font-family: var(--font-sans);
  font-size: 0.84rem;
  font-weight: 600;
  cursor: pointer;
  transition: border-color 140ms ease, background-color 140ms ease;
}

.btn:hover {
  border-color: var(--teal);
  background: var(--surface-2);
}

.btn-primary {
  border-color: var(--teal);
  background: var(--teal-soft);
  color: var(--teal);
}

.btn-sm {
  padding: 4px 10px;
  font-size: 0.78rem;
}

.container {
  width: min(1240px, 100%);
  margin: 0 auto;
  padding: 18px 18px 40px;
  flex: 1;
}

.scope-banner {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 4px solid var(--amber);
  border-radius: var(--radius-md);
  padding: 16px 18px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
}

.scope-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px 18px;
}

.scope-kicker {
  font-family: var(--font-mono);
  font-size: 0.74rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--amber);
  margin-bottom: 4px;
}

.scope-banner h2 {
  margin: 0 0 6px;
  font-family: var(--font-serif);
  font-size: 1.35rem;
  line-height: 1.25;
}

.scope-banner p {
  margin: 0;
  font-size: 0.91rem;
  color: var(--muted);
  max-width: 84ch;
}

.badge-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 12px;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--fg);
  max-width: 100%;
  overflow-wrap: anywhere;
}

.badge-teal { border-color: var(--teal); background: var(--teal-soft); color: var(--teal); }
.badge-sky { border-color: var(--sky); background: var(--sky-soft); color: var(--sky); }
.badge-amber { border-color: var(--amber); background: var(--amber-soft); color: var(--amber); }
.badge-rose { border-color: var(--rose); background: var(--rose-soft); color: var(--rose); }
.badge-violet { border-color: var(--violet); background: var(--violet-soft); color: var(--violet); }

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 10px;
  margin-top: 14px;
}

.kpi {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
}

.kpi-label {
  font-size: 0.73rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  font-weight: 600;
}

.kpi-val {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.25rem;
  font-weight: 700;
  margin-top: 2px;
  line-height: 1.2;
}

.kpi-sub {
  font-size: 0.76rem;
  color: var(--muted);
  margin-top: 2px;
}

.spotlight-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
}

.spotlight-label {
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.chip {
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--fg);
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 140ms ease, border-color 140ms ease;
}

.chip:hover {
  border-color: var(--sky);
  background: var(--sky-soft);
}

.chip[aria-pressed="true"], .chip.active {
  border-color: var(--teal);
  background: var(--teal-soft);
  color: var(--teal);
}

.tablist-wrap {
  border-bottom: 1px solid var(--border);
  margin-bottom: 18px;
  overflow-x: auto;
  scrollbar-width: thin;
}

.tablist {
  display: flex;
  gap: 4px;
  min-width: max-content;
}

.tab-btn {
  appearance: none;
  border: 0;
  border-bottom: 3px solid transparent;
  background: transparent;
  color: var(--muted);
  padding: 10px 14px;
  font-family: var(--font-sans);
  font-size: 0.9rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  border-radius: var(--radius-sm) var(--radius-sm) 0 0;
}

.tab-btn:hover {
  color: var(--fg);
  background: var(--surface-2);
}

.tab-btn[aria-selected="true"] {
  color: var(--fg);
  border-bottom-color: var(--teal);
  background: var(--surface);
}

@media (forced-colors: active) {
  .tab-btn[aria-selected="true"] {
    border-bottom-color: Highlight;
    outline: 2px solid Highlight;
  }
}

.tabpanel[hidden] { display: none; }

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 18px;
  box-shadow: var(--shadow);
  margin-bottom: 16px;
}

.card-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 10px 16px;
  margin-bottom: 14px;
}

.card h3 {
  margin: 0 0 4px;
  font-family: var(--font-serif);
  font-size: 1.18rem;
  line-height: 1.25;
}

.card-desc {
  margin: 0;
  font-size: 0.88rem;
  color: var(--muted);
  max-width: 78ch;
}

.filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 14px;
  align-items: center;
  padding: 12px 14px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  margin-bottom: 14px;
}

.filter-group {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.filter-label {
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}

.search-input, .select-input {
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--fg);
  border-radius: var(--radius-sm);
  padding: 6px 10px;
  font-family: var(--font-sans);
  font-size: 0.86rem;
}

.search-input {
  min-width: 210px;
  flex: 1 1 220px;
}

.exp-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
  gap: 14px;
}

.exp-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.exp-card-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
}

.exp-id {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 0.92rem;
  color: var(--sky);
}

.exp-title {
  margin: 2px 0 0;
  font-family: var(--font-serif);
  font-size: 1.05rem;
  line-height: 1.3;
}

.exp-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.exp-q {
  margin: 0;
  font-size: 0.87rem;
  color: var(--muted);
}

.exp-outcome {
  margin: 0;
  font-size: 0.84rem;
  padding: 9px 11px;
  border-radius: var(--radius-sm);
  background: var(--surface-2);
  border-left: 3px solid var(--border-strong);
}

.exp-card-foot {
  margin-top: auto;
  padding-top: 8px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}

.drawer {
  margin-top: 16px;
  border: 1px solid var(--sky);
  border-radius: var(--radius-md);
  background: var(--surface-2);
  padding: 18px;
}

.drawer[hidden] { display: none; }

.drawer-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
  margin: 12px 0;
}

.detail-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 12px;
  font-size: 0.85rem;
}

.detail-box h4 {
  margin: 0 0 6px;
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}

.detail-box p { margin: 0; }

.table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  background: var(--surface);
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
}

th, td {
  padding: 8px 10px;
  text-align: left;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}

th {
  background: var(--surface-2);
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--muted);
  font-weight: 700;
  white-space: nowrap;
}

tr:last-child td { border-bottom: 0; }

.num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
.cell-pass { color: var(--teal); font-weight: 700; }
.cell-fail { color: var(--rose); font-weight: 700; }
.cell-warn { color: var(--amber); font-weight: 700; }

.chart-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  align-items: center;
  margin-bottom: 12px;
}

.chart-box {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 12px;
  overflow-x: auto;
}

.chart-box svg {
  display: block;
  width: 100%;
  min-width: 600px;
  height: auto;
}

.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 16px;
  margin-top: 10px;
  font-size: 0.8rem;
  color: var(--muted);
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.swatch {
  width: 12px;
  height: 12px;
  border-radius: 3px;
  display: inline-block;
  flex-shrink: 0;
}

.swatch-line {
  width: 18px;
  height: 3px;
  border-radius: 2px;
  display: inline-block;
  flex-shrink: 0;
}

.split-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 14px;
}

.callout {
  padding: 11px 14px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border);
  background: var(--surface-2);
  font-size: 0.85rem;
  margin-top: 12px;
}

.callout-rose { border-left: 4px solid var(--rose); }
.callout-teal { border-left: 4px solid var(--teal); }
.callout-amber { border-left: 4px solid var(--amber); }

.rule-list {
  margin: 8px 0 0;
  padding-left: 20px;
  font-size: 0.86rem;
}

.rule-list li { margin-bottom: 6px; }

.code-block {
  font-family: var(--font-mono);
  font-size: 0.8rem;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  overflow-x: auto;
  white-space: pre;
  margin: 8px 0;
}

.export-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 12px 0;
}

.site-footer {
  border-top: 1px solid var(--border);
  background: var(--surface);
  padding: 16px 18px;
  font-size: 0.82rem;
  color: var(--muted);
}

.footer-inner {
  width: min(1240px, 100%);
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px 18px;
}

.footer-inner a { color: var(--sky); }

@media (max-width: 640px) {
  .header-inner { padding: 10px 14px; }
  .container { padding: 14px 12px 32px; }
  .card { padding: 14px; }
  .exp-grid, .split-grid { grid-template-columns: 1fr; }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.001ms !important;
    animation-duration: 0.001ms !important;
  }
}
"""


_JS = r"""
(function () {
  "use strict";

  const DATA = JSON.parse(document.getElementById("explorer-data").textContent);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const LIVE = document.getElementById("liveAnnouncer");

  function announce(msg) {
    if (!LIVE) return;
    LIVE.textContent = "";
    window.setTimeout(function () { LIVE.textContent = msg; }, 20);
  }

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = String(v);
        else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, String(v));
      }
    }
    if (children !== undefined && children !== null) {
      const list = Array.isArray(children) ? children : [children];
      for (const child of list) {
        if (child === null || child === undefined) continue;
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function svgEl(tag, attrs, children) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
    }
    if (children !== undefined && children !== null) {
      const list = Array.isArray(children) ? children : [children];
      for (const child of list) {
        if (child === null || child === undefined) continue;
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtInt(n) {
    if (n === null || n === undefined || Number.isNaN(n)) return "—";
    return Math.round(n).toLocaleString("en-US");
  }

  function fmtSci(n) {
    if (n === null || n === undefined || Number.isNaN(n)) return "—";
    if (n === 0) return "0";
    if (Math.abs(n) >= 1e5 || Math.abs(n) < 1e-2) return n.toExponential(2);
    return String(Number(n.toFixed(3)));
  }

  function verdictBadgeClass(v) {
    if (v === "helpful-in-project") return "badge badge-teal";
    if (v === "worked-no-advantage") return "badge badge-amber";
    if (v === "failed") return "badge badge-rose";
    if (v === "planned") return "badge badge-sky";
    return "badge";
  }

  function decisionBadgeClass(d) {
    if (d === "adopt") return "badge badge-teal";
    if (d === "continue research") return "badge badge-sky";
    if (d === "defer" || d === "stop") return "badge badge-rose";
    return "badge";
  }

  // --- Theme toggle (Auto -> Light -> Dark) ---
  const themeBtn = document.getElementById("themeToggle");
  const colorSchemeMeta = document.querySelector('meta[name="color-scheme"]');
  const THEME_ORDER = ["auto", "light", "dark"];
  let currentTheme = "auto";
  try {
    const saved = window.localStorage.getItem("quantum-use-theme");
    if (THEME_ORDER.includes(saved)) currentTheme = saved;
  } catch (_) {}

  function applyTheme(mode, shouldAnnounce) {
    currentTheme = mode;
    if (mode === "auto") {
      document.documentElement.removeAttribute("data-theme");
      if (colorSchemeMeta) colorSchemeMeta.setAttribute("content", "light dark");
      themeBtn.textContent = "Theme: Auto";
    } else if (mode === "light") {
      document.documentElement.setAttribute("data-theme", "light");
      if (colorSchemeMeta) colorSchemeMeta.setAttribute("content", "light");
      themeBtn.textContent = "Theme: Light";
    } else {
      document.documentElement.setAttribute("data-theme", "dark");
      if (colorSchemeMeta) colorSchemeMeta.setAttribute("content", "dark");
      themeBtn.textContent = "Theme: Dark";
    }
    try { window.localStorage.setItem("quantum-use-theme", mode); } catch (_) {}
    if (shouldAnnounce) announce("Color theme set to " + mode);
  }
  applyTheme(currentTheme, false);
  themeBtn.addEventListener("click", function () {
    const next = THEME_ORDER[(THEME_ORDER.indexOf(currentTheme) + 1) % THEME_ORDER.length];
    applyTheme(next, true);
  });

  // --- WCAG Accessible Tablist with roving tabindex & keyboard nav ---
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activateTab(tabId, focusTab) {
    tabs.forEach(function (t) {
      const selected = t.id === tabId;
      t.setAttribute("aria-selected", selected ? "true" : "false");
      t.setAttribute("tabindex", selected ? "0" : "-1");
      if (selected && focusTab) t.focus();
    });
    panels.forEach(function (p) {
      p.hidden = p.getAttribute("aria-labelledby") !== tabId;
    });
  }

  tabs.forEach(function (tab, idx) {
    tab.addEventListener("click", function () { activateTab(tab.id, false); });
    tab.addEventListener("keydown", function (ev) {
      let targetIdx = null;
      if (ev.key === "ArrowRight") targetIdx = (idx + 1) % tabs.length;
      else if (ev.key === "ArrowLeft") targetIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (ev.key === "Home") targetIdx = 0;
      else if (ev.key === "End") targetIdx = tabs.length - 1;
      if (targetIdx !== null) {
        ev.preventDefault();
        activateTab(tabs[targetIdx].id, true);
      }
    });
  });

  // --- Hero KPIs & Spotlight Presets ---
  function renderHero() {
    const summary = DATA.ledger_summary;
    const counts = summary.counts;
    const kpiHost = document.getElementById("heroKpis");
    clear(kpiHost);
    const kpis = [
      { label: "Executed Experiments", val: String(counts.executed_experiments), sub: counts.planned_experiments + " planned in index" },
      { label: "Helpful in Project", val: String(counts.by_verdict["helpful-in-project"] || 0), sub: (counts.by_verdict["worked-no-advantage"] || 0) + " worked-no-advantage" },
      { label: "Human Review", val: counts.human_reviewed_experiments + " / " + counts.total_experiments, sub: "Agent-run; owner review pending" },
      { label: "Cloud / QPU Spend", val: "$0.00", sub: "0 physical QPU · 0 GPU runs" },
      { label: "Scope Baseline", val: DATA.scope_inventory.present ? String(DATA.scope_inventory.frozen_evidence_count) + " hashes" : "None", sub: DATA.scope_inventory.present ? DATA.scope_inventory.protected_file_count + " protected files (v" + DATA.scope_inventory.schema_version + ")" : "Not committed in snapshot" },
    ];
    for (const k of kpis) {
      kpiHost.appendChild(el("div", { class: "kpi" }, [
        el("div", { class: "kpi-label", text: k.label }),
        el("div", { class: "kpi-val", text: k.val }),
        el("div", { class: "kpi-sub", text: k.sub }),
      ]));
    }

    const spotHost = document.getElementById("spotlightPresets");
    clear(spotHost);
    const presets = [
      { label: "All Experiments Matrix", tab: "tab-matrix", action: function () { resetMatrixFilters(); } },
      { label: "Robotics QAOA Scaling (EXP-001..003)", tab: "tab-robotics", action: function () { setRoboticsMode("stricter"); } },
      { label: "[Cu2O2]2+ Noise Wall (EXP-004)", tab: "tab-chemistry", action: function () { setChemSpace("all"); } },
      { label: "Preregistrations & Reviews", tab: "tab-reviews", action: null },
      { label: "Provenance & JSON/CSV Export", tab: "tab-provenance", action: null },
    ];
    for (const p of presets) {
      spotHost.appendChild(el("button", {
        type: "button",
        class: "chip",
        text: p.label,
        onclick: function () {
          activateTab(p.tab, false);
          if (p.action) p.action();
          announce("Opened " + p.label);
        },
      }));
    }
  }

  // --- Tab 1: Experiment Matrix, Detail Drawer, Candidates & Escalation Ladder ---
  const matrixState = { search: "", project: "all", execution: "all", verdict: "all", decision: "all", selectedId: null };

  function resetMatrixFilters() {
    matrixState.search = "";
    matrixState.project = "all";
    matrixState.execution = "all";
    matrixState.verdict = "all";
    matrixState.decision = "all";
    const s = document.getElementById("matrixSearch");
    if (s) s.value = "";
    renderMatrixFilters();
    renderMatrixCards();
  }

  function renderMatrixFilters() {
    const projects = ["all"].concat(Array.from(new Set(DATA.experiments.map(function (e) { return e.project; }))));
    const execs = ["all"].concat(Array.from(new Set(DATA.experiments.map(function (e) { return e.execution_type; }))));
    const verdicts = ["all"].concat(Array.from(new Set(DATA.experiments.map(function (e) { return e.verdict; }))));
    const decisions = ["all"].concat(Array.from(new Set(DATA.experiments.map(function (e) { return e.project_decision; }))));

    function makeChipGroup(hostId, items, stateKey) {
      const host = document.getElementById(hostId);
      clear(host);
      for (const item of items) {
        const active = matrixState[stateKey] === item;
        host.appendChild(el("button", {
          type: "button",
          class: "chip" + (active ? " active" : ""),
          "aria-pressed": active ? "true" : "false",
          text: item === "all" ? "All" : item,
          onclick: function () {
            matrixState[stateKey] = item;
            renderMatrixFilters();
            renderMatrixCards();
          },
        }));
      }
    }

    makeChipGroup("filterProject", projects, "project");
    makeChipGroup("filterExec", execs, "execution");
    makeChipGroup("filterVerdict", verdicts, "verdict");
    makeChipGroup("filterDecision", decisions, "decision");
  }

  function renderMatrixCards() {
    const grid = document.getElementById("expMatrixGrid");
    const countLabel = document.getElementById("matrixCount");
    clear(grid);
    const q = matrixState.search.trim().toLowerCase();
    const filtered = DATA.experiments.filter(function (e) {
      if (matrixState.project !== "all" && e.project !== matrixState.project) return false;
      if (matrixState.execution !== "all" && e.execution_type !== matrixState.execution) return false;
      if (matrixState.verdict !== "all" && e.verdict !== matrixState.verdict) return false;
      if (matrixState.decision !== "all" && e.project_decision !== matrixState.decision) return false;
      if (q) {
        const hay = [e.id, e.title, e.project, e.index_question, e.hypothesis, e.decision_reason, e.execution_type, e.verdict, e.project_decision].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    countLabel.textContent = "Showing " + filtered.length + " of " + DATA.experiments.length + " recorded experiments";
    if (!filtered.length) {
      grid.appendChild(el("div", { class: "callout callout-amber" },
        DATA.experiments.length === 0
          ? "Zero executed experiments are recorded in this ledger snapshot. See Untested Candidates below."
          : "No experiments match the active filters. Clear filters to view all recorded experiments."
      ));
      return;
    }

    for (const exp of filtered) {
      const card = el("article", { class: "exp-card" }, [
        el("div", { class: "exp-card-top" }, [
          el("div", null, [
            el("div", { class: "exp-id", text: exp.id + " · " + exp.date_utc }),
            el("h4", { class: "exp-title", text: exp.title.replace(/^EXP-\d+:\s*/, "") }),
          ]),
        ]),
        el("div", { class: "exp-meta" }, [
          el("span", { class: verdictBadgeClass(exp.verdict), text: exp.verdict }),
          el("span", { class: decisionBadgeClass(exp.project_decision), text: "decision: " + exp.project_decision }),
          el("span", { class: "badge badge-sky", text: exp.execution_type }),
          el("span", { class: "badge", text: exp.project }),
          el("span", { class: "badge badge-amber", text: "human review: " + exp.human_review }),
        ]),
        el("p", { class: "exp-q", text: exp.index_question }),
        el("p", { class: "exp-outcome", text: exp.decision_reason || exp.comparison_outcome }),
        el("div", { class: "exp-card-foot" }, [
          el("span", { class: "mono", style: "font-size:0.75rem;color:var(--muted)", text: "sha256: " + exp.report_sha256.slice(0, 12) + "..." }),
          el("button", {
            type: "button",
            class: "btn btn-sm btn-primary",
            text: matrixState.selectedId === exp.id ? "Hide full record" : "Inspect full record",
            onclick: function () {
              matrixState.selectedId = matrixState.selectedId === exp.id ? null : exp.id;
              renderMatrixCards();
              renderExperimentDrawer();
            },
          }),
        ]),
      ]);
      grid.appendChild(card);
    }
  }

  function renderExperimentDrawer() {
    const drawer = document.getElementById("expDetailDrawer");
    clear(drawer);
    if (!matrixState.selectedId) {
      drawer.hidden = true;
      return;
    }
    const exp = DATA.experiments.find(function (e) { return e.id === matrixState.selectedId; });
    if (!exp) { drawer.hidden = true; return; }
    drawer.hidden = false;

    const head = el("div", { class: "card-head" }, [
      el("div", null, [
        el("h3", { text: exp.title }),
        el("p", { class: "card-desc mono", text: exp.report_path + " · SHA-256 " + exp.report_sha256 }),
      ]),
      el("div", { class: "header-controls" }, [
        exp.project === "robotics-assignment-qubo"
          ? el("button", { type: "button", class: "btn btn-sm btn-primary", text: "Open Robotics Charts", onclick: function () { activateTab("tab-robotics", false); } })
          : (exp.project === "regen-workbench-cu2o2-model"
            ? el("button", { type: "button", class: "btn btn-sm btn-primary", text: "Open [Cu2O2]2+ Charts", onclick: function () { activateTab("tab-chemistry", false); } })
            : null),
        el("button", {
          type: "button",
          class: "btn btn-sm",
          text: "Close record",
          onclick: function () {
            matrixState.selectedId = null;
            renderMatrixCards();
            renderExperimentDrawer();
          },
        }),
      ]),
    ]);

    const boxes = el("div", { class: "drawer-grid" }, [
      el("div", { class: "detail-box" }, [el("h4", { text: "Preregistered Hypothesis" }), el("p", { text: exp.hypothesis })]),
      el("div", { class: "detail-box" }, [el("h4", { text: "Success Threshold" }), el("p", { text: exp.success_threshold })]),
      el("div", { class: "detail-box" }, [el("h4", { text: "Classical Baseline" }), el("p", { text: exp.classical_method })]),
      el("div", { class: "detail-box" }, [el("h4", { text: "Limitations" }), el("p", { text: exp.limitations })]),
      el("div", { class: "detail-box" }, [el("h4", { text: "Decision & Reason" }), el("p", { text: exp.project_decision.toUpperCase() + " — " + exp.decision_reason })]),
      el("div", { class: "detail-box" }, [el("h4", { text: "What Would Change the Decision" }), el("p", { text: exp.what_would_change })]),
    ]);

    drawer.appendChild(head);
    drawer.appendChild(boxes);

    if (exp.metrics && exp.metrics.length) {
      const tbody = el("tbody");
      for (const m of exp.metrics) {
        tbody.appendChild(el("tr", null, [
          el("td", { style: "font-weight:600", text: m.metric }),
          el("td", { text: m.quantum }),
          el("td", { text: m.classical }),
          el("td", { text: m.threshold }),
          el("td", { style: "color:var(--muted)", text: m.notes }),
        ]));
      }
      drawer.appendChild(el("div", { class: "table-wrap" }, [
        el("table", null, [
          el("thead", null, el("tr", null, [
            el("th", { text: "Metric" }),
            el("th", { text: "Quantum Result" }),
            el("th", { text: "Classical Baseline" }),
            el("th", { text: "Preregistered Threshold" }),
            el("th", { text: "Notes / Uncertainty" }),
          ])),
          tbody,
        ]),
      ]));
    }
    announce("Showing full record for " + exp.id);
  }

  function renderCandidatesAndRoadmap() {
    const cBody = document.getElementById("candidatesBody");
    clear(cBody);
    for (const c of DATA.candidates) {
      cBody.appendChild(el("tr", null, [
        el("td", { style: "font-weight:600", text: c.candidate }),
        el("td", { class: "mono", text: c.project }),
        el("td", { text: c.quantum_approach }),
        el("td", { text: c.classical_comparison }),
        el("td", { text: c.current_state }),
      ]));
    }

    const rCard = document.getElementById("roadmapCard");
    if (!DATA.roadmap || !DATA.roadmap.present || !DATA.roadmap.tiers.length) {
      rCard.hidden = true;
      return;
    }
    const tBody = document.getElementById("tiersBody");
    clear(tBody);
    for (const t of DATA.roadmap.tiers) {
      tBody.appendChild(el("tr", null, [
        el("td", { class: "mono", style: "font-weight:700", text: t.tier }),
        el("td", { text: t.execution_type }),
        el("td", { class: "mono", text: t.spend_limit }),
        el("td", { text: t.entry_requirement }),
        el("td", { text: t.stop_condition }),
      ]));
    }
  }

  // --- Tab 2: Robotics QAOA vs Classical Scaling (EXP-001..003) ---
  const roboticsState = { mode: "stricter", noiseN: "4", noiseP: "p3", includePrep: true };

  function setRoboticsMode(mode) {
    roboticsState.mode = mode;
    renderRoboticsTab();
  }

  function renderRoboticsScalingChart() {
    const host = document.getElementById("roboticsScalingChart");
    const legHost = document.getElementById("roboticsScalingLegend");
    const noteHost = document.getElementById("roboticsScalingNote");
    clear(host);
    clear(legHost);

    const e2 = DATA.robotics.exp002;
    const e3 = DATA.robotics.exp003;
    if (!e2 || !e3) {
      host.appendChild(el("p", { text: "Robotics QAOA scaling data not present in this snapshot." }));
      return;
    }

    const W = 760, H = 310, padL = 62, padR = 30, padT = 24, padB = 46;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Robotics QAOA vs Classical Scaling Chart" });

    let series = [];
    let xVals = [];
    let yLabel = "";
    let yMax = 3.0;
    let useLog = false;
    let thresholdY = 0.5;

    if (roboticsState.mode === "stricter") {
      xVals = [4, 5, 6, 7, 8, 9, 10];
      yLabel = "Median QAOA / Classical Ratio (lower is better)";
      const sLocal = [];
      for (const n of [4, 5, 6, 7, 8]) {
        sLocal.push({ x: n, y: e2.quantum["swap/transferred/p3"].sizes[String(n)].robustness_both });
      }
      sLocal.push({ x: 9, y: e3.part_a["linear-extrap/p3"]["9"].local_search_ratio });
      sLocal.push({ x: 10, y: e3.part_a["linear-extrap/p3"]["10"].local_search_ratio });

      const sFrozen = [
        { x: 9, y: e3.part_a["frozen-n8/p3"]["9"].local_search_ratio },
        { x: 10, y: e3.part_a["frozen-n8/p3"]["10"].local_search_ratio },
      ];
      const sTabu = [
        { x: 9, y: e3.part_a["linear-extrap/p3"]["9"].tabu_ratio },
        { x: 10, y: e3.part_a["linear-extrap/p3"]["10"].tabu_ratio },
      ];
      const sTabuF = [
        { x: 9, y: e3.part_a["frozen-n8/p3"]["9"].tabu_ratio },
        { x: 10, y: e3.part_a["frozen-n8/p3"]["10"].tabu_ratio },
      ];
      series = [
        { name: "QAOA p=3 vs No-Repeat Local Search (EXP-002 transferred -> EXP-003 linear-extrap)", color: "var(--sky)", pts: sLocal },
        { name: "QAOA p=3 vs No-Repeat Local Search (EXP-003 frozen-n8)", color: "var(--violet)", pts: sFrozen, dash: "5,4" },
        { name: "QAOA p=3 vs Robust Tabu Search (EXP-003 linear-extrap)", color: "var(--rose)", pts: sTabu },
        { name: "QAOA p=3 vs Robust Tabu Search (EXP-003 frozen-n8)", color: "var(--amber)", pts: sTabuF, dash: "5,4" },
      ];
      yMax = 2.6;
      thresholdY = 0.5;
      noteHost.textContent = "Under stricter counting (each depth-p shot = p+1 evaluations; classical search skips repeated assignments), swap/transferred/p3 fell from 2.37 (n=4) to 0.50 (n=8) and 0.43 (n=9) vs local search, then rebounded to 0.63 at n=10. Against stronger Tabu Search, every QAOA configuration needed 1.58x–6.89x MORE candidates even without noise.";
    } else if (roboticsState.mode === "prereg") {
      xVals = [4, 5, 6, 7, 8];
      yLabel = "EXP-002 Preregistered Ratio (log scale)";
      useLog = true;
      thresholdY = 0.5;
      const cfgs = [
        { key: "swap/transferred/p3", label: "swap/transferred/p3 (passes prereg)", color: "var(--teal)" },
        { key: "swap/per-instance/p3", label: "swap/per-instance/p3 (passes prereg)", color: "var(--sky)" },
        { key: "swap/per-instance/p2", label: "swap/per-instance/p2 (passes prereg)", color: "var(--violet)" },
        { key: "xy/transferred/p3", label: "xy/transferred/p3 (n=4..6, 21–46% valid)", color: "var(--amber)" },
        { key: "xy/per-instance/p1", label: "xy/per-instance/p1 (n=4..6, 10–27% valid)", color: "var(--rose)" },
      ];
      series = cfgs.map(function (c) {
        const pts = [];
        for (const n of xVals) {
          const item = e2.quantum[c.key].sizes[String(n)];
          if (item) pts.push({ x: n, y: item.median_ratio });
        }
        return { name: c.label, color: c.color, pts: pts };
      });
      noteHost.textContent = "In EXP-002's original count (1 shot = 1 candidate, local search re-scores repeats), 3 of 12 swap configurations cleared <= 0.50 at every n=4..8, while all 6 xy configurations missed both primary thresholds. Adding stricter counting (Robustness Check 3) eliminated every configuration.";
    } else {
      xVals = [4, 5, 6, 7, 8, 9, 10];
      yLabel = "Median Candidates for 99% Optimum (log10)";
      useLog = true;
      thresholdY = null;
      const sRand = [], sLocal = [], sTabu = [], sQaoa = [];
      for (const n of [4, 5, 6, 7, 8]) {
        sRand.push({ x: n, y: e2.classical_by_n[String(n)].random_candidates });
        sLocal.push({ x: n, y: e2.classical_by_n[String(n)].local_search_candidates });
        sQaoa.push({ x: n, y: e2.quantum["swap/transferred/p3"].sizes[String(n)].median_shots * 4 });
      }
      for (const n of [9, 10]) {
        sLocal.push({ x: n, y: e3.classical_by_n[String(n)].local_search_candidates });
        sTabu.push({ x: n, y: e3.classical_by_n[String(n)].tabu_candidates });
        sQaoa.push({ x: n, y: e3.part_a["linear-extrap/p3"][String(n)].median_shots * 4 });
      }
      sTabu.unshift({ x: 4, y: e3.classical_by_n["4"].tabu_candidates });
      series = [
        { name: "Uniform Random Valid Sampling (n=4..8)", color: "var(--faint)", pts: sRand, dash: "4,4" },
        { name: "Restarted Local Search (EXP-002 raw n=4..8; EXP-003 no-repeat n=9..10)", color: "var(--amber)", pts: sLocal },
        { name: "Robust Tabu Search (no-repeat, EXP-003)", color: "var(--teal)", pts: sTabu },
        { name: "Swap QAOA p=3 Stricter Cost = 4 x shots_99 (noiseless)", color: "var(--sky)", pts: sQaoa },
      ];
      noteHost.textContent = "Absolute candidate budgets grow steeply with n (9! = 362,880; 10! = 3,628,800). Even before noise, Tabu Search requires only 1,111 (n=9) and 2,985.5 (n=10) distinct assignments vs 1,765 and 6,391 stricter QAOA evaluations (4 x 441 and 4 x 1,598 shots).";
    }

    const xMin = xVals[0], xMax = xVals[xVals.length - 1];
    function xPos(x) { return padL + ((x - xMin + 0.5) / (xMax - xMin + 1)) * plotW; }

    let yMinLog = 0, yMaxLog = 1;
    if (useLog) {
      const allY = [];
      for (const s of series) for (const p of s.pts) if (p.y > 0) allY.push(p.y);
      yMinLog = Math.floor(Math.log10(Math.min.apply(null, allY.concat([0.05]))));
      yMaxLog = Math.ceil(Math.log10(Math.max.apply(null, allY)));
    }
    function yPos(y) {
      if (useLog) {
        const ly = Math.log10(Math.max(y, Math.pow(10, yMinLog)));
        return padT + plotH - ((ly - yMinLog) / Math.max(1, yMaxLog - yMinLog)) * plotH;
      }
      return padT + plotH - (Math.min(y, yMax) / yMax) * plotH;
    }

    // Gridlines
    const yTicks = useLog
      ? Array.from({ length: yMaxLog - yMinLog + 1 }, function (_, i) { return Math.pow(10, yMinLog + i); })
      : [0, 0.5, 1.0, 1.5, 2.0, 2.5];

    for (const tv of yTicks) {
      const py = yPos(tv);
      if (py < padT - 2 || py > padT + plotH + 2) continue;
      svg.appendChild(svgEl("line", { x1: padL, y1: py, x2: W - padR, y2: py, stroke: "var(--border)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: padL - 8, y: py + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11, "font-family": "var(--font-mono)" }, useLog ? (tv >= 1 ? fmtInt(tv) : String(tv)) : tv.toFixed(1)));
    }

    for (const xv of xVals) {
      const px = xPos(xv);
      svg.appendChild(svgEl("line", { x1: px, y1: padT, x2: px, y2: padT + plotH, stroke: "var(--border)", "stroke-width": 1, "stroke-dasharray": "2,3" }));
      svg.appendChild(svgEl("text", { x: px, y: H - 16, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11, "font-family": "var(--font-mono)" }, "n=" + xv));
    }

    // Threshold line
    if (thresholdY !== null) {
      const ty = yPos(thresholdY);
      svg.appendChild(svgEl("line", { x1: padL, y1: ty, x2: W - padR, y2: ty, stroke: "var(--teal)", "stroke-width": 1.8, "stroke-dasharray": "6,4" }));
      svg.appendChild(svgEl("text", { x: padL + 6, y: ty - 6, "text-anchor": "start", fill: "var(--teal)", "font-size": 11, "font-weight": 700, "font-family": "var(--font-mono)" }, "Threshold <= 0.50"));
    }

    // Parity 1.0 line for ratio charts
    if (!useLog && yMax >= 1.0) {
      const oy = yPos(1.0);
      svg.appendChild(svgEl("line", { x1: padL, y1: oy, x2: W - padR, y2: oy, stroke: "var(--border-strong)", "stroke-width": 1.2, "stroke-dasharray": "3,3" }));
      svg.appendChild(svgEl("text", { x: padL + 6, y: oy - 5, "text-anchor": "start", fill: "var(--muted)", "font-size": 10, "font-family": "var(--font-mono)" }, "1.0x parity"));
    }

    // Series paths & points
    for (const s of series) {
      if (s.pts.length > 1) {
        const d = s.pts.map(function (p, i) { return (i === 0 ? "M" : "L") + xPos(p.x).toFixed(1) + "," + yPos(p.y).toFixed(1); }).join(" ");
        svg.appendChild(svgEl("path", { d: d, fill: "none", stroke: s.color, "stroke-width": 2.4, "stroke-dasharray": s.dash || null }));
      }
      for (const p of s.pts) {
        const cx = xPos(p.x), cy = yPos(p.y);
        svg.appendChild(svgEl("circle", { cx: cx, cy: cy, r: 4.5, fill: s.color, stroke: "var(--surface)", "stroke-width": 1.5 },
          svgEl("title", null, s.name + " at n=" + p.x + ": " + p.y)
        ));
        if (!useLog) {
          if (s.dash) {
            svg.appendChild(svgEl("text", { x: cx + 8, y: cy + 4, "text-anchor": "start", fill: "var(--muted)", "font-size": 10, "font-family": "var(--font-mono)" }, p.y.toFixed(2)));
          } else {
            svg.appendChild(svgEl("text", { x: cx, y: cy - 9, "text-anchor": "middle", fill: "var(--fg)", "font-size": 10, "font-family": "var(--font-mono)" }, p.y.toFixed(2)));
          }
        }
      }
      legHost.appendChild(el("span", { class: "legend-item" }, [
        el("span", { class: "swatch-line", style: "background:" + s.color }),
        el("span", { text: s.name }),
      ]));
    }

    svg.appendChild(svgEl("text", { x: 14, y: padT + plotH / 2, transform: "rotate(-90 14 " + (padT + plotH / 2) + ")", "text-anchor": "middle", fill: "var(--muted)", "font-size": 11 }, yLabel));
    host.appendChild(svg);
  }

  function renderRoboticsNoiseChart() {
    const host = document.getElementById("roboticsNoiseChart");
    const legHost = document.getElementById("roboticsNoiseLegend");
    clear(host);
    clear(legHost);
    const e3 = DATA.robotics.exp003;
    if (!e3) return;

    const cfgKey = "linear-extrap/" + roboticsState.noiseP;
    const rows = e3.part_b[cfgKey][roboticsState.noiseN] || [];
    const withRo = rows.filter(function (r) { return r.prepare === roboticsState.includePrep && r.readout_error === 0.001; });
    const noRo = rows.filter(function (r) { return r.prepare === roboticsState.includePrep && r.readout_error === 0.0; });

    const W = 720, H = 270, padL = 56, padR = 30, padT = 22, padB = 44;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "EXP-003 Full-Qubit Gate Noise Decay" });

    const xRates = [0, 0.0001, 0.0003, 0.0008, 0.002];
    const xLabels = ["0", "1e-4", "3e-4", "8e-4", "2e-3"];
    function xPos(idx) { return padL + ((idx + 0.5) / xRates.length) * plotW; }
    function yPos(pct) { return padT + plotH - (pct / 100.0) * plotH; }

    for (const tv of [0, 25, 50, 75, 100]) {
      const py = yPos(tv);
      svg.appendChild(svgEl("line", { x1: padL, y1: py, x2: W - padR, y2: py, stroke: "var(--border)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: padL - 8, y: py + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11, "font-family": "var(--font-mono)" }, tv + "%"));
    }
    xLabels.forEach(function (lbl, i) {
      const px = xPos(i);
      svg.appendChild(svgEl("text", { x: px, y: H - 14, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11, "font-family": "var(--font-mono)" }, "p_2q=" + lbl));
    });

    // 50% feasibility gate
    const ty = yPos(50);
    svg.appendChild(svgEl("line", { x1: padL, y1: ty, x2: W - padR, y2: ty, stroke: "var(--amber)", "stroke-width": 1.6, "stroke-dasharray": "6,4" }));
    svg.appendChild(svgEl("text", { x: W - padR - 4, y: ty - 6, "text-anchor": "end", fill: "var(--amber)", "font-size": 10.5, "font-weight": 700, "font-family": "var(--font-mono)" }, "50% raw feasibility gate"));

    const series = [
      {
        name: "Valid shots % (with p_ro=1e-3)",
        color: "var(--teal)",
        pts: withRo.map(function (r) { return { i: xRates.indexOf(r.cx_error), y: r.feasible_pct }; }).filter(function (p) { return p.i >= 0; }),
      },
      {
        name: "Optimum probability kept % (gate + readout)",
        color: "var(--sky)",
        pts: withRo.filter(function (r) { return r.optimum_kept_pct !== null; }).map(function (r) { return { i: xRates.indexOf(r.cx_error), y: r.optimum_kept_pct }; }),
      },
      {
        name: "EXP-002 Check 5 analytical bound (1 - p_2q)^G",
        color: "var(--rose)",
        dash: "5,4",
        pts: noRo.filter(function (r) { return r.check5_bound_pct !== null; }).map(function (r) { return { i: xRates.indexOf(r.cx_error), y: r.check5_bound_pct }; }),
      },
    ];

    for (const s of series) {
      if (s.pts.length > 1) {
        const d = s.pts.map(function (p, k) { return (k === 0 ? "M" : "L") + xPos(p.i).toFixed(1) + "," + yPos(p.y).toFixed(1); }).join(" ");
        svg.appendChild(svgEl("path", { d: d, fill: "none", stroke: s.color, "stroke-width": 2.3, "stroke-dasharray": s.dash || null }));
      }
      for (const p of s.pts) {
        svg.appendChild(svgEl("circle", { cx: xPos(p.i), cy: yPos(p.y), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 1.4 },
          svgEl("title", null, s.name + " at p_2q=" + xLabels[p.i] + ": " + p.y.toFixed(1) + "%")
        ));
      }
      legHost.appendChild(el("span", { class: "legend-item" }, [
        el("span", { class: "swatch-line", style: "background:" + s.color }),
        el("span", { text: s.name }),
      ]));
    }
    const cxCount = withRo.length ? withRo[0].median_cx : 0;
    svg.appendChild(svgEl("text", { x: padL + 6, y: padT + 14, fill: "var(--muted)", "font-size": 11, "font-family": "var(--font-mono)" },
      "n=" + roboticsState.noiseN + " (" + (Number(roboticsState.noiseN) * Number(roboticsState.noiseN) + 1) + " qubits) · " + cfgKey + " · " + fmtInt(cxCount) + " CX gates"
    ));
    host.appendChild(svg);
  }

  function renderRoboticsTab() {
    if (!DATA.robotics || !DATA.robotics.present) {
      document.getElementById("roboticsEmpty").hidden = false;
      document.getElementById("roboticsContent").hidden = true;
      return;
    }
    document.getElementById("roboticsEmpty").hidden = true;
    document.getElementById("roboticsContent").hidden = false;

    const modeBtns = document.getElementById("roboticsModeBtns");
    clear(modeBtns);
    [
      { id: "stricter", label: "Stricter Ratio (n=4..10 vs Local & Tabu)" },
      { id: "prereg", label: "EXP-002 Preregistered (swap vs xy)" },
      { id: "candidates", label: "Absolute Candidates (log scale)" },
    ].forEach(function (m) {
      const act = roboticsState.mode === m.id;
      modeBtns.appendChild(el("button", {
        type: "button",
        class: "chip" + (act ? " active" : ""),
        "aria-pressed": act ? "true" : "false",
        text: m.label,
        onclick: function () { roboticsState.mode = m.id; renderRoboticsTab(); },
      }));
    });

    const noiseCtrl = document.getElementById("roboticsNoiseBtns");
    clear(noiseCtrl);
    [
      { label: "n=3 (10q, exact DM)", key: "noiseN", val: "3" },
      { label: "n=4 (17q, trajectories)", key: "noiseN", val: "4" },
      { label: "Depth p=2", key: "noiseP", val: "p2" },
      { label: "Depth p=3", key: "noiseP", val: "p3" },
    ].forEach(function (b) {
      const act = roboticsState[b.key] === b.val;
      noiseCtrl.appendChild(el("button", {
        type: "button",
        class: "chip" + (act ? " active" : ""),
        "aria-pressed": act ? "true" : "false",
        text: b.label,
        onclick: function () { roboticsState[b.key] = b.val; renderRoboticsTab(); },
      }));
    });
    noiseCtrl.appendChild(el("button", {
      type: "button",
      class: "chip" + (roboticsState.includePrep ? " active" : ""),
      "aria-pressed": roboticsState.includePrep ? "true" : "false",
      text: roboticsState.includePrep ? "State prep: Included" : "State prep: Layers only",
      onclick: function () { roboticsState.includePrep = !roboticsState.includePrep; renderRoboticsTab(); },
    }));

    renderRoboticsScalingChart();
    renderRoboticsNoiseChart();

    // EXP-001 Penalty-QUBO table
    const e1 = DATA.robotics.exp001;
    const e1Body = document.getElementById("exp001Body");
    clear(e1Body);
    if (e1) {
      e1Body.appendChild(el("tr", null, [
        el("td", { style: "font-weight:700", text: "SciPy HiGHS MILP (classical)" }),
        el("td", { class: "num cell-pass", text: e1.milp_highs.feasible_rate_pct.toFixed(1) + "%" }),
        el("td", { class: "num cell-pass", text: e1.milp_highs.mean_gap_pct.toFixed(2) + "%" }),
        el("td", { class: "num cell-pass", text: e1.milp_highs.median_time_ms.toFixed(2) + " ms" }),
        el("td", { class: "num", text: "1.0x" }),
        el("td", { class: "num", text: "0" }),
      ]));
      for (const d of e1.qaoa_depths) {
        const slowdown = (d.median_5_restart_time_s * 1000.0) / e1.milp_highs.median_time_ms;
        e1Body.appendChild(el("tr", null, [
          el("td", { text: "Penalty-QUBO QAOA (" + d.label + ", 5 restarts)" }),
          el("td", { class: "num cell-fail", text: d.mean_raw_feasible_pct.toFixed(2) + "%" }),
          el("td", { class: "num cell-pass", text: d.mean_best_gap_pct.toFixed(2) + "%" }),
          el("td", { class: "num cell-fail", text: d.median_5_restart_time_s.toFixed(2) + " s" }),
          el("td", { class: "num cell-fail", text: fmtInt(slowdown) + "x slower" }),
          el("td", { class: "num", text: d.mean_cx_gates.toFixed(1) }),
        ]));
      }
    }
  }

  // --- Tab 3: [Cu2O2]2+ Chemistry VQE & QPE (EXP-004) ---
  const chemState = { space: "all", geom: "mean", sweepSpace: "cas4", sweepGeom: "f00", sweepLog: true };

  function setChemSpace(sp) {
    chemState.space = sp;
    renderChemistryTab();
  }

  function renderChemAccuracyChart() {
    const host = document.getElementById("chemAccuracyChart");
    const legHost = document.getElementById("chemAccuracyLegend");
    clear(host);
    clear(legHost);
    const ch = DATA.chemistry;
    if (!ch || !ch.present) return;

    const spaces = chemState.space === "all" ? ["cas4", "cas6", "cas8"] : [chemState.space];
    const items = [];
    for (const sp of spaces) {
      // Classical CCSD(T) reference for this space
      const t0Rows = ch.tier0_rows.filter(function (r) { return r.space === sp; });
      const ccsdVal = chemState.geom === "mean"
        ? t0Rows.reduce(function (acc, r) { return acc + Math.abs(r.ccsd_t_err_c1_mha); }, 0) / t0Rows.length
        : Math.abs(t0Rows.find(function (r) { return r.geometry === chemState.geom; }).ccsd_t_err_c1_mha);
      items.push({ label: sp + " · Classical CCSD(T)", ideal: ccsdVal, noisy: null, kind: "classical" });

      for (const ans of ["uccsd", "uccgsd2", "qnp_hea"]) {
        const row = ch.vqe_matrix.find(function (r) { return r.ansatz === ans && r.space === sp; });
        const iVal = chemState.geom === "mean" ? Math.abs(row.ideal_mean_err_mha) : Math.abs(row.per_geometry[chemState.geom].ideal_err_mha);
        const nVal = chemState.geom === "mean" ? Math.abs(row.noisy_mean_err_mha) : Math.abs(row.per_geometry[chemState.geom].noisy_err_mha);
        items.push({ label: sp + " · " + row.ansatz_label.split(" ")[0], ideal: iVal, noisy: nVal, kind: "vqe" });
      }
    }

    const rowH = 30, padL = 175, padR = 76, padT = 26, padB = 34;
    const W = 760, H = padT + items.length * rowH + padB;
    const plotW = W - padL - padR;
    const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "EXP-004 Energy Error vs 1.6 mHa Chemical Accuracy Gate" });

    // Log scale from 0.01 mHa to 1500 mHa
    const minVal = 0.01, maxVal = 1500;
    const logMin = Math.log10(minVal), logMax = Math.log10(maxVal);
    function xPos(v) {
      const clamped = Math.max(minVal, Math.min(maxVal, v));
      return padL + ((Math.log10(clamped) - logMin) / (logMax - logMin)) * plotW;
    }

    for (const tv of [0.01, 0.1, 1, 10, 100, 1000]) {
      const px = xPos(tv);
      svg.appendChild(svgEl("line", { x1: px, y1: padT, x2: px, y2: H - padB, stroke: "var(--border)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: px, y: H - 12, "text-anchor": "middle", fill: "var(--muted)", "font-size": 10.5, "font-family": "var(--font-mono)" }, tv + " mHa"));
    }

    // 1.6 mHa chemical accuracy gate
    const gx = xPos(1.6);
    svg.appendChild(svgEl("line", { x1: gx, y1: padT - 4, x2: gx, y2: H - padB, stroke: "var(--teal)", "stroke-width": 2, "stroke-dasharray": "5,4" }));
    svg.appendChild(svgEl("text", { x: gx + 4, y: padT - 8, fill: "var(--teal)", "font-size": 11, "font-weight": 700, "font-family": "var(--font-mono)" }, "1.6 mHa chemical accuracy"));

    items.forEach(function (it, idx) {
      const yTop = padT + idx * rowH + 4;
      svg.appendChild(svgEl("text", { x: padL - 10, y: yTop + 15, "text-anchor": "end", fill: it.kind === "classical" ? "var(--amber)" : "var(--fg)", "font-size": 11.5, "font-weight": it.kind === "classical" ? 700 : 500, "font-family": "var(--font-mono)" }, it.label));
      if (it.kind === "classical") {
        const w = Math.max(3, xPos(it.ideal) - padL);
        svg.appendChild(svgEl("rect", { x: padL, y: yTop + 5, width: w, height: 12, rx: 3, fill: "var(--amber)" },
          svgEl("title", null, it.label + ": " + it.ideal.toFixed(2) + " mHa")
        ));
        svg.appendChild(svgEl("text", { x: padL + w + 6, y: yTop + 15, fill: "var(--muted)", "font-size": 10.5, "font-family": "var(--font-mono)" }, "+" + it.ideal.toFixed(2) + " mHa"));
      } else {
        const wi = it.ideal < 0.01 ? 3 : Math.max(3, xPos(it.ideal) - padL);
        svg.appendChild(svgEl("rect", { x: padL, y: yTop + 1, width: wi, height: 10, rx: 2, fill: it.ideal <= 1.6 ? "var(--teal)" : "var(--sky)" },
          svgEl("title", null, it.label + " Ideal (p_2q=0): " + it.ideal.toFixed(2) + " mHa")
        ));
        svg.appendChild(svgEl("text", { x: padL + wi + 5, y: yTop + 9.5, fill: it.ideal <= 1.6 ? "var(--teal)" : "var(--sky)", "font-size": 9.5, "font-weight": 700, "font-family": "var(--font-mono)" }, it.ideal < 0.005 ? "0.00" : "+" + it.ideal.toFixed(2)));
        const wn = Math.max(3, xPos(it.noisy) - padL);
        svg.appendChild(svgEl("rect", { x: padL, y: yTop + 13, width: wn, height: 10, rx: 2, fill: "var(--rose)" },
          svgEl("title", null, it.label + " Noisy (p_2q=1e-4, REM): +" + it.noisy.toFixed(2) + " mHa")
        ));
        svg.appendChild(svgEl("text", { x: padL + wn + 6, y: yTop + 21.5, fill: "var(--rose)", "font-size": 10, "font-family": "var(--font-mono)" }, "+" + it.noisy.toFixed(1) + " mHa"));
      }
    });

    host.appendChild(svg);
    [
      { color: "var(--teal)", label: "Ideal VQE (p_2q=0) <= 1.6 mHa (exact 0.00 for 2-UCCGSD)" },
      { color: "var(--sky)", label: "Ideal VQE (p_2q=0) > 1.6 mHa" },
      { color: "var(--rose)", label: "Primary Noisy VQE (p_2q=1e-4, p_ro=1e-3 + REM) — 0/135 seeds <= 1.6 mHa" },
      { color: "var(--amber)", label: "Classical active-space CCSD(T) (exact PySCF CASCI = 0.00 mHa in 0.27–0.83 s)" },
    ].forEach(function (l) {
      legHost.appendChild(el("span", { class: "legend-item" }, [
        el("span", { class: "swatch", style: "background:" + l.color }),
        el("span", { text: l.label }),
      ]));
    });
  }

  function renderChemNoiseSweepChart() {
    const host = document.getElementById("chemSweepChart");
    const legHost = document.getElementById("chemSweepLegend");
    clear(host);
    clear(legHost);
    const ch = DATA.chemistry;
    if (!ch || !ch.present) return;

    const rates = [0, 0.0001, 0.0003, 0.001];
    const rLabels = ["0", "1e-4", "3e-4", "1e-3"];
    const configs = [
      { key: "uccsd", label: "UCCSD (REM)", color: "var(--sky)" },
      { key: "uccgsd2", label: "2-UCCGSD (REM)", color: "var(--rose)" },
      { key: "qnp_hea", label: "QNP-HEA (REM)", color: "var(--violet)" },
    ];
    const allY = [];
    const series = configs.map(function (c) {
      const pts = ch.noise_sweeps[c.key + ":" + chemState.sweepSpace][chemState.sweepGeom] || [];
      pts.forEach(function (p) { allY.push(Math.max(0.1, Math.abs(p.rem_err_mha))); });
      return { name: c.label, color: c.color, pts: pts };
    });

    const W = 720, H = 275, padL = 68, padR = 30, padT = 24, padB = 42;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "EXP-004 Gate Noise Sweep" });
    const yMaxLin = Math.max(100, Math.ceil(Math.max.apply(null, allY) / 50) * 50);
    const logMin = -1, logMax = Math.max(2, Math.ceil(Math.log10(Math.max.apply(null, allY.concat([100])))));
    function xPos(i) { return padL + ((i + 0.5) / rates.length) * plotW; }
    function yPos(v) {
      if (chemState.sweepLog) {
        const lv = Math.log10(Math.max(0.1, v));
        return padT + plotH - ((lv - logMin) / Math.max(1, logMax - logMin)) * plotH;
      }
      return padT + plotH - (Math.max(0, v) / yMaxLin) * plotH;
    }

    const yTicks = chemState.sweepLog
      ? Array.from({ length: logMax - logMin + 1 }, function (_, i) { return Math.pow(10, logMin + i); })
      : [0, 0.25, 0.5, 0.75, 1.0].map(function (f) { return yMaxLin * f; });

    for (const tv of yTicks) {
      const py = yPos(tv);
      svg.appendChild(svgEl("line", { x1: padL, y1: py, x2: W - padR, y2: py, stroke: "var(--border)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: padL - 8, y: py + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 10.5, "font-family": "var(--font-mono)" }, (tv < 1 ? tv.toFixed(1) : fmtInt(tv)) + " mHa"));
    }
    rLabels.forEach(function (lbl, i) {
      svg.appendChild(svgEl("text", { x: xPos(i), y: H - 14, "text-anchor": "middle", fill: "var(--muted)", "font-size": 11, "font-family": "var(--font-mono)" }, "p_2q=" + lbl));
    });

    const ty = yPos(1.6);
    svg.appendChild(svgEl("line", { x1: padL, y1: ty, x2: W - padR, y2: ty, stroke: "var(--teal)", "stroke-width": 1.8, "stroke-dasharray": "5,4" }));
    svg.appendChild(svgEl("text", { x: W - padR - 4, y: ty - 6, "text-anchor": "end", fill: "var(--teal)", "font-size": 10.5, "font-weight": 700, "font-family": "var(--font-mono)" }, "1.6 mHa gate"));

    for (const s of series) {
      const d = s.pts.map(function (p, k) {
        const xi = rates.indexOf(p.p_2q);
        return (k === 0 ? "M" : "L") + xPos(xi).toFixed(1) + "," + yPos(Math.abs(p.rem_err_mha)).toFixed(1);
      }).join(" ");
      svg.appendChild(svgEl("path", { d: d, fill: "none", stroke: s.color, "stroke-width": 2.4 }));
      for (const p of s.pts) {
        const xi = rates.indexOf(p.p_2q);
        svg.appendChild(svgEl("circle", { cx: xPos(xi), cy: yPos(Math.abs(p.rem_err_mha)), r: 4.2, fill: s.color, stroke: "var(--surface)", "stroke-width": 1.4 },
          svgEl("title", null, s.name + " at p_2q=" + p.p_2q + ": +" + p.rem_err_mha.toFixed(2) + " mHa (raw readout bias +" + p.readout_bias_mha.toFixed(2) + " mHa)")
        ));
      }
      legHost.appendChild(el("span", { class: "legend-item" }, [
        el("span", { class: "swatch-line", style: "background:" + s.color }),
        el("span", { text: s.name }),
      ]));
    }
    const engineLabel = chemState.sweepSpace === "cas4" ? "Exact 256x256 DM (SE = 0.00 mHa)" : "Rao-Blackwellized trajectories";
    svg.appendChild(svgEl("text", { x: padL + 8, y: padT + 14, fill: "var(--muted)", "font-size": 11, "font-family": "var(--font-mono)" },
      chemState.sweepSpace + " · " + chemState.sweepGeom + " · " + engineLabel
    ));
    host.appendChild(svg);
  }

  function renderChemistryTab() {
    const ch = DATA.chemistry;
    if (!ch || !ch.present) {
      document.getElementById("chemEmpty").hidden = false;
      document.getElementById("chemContent").hidden = true;
      return;
    }
    document.getElementById("chemEmpty").hidden = true;
    document.getElementById("chemContent").hidden = false;

    const spBtns = document.getElementById("chemSpaceBtns");
    clear(spBtns);
    [
      { id: "all", label: "All spaces (cas4/6/8)" },
      { id: "cas4", label: "cas4 (8q)" },
      { id: "cas6", label: "cas6 (12q)" },
      { id: "cas8", label: "cas8 (16q)" },
    ].forEach(function (s) {
      const act = chemState.space === s.id;
      spBtns.appendChild(el("button", {
        type: "button", class: "chip" + (act ? " active" : ""), "aria-pressed": act ? "true" : "false", text: s.label,
        onclick: function () { chemState.space = s.id; renderChemistryTab(); },
      }));
    });

    const gmBtns = document.getElementById("chemGeomBtns");
    clear(gmBtns);
    [
      { id: "mean", label: "3-Geometry Mean" },
      { id: "f00", label: "f00 (bis-mu-oxo)" },
      { id: "f05", label: "f05 (midpoint)" },
      { id: "f10", label: "f10 (peroxo)" },
    ].forEach(function (g) {
      const act = chemState.geom === g.id;
      gmBtns.appendChild(el("button", {
        type: "button", class: "chip" + (act ? " active" : ""), "aria-pressed": act ? "true" : "false", text: g.label,
        onclick: function () { chemState.geom = g.id; renderChemistryTab(); },
      }));
    });

    const swBtns = document.getElementById("chemSweepBtns");
    clear(swBtns);
    ["cas4", "cas6", "cas8"].forEach(function (sp) {
      const act = chemState.sweepSpace === sp;
      swBtns.appendChild(el("button", {
        type: "button", class: "chip" + (act ? " active" : ""), "aria-pressed": act ? "true" : "false", text: sp,
        onclick: function () { chemState.sweepSpace = sp; renderChemistryTab(); },
      }));
    });
    ["f00", "f05", "f10"].forEach(function (gm) {
      const act = chemState.sweepGeom === gm;
      swBtns.appendChild(el("button", {
        type: "button", class: "chip" + (act ? " active" : ""), "aria-pressed": act ? "true" : "false", text: gm,
        onclick: function () { chemState.sweepGeom = gm; renderChemistryTab(); },
      }));
    });
    swBtns.appendChild(el("button", {
      type: "button", class: "chip" + (chemState.sweepLog ? " active" : ""), "aria-pressed": chemState.sweepLog ? "true" : "false",
      text: chemState.sweepLog ? "Y-axis: Log10" : "Y-axis: Linear",
      onclick: function () { chemState.sweepLog = !chemState.sweepLog; renderChemistryTab(); },
    }));

    renderChemAccuracyChart();
    renderChemNoiseSweepChart();

    // VQE & QWC table
    const vqeBody = document.getElementById("chemVqeBody");
    clear(vqeBody);
    for (const r of ch.vqe_matrix) {
      const cxText = r.cx_min === r.cx_max ? fmtInt(r.cx_min) : fmtInt(r.cx_min) + "–" + fmtInt(r.cx_max);
      const qwcPass = r.noisy_max_qwc <= r.qwc_cap;
      vqeBody.appendChild(el("tr", null, [
        el("td", { style: "font-weight:600", text: r.ansatz_label + " · " + r.space }),
        el("td", { class: "num", text: cxText }),
        el("td", { class: "num " + (r.ideal_passed ? "cell-pass" : "cell-fail"), text: r.ideal_mean_err_mha.toFixed(2) + " mHa" }),
        el("td", { class: "num " + (r.ideal_passed ? "cell-pass" : "cell-fail"), text: r.ideal_passed ? "PASS" : "FAIL" }),
        el("td", { class: "num cell-fail", text: "+" + r.noisy_mean_err_mha.toFixed(2) + " mHa" }),
        el("td", { class: "num " + (r.noisy_max_s2 <= 0.05 ? "cell-pass" : "cell-fail"), text: r.noisy_max_s2.toFixed(4) }),
        el("td", { class: "num " + (qwcPass ? "cell-pass" : "cell-fail"), text: fmtInt(r.noisy_max_qwc) + " / " + fmtInt(r.qwc_cap) }),
        el("td", { class: "num cell-fail", text: r.noisy_passed ? "PASS" : "FAIL" }),
      ]));
    }

    // QPE table
    const qpeBody = document.getElementById("chemQpeBody");
    clear(qpeBody);
    for (const q of ch.qpe_rows) {
      qpeBody.appendChild(el("tr", null, [
        el("td", { class: "mono", style: "font-weight:600", text: q.space + " " + q.geometry + " (" + q.n_system_qubits + "q)" }),
        el("td", { class: "num", text: fmtInt(q.non_id_terms) }),
        el("td", { class: "num", text: q.lambda_ha.toFixed(2) + " Ha" }),
        el("td", { class: "num", text: fmtInt(q.walk_queries) }),
        el("td", { class: "num", text: String(q.logical_qubits) }),
        el("td", { class: "num", text: fmtSci(q.total_t_gates) }),
        el("td", { class: "num", text: (q.hf_rep_ag !== null ? q.hf_rep_ag.toFixed(2) : "∞") + " / " + (q.hf_rep_c1 !== null ? q.hf_rep_c1.toFixed(2) : "0 overlap") }),
      ]));
    }

    // Isomerization gap badges
    const isoHost = document.getElementById("chemIsoBadges");
    clear(isoHost);
    for (const g of ch.isomerization_gaps) {
      const sign = g.delta_e_mha >= 0 ? "+" : "";
      isoHost.appendChild(el("span", { class: g.category === "active_fci" ? "badge badge-teal" : "badge", text: g.method + ": " + sign + g.delta_e_mha.toFixed(2) + " mHa" }));
    }
  }

  // --- Tab 4: Preregistrations & Methodological Reviews ---
  function renderReviewsTab() {
    const preHost = document.getElementById("preregContainer");
    clear(preHost);
    if (!DATA.experiments.length) {
      preHost.appendChild(el("div", { class: "callout callout-amber", text: "No experiment preregistrations present in this ledger snapshot." }));
    } else {
      for (const exp of DATA.experiments) {
        const ruleNodes = exp.preregistered_rules.map(function (r) {
          return el("li", null, [el("strong", { text: r.title + ": " }), el("span", { text: r.detail })]);
        });
        const card = el("div", { class: "card" }, [
          el("div", { class: "card-head" }, [
            el("div", null, [
              el("h3", { text: exp.id + " — " + exp.project + " (" + exp.date_utc + ")" }),
              el("p", { class: "card-desc", text: exp.hypothesis }),
            ]),
            el("div", { class: "exp-meta" }, [
              el("span", { class: verdictBadgeClass(exp.verdict), text: exp.verdict }),
              el("span", { class: decisionBadgeClass(exp.project_decision), text: exp.project_decision }),
            ]),
          ]),
          el("div", { class: "detail-box", style: "margin-bottom:10px" }, [
            el("h4", { text: "Frozen Success Threshold" }),
            el("p", { text: exp.success_threshold }),
          ]),
          ruleNodes.length ? el("ol", { class: "rule-list" }, ruleNodes) : null,
          exp.pre_execution_notes ? el("div", { class: "callout callout-amber" }, [
            el("strong", { text: "Pre-execution methodological disclosure: " }),
            el("span", { text: exp.pre_execution_notes.slice(0, 620) + (exp.pre_execution_notes.length > 620 ? "..." : "") }),
          ]) : null,
          el("div", { class: "callout callout-teal" }, [
            el("strong", { text: "What would change the decision: " }),
            el("span", { text: exp.what_would_change }),
          ]),
        ]);
        preHost.appendChild(card);
      }
    }

    const revHost = document.getElementById("reviewsContainer");
    clear(revHost);
    for (const rev of DATA.reviews) {
      const box = el("div", { class: "card" }, [
        el("div", { class: "card-head" }, [
          el("div", null, [
            el("h3", { text: rev.title }),
            el("p", { class: "card-desc mono", text: rev.path + " · SHA-256 " + rev.sha256.slice(0, 16) + "..." }),
          ]),
        ]),
        rev.purpose ? el("p", { style: "margin:0 0 8px;font-size:0.88rem", text: rev.purpose }) : null,
        rev.highlights.length ? el("ul", { class: "rule-list" }, rev.highlights.map(function (h) { return el("li", { text: h }); })) : null,
      ]);
      for (const tbl of rev.tables) {
        const tbody = el("tbody", null, tbl.rows.map(function (r) {
          return el("tr", null, r.map(function (cell) { return el("td", { text: cell }); }));
        }));
        box.appendChild(el("div", { class: "table-wrap", style: "margin-top:10px" }, [
          el("table", null, [
            el("thead", null, el("tr", null, tbl.headers.map(function (h) { return el("th", { text: h }); }))),
            tbody,
          ]),
        ]));
      }
      if (rev.attribution) {
        box.appendChild(el("p", { style: "margin:10px 0 0;font-size:0.8rem;color:var(--muted)", text: rev.attribution }));
      }
      revHost.appendChild(box);
    }

    const protoHost = document.getElementById("protocolRules");
    clear(protoHost);
    for (const r of DATA.protocol.ground_rules) {
      protoHost.appendChild(el("li", { text: r }));
    }
    const verdHost = document.getElementById("verdictGlossary");
    clear(verdHost);
    for (const v of DATA.protocol.verdicts) {
      verdHost.appendChild(el("span", { class: verdictBadgeClass(v.token), title: v.description, text: v.token + ": " + v.description }));
    }
  }

  // --- Tab 5: Provenance, Scope Guard & Zero-Backend Export ---
  function triggerDownload(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    announce("Downloaded " + filename);
  }

  function csvCell(val) {
    const s = String(val === null || val === undefined ? "" : val);
    if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  }

  function buildExperimentsCsv() {
    const header = ["id", "date_utc", "project", "execution_type", "verdict", "project_decision", "human_review", "report_path", "report_sha256"];
    const lines = [header.join(",")];
    for (const e of DATA.experiments) {
      lines.push(header.map(function (k) { return csvCell(e[k]); }).join(","));
    }
    return lines.join("\n") + "\n";
  }

  function buildHashesCsv() {
    const lines = ["kind,path,sha256"];
    for (const e of DATA.experiments) {
      lines.push(["report", csvCell(e.report_path), csvCell(e.report_sha256)].join(","));
    }
    if (DATA.scope_inventory && DATA.scope_inventory.frozen_evidence) {
      for (const f of DATA.scope_inventory.frozen_evidence) {
        lines.push(["frozen_evidence", csvCell(f.path), csvCell(f.sha256)].join(","));
      }
    }
    return lines.join("\n") + "\n";
  }

  function renderProvenanceTab() {
    const metaHost = document.getElementById("scopeMetaGrid");
    clear(metaHost);
    const sc = DATA.scope_inventory;
    const items = [
      { label: "Ledger Summary Schema", val: DATA.ledger_summary.schema_id },
      { label: "Scope Baseline", val: sc.present ? "schema v" + sc.schema_version + " (" + sc.generated_at_utc + ")" : "Not present" },
      { label: "Pinned Baseline Commit", val: sc.present && sc.head_commit_at_generation ? sc.head_commit_at_generation.slice(0, 12) : "—" },
      { label: "Protected / Frozen Files", val: sc.present ? sc.protected_file_count + " / " + sc.frozen_evidence_count : "0 / 0" },
    ];
    for (const it of items) {
      metaHost.appendChild(el("div", { class: "kpi" }, [
        el("div", { class: "kpi-label", text: it.label }),
        el("div", { class: "kpi-val", style: "font-size:0.96rem", text: it.val }),
      ]));
    }

    const filterInput = document.getElementById("hashSearch");
    function renderHashTable() {
      const q = (filterInput.value || "").trim().toLowerCase();
      const tbody = document.getElementById("hashesBody");
      clear(tbody);
      const rows = [];
      for (const e of DATA.experiments) {
        rows.push({ kind: "Report", path: e.report_path, sha256: e.report_sha256 });
      }
      if (sc.present) {
        rows.push({ kind: "Scope Baseline", path: "scope-baseline.json", sha256: sc.sha256 });
        for (const f of sc.frozen_evidence) {
          rows.push({ kind: "Frozen Evidence", path: f.path, sha256: f.sha256 });
        }
      }
      for (const r of DATA.reviews) {
        rows.push({ kind: "Review", path: r.path, sha256: r.sha256 });
      }
      const matched = rows.filter(function (r) {
        return !q || r.path.toLowerCase().includes(q) || r.sha256.toLowerCase().includes(q) || r.kind.toLowerCase().includes(q);
      });
      for (const r of matched) {
        tbody.appendChild(el("tr", null, [
          el("td", null, el("span", { class: "badge", text: r.kind })),
          el("td", { class: "mono", text: r.path }),
          el("td", { class: "mono", style: "font-size:0.78rem;word-break:break-all", text: r.sha256 }),
        ]));
      }
    }
    filterInput.addEventListener("input", renderHashTable);
    renderHashTable();

    document.getElementById("dlLedgerJson").addEventListener("click", function () {
      triggerDownload("quantum-use-ledger-summary.json", JSON.stringify(DATA.ledger_summary, null, 2) + "\n", "application/json");
    });
    document.getElementById("dlExperimentsCsv").addEventListener("click", function () {
      triggerDownload("quantum-use-experiments.csv", buildExperimentsCsv(), "text/csv;charset=utf-8");
    });
    document.getElementById("dlHashesCsv").addEventListener("click", function () {
      triggerDownload("quantum-use-frozen-hashes.csv", buildHashesCsv(), "text/csv;charset=utf-8");
    });
    document.getElementById("dlFullJson").addEventListener("click", function () {
      triggerDownload("quantum-use-explorer-data.json", JSON.stringify(DATA, null, 2) + "\n", "application/json");
    });

    const copyBtn = document.getElementById("copyVerifyCmd");
    const cmdText = document.getElementById("verifyCmdBlock").textContent.trim();
    copyBtn.addEventListener("click", function () {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(cmdText).then(function () {
          copyBtn.textContent = "Copied verification commands";
          announce("Verification commands copied to clipboard");
          window.setTimeout(function () { copyBtn.textContent = "Copy CLI commands"; }, 2200);
        }).catch(function () {
          announce("Clipboard unavailable in this browser context");
        });
      }
    });
  }

  // --- Wire Search & Boot ---
  document.getElementById("matrixSearch").addEventListener("input", function (ev) {
    matrixState.search = ev.target.value || "";
    renderMatrixCards();
  });

  renderHero();
  renderMatrixFilters();
  renderMatrixCards();
  renderCandidatesAndRoadmap();
  renderRoboticsTab();
  renderChemistryTab();
  renderReviewsTab();
  renderProvenanceTab();
})();
"""


def render_explorer_html(root: Path | None = None) -> str:
    """Render the deterministic self-contained offline HTML document."""
    target_root = REPO_ROOT if root is None else Path(root)
    payload = build_explorer_payload(target_root)
    embedded_json = _safe_embed_json(payload)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; connect-src 'none'; frame-src 'none'; base-uri 'none'; form-action 'none';">
  <meta name="color-scheme" content="light dark">
  <title>Quantum Use — Offline Falsifiable Evidence Ledger Explorer</title>
  <style>{_CSS}
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <div id="liveAnnouncer" class="sr-only" aria-live="polite" aria-atomic="true"></div>

  <header class="site-header">
    <div class="header-inner">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">QU</div>
        <div>
          <h1 class="brand-title">Quantum Use · Evidence Ledger Explorer</h1>
          <p class="brand-sub">Falsifiable quantum-vs-classical benchmarks · Zero-dependency offline build</p>
        </div>
      </div>
      <div class="header-controls">
        <span class="badge badge-amber">hobby &amp; learning · AI-assisted</span>
        <button id="themeToggle" class="btn" type="button" aria-label="Cycle color theme between Auto, Light, and Dark">Theme: Auto</button>
      </div>
    </div>
  </header>

  <main id="main-content" class="container">
    <section class="scope-banner" aria-labelledby="scope-heading">
      <div class="scope-head">
        <div>
          <div class="scope-kicker">Honest Scope &amp; Epistemic Boundaries</div>
          <h2 id="scope-heading">Quantum computing tested against strong classical baselines — keeping every negative result intact</h2>
          <p>
            This is a personal hobby and learning repository developed with AI assistance. Every recorded run below is an agent-executed local CPU simulation (<code>$0.00 USD</code>, zero physical QPU or cloud GPU runs, <code>Human review: not reviewed</code>). Every metric, chart, and SHA-256 hash is compiled directly from tracked Markdown reports and frozen JSON receipts — never fabricated.
          </p>
        </div>
      </div>
      <div class="badge-row" aria-label="Epistemic boundary flags">
        <span class="badge badge-rose">quantum_advantage_claimed: false</span>
        <span class="badge badge-amber">human_review_verified_by_tool: false</span>
        <span class="badge badge-teal">offline_deterministic_build: true</span>
        <span class="badge badge-sky">zero_external_cdn: true</span>
      </div>
      <div id="heroKpis" class="kpi-grid"></div>
      <div class="spotlight-bar">
        <span class="spotlight-label">Jump to view:</span>
        <div id="spotlightPresets" class="filter-group"></div>
      </div>
    </section>

    <div class="tablist-wrap">
      <div class="tablist" role="tablist" aria-label="Evidence ledger views">
        <button id="tab-matrix" class="tab-btn" role="tab" type="button" aria-selected="true" aria-controls="panel-matrix" tabindex="0">1. Experiment Matrix</button>
        <button id="tab-robotics" class="tab-btn" role="tab" type="button" aria-selected="false" aria-controls="panel-robotics" tabindex="-1">2. Robotics QAOA (EXP-001..003)</button>
        <button id="tab-chemistry" class="tab-btn" role="tab" type="button" aria-selected="false" aria-controls="panel-chemistry" tabindex="-1">3. [Cu2O2]2+ VQE &amp; QPE (EXP-004)</button>
        <button id="tab-reviews" class="tab-btn" role="tab" type="button" aria-selected="false" aria-controls="panel-reviews" tabindex="-1">4. Preregistration &amp; Reviews</button>
        <button id="tab-provenance" class="tab-btn" role="tab" type="button" aria-selected="false" aria-controls="panel-provenance" tabindex="-1">5. Provenance &amp; Export</button>
      </div>
    </div>

    <!-- Panel 1: Experiment Matrix -->
    <section id="panel-matrix" class="tabpanel" role="tabpanel" aria-labelledby="tab-matrix">
      <div class="card">
        <div class="card-head">
          <div>
            <h3>Interactive Experiment Ledger Matrix</h3>
            <p id="matrixCount" class="card-desc"></p>
          </div>
        </div>
        <div class="filter-bar" role="region" aria-label="Filter experiments">
          <label for="matrixSearch" class="sr-only">Search experiments</label>
          <input id="matrixSearch" class="search-input" type="search" placeholder="Filter by ID, keyword, method, decision...">
          <div class="filter-group"><span class="filter-label">Domain:</span><div id="filterProject" class="filter-group"></div></div>
          <div class="filter-group"><span class="filter-label">Execution:</span><div id="filterExec" class="filter-group"></div></div>
          <div class="filter-group"><span class="filter-label">Verdict:</span><div id="filterVerdict" class="filter-group"></div></div>
          <div class="filter-group"><span class="filter-label">Decision:</span><div id="filterDecision" class="filter-group"></div></div>
        </div>
        <div id="expMatrixGrid" class="exp-grid"></div>
        <div id="expDetailDrawer" class="drawer" hidden aria-live="polite"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>Candidate Questions &amp; Status (CANDIDATES.md)</h3>
            <p class="card-desc">Untested or deferred ideas separated explicitly from executed evidence.</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Candidate</th>
                <th>Project</th>
                <th>Possible Quantum Approach</th>
                <th>Classical Comparison</th>
                <th>Current State</th>
              </tr>
            </thead>
            <tbody id="candidatesBody"></tbody>
          </table>
        </div>
      </div>

      <div id="roadmapCard" class="card">
        <div class="card-head">
          <div>
            <h3>Compute-Tier Escalation Ladder (ROADMAP.md)</h3>
            <p class="card-desc">Candidates advance from cheaper to costlier tiers only when classical baselines fail concrete thresholds.</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Tier</th>
                <th>Execution Type</th>
                <th>Spend Limit</th>
                <th>Entry Requirement</th>
                <th>Stop / Defer Condition</th>
              </tr>
            </thead>
            <tbody id="tiersBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Panel 2: Robotics QAOA (EXP-001..003) -->
    <section id="panel-robotics" class="tabpanel" role="tabpanel" aria-labelledby="tab-robotics" hidden>
      <div id="roboticsEmpty" class="card" hidden>
        <h3>No robotics QAOA receipts in this snapshot</h3>
        <p class="card-desc">Add executed EXP-001..EXP-003 receipts to populate interactive QAOA-vs-classical scaling charts.</p>
      </div>
      <div id="roboticsContent">
        <div class="card">
          <div class="card-head">
            <div>
              <h3>Swap/XY QAOA vs. Classical Solvers &amp; Metaheuristics (n = 4..10)</h3>
              <p class="card-desc">Sourced directly from <code>experiments/EXP-002/results.json</code>, <code>robustness.json</code>, and <code>experiments/EXP-003/results.json</code>.</p>
            </div>
          </div>
          <div id="roboticsModeBtns" class="chart-controls"></div>
          <div id="roboticsScalingChart" class="chart-box"></div>
          <div id="roboticsScalingLegend" class="legend"></div>
          <div id="roboticsScalingNote" class="callout callout-rose"></div>
        </div>

        <div>
          <div class="card">
            <div class="card-head">
              <div>
                <h3>Full-Qubit Gate &amp; Readout Noise Decay (EXP-003 Part B)</h3>
                <p class="card-desc">Real permutation-subspace leakage vs. EXP-002 Check 5 analytical survival bound <code>(1 - p_2q)^G</code>.</p>
              </div>
            </div>
            <div id="roboticsNoiseBtns" class="chart-controls"></div>
            <div id="roboticsNoiseChart" class="chart-box"></div>
            <div id="roboticsNoiseLegend" class="legend"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <div>
                <h3>Penalty-QUBO Baseline (EXP-001, 16 qubits, n = 4)</h3>
                <p class="card-desc">Unconstrained X-mixer Penalty-QUBO vs. exact McCormick-linearized SciPy HiGHS MILP (20 instances).</p>
              </div>
            </div>
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Method</th>
                    <th class="num">Raw Feasible</th>
                    <th class="num">Mean Best Gap</th>
                    <th class="num">Median Time</th>
                    <th class="num">vs. HiGHS</th>
                    <th class="num">Mean CX</th>
                  </tr>
                </thead>
                <tbody id="exp001Body"></tbody>
              </table>
            </div>
            <div class="callout callout-amber">
              Even in a noiseless ideal simulator, &gt;92% of Penalty-QUBO shots violated assignment constraints (1.40%–7.72% valid) while taking 384x–2,517x longer than exact HiGHS MILP (8.05 ms median).
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Panel 3: Chemistry VQE & QPE (EXP-004) -->
    <section id="panel-chemistry" class="tabpanel" role="tabpanel" aria-labelledby="tab-chemistry" hidden>
      <div id="chemEmpty" class="card" hidden>
        <h3>No electronic-structure receipts in this snapshot</h3>
        <p class="card-desc">Add executed EXP-004 Tier-0 and Tier-1 receipts to populate VQE accuracy, noise sweep, and QPE scaling views.</p>
      </div>
      <div id="chemContent">
        <div class="card">
          <div class="card-head">
            <div>
              <h3>[Cu2O2]2+ Chemical Accuracy Wall: Ideal vs. Primary Noisy VQE (EXP-004)</h3>
              <p class="card-desc">5-seed mean energy error (mHa, log scale) vs. exact active-space FCI across 9 frozen Hamiltonians (8–16 qubits). Exact <code>PySCF CASCI</code> solves all 9 to <code>0.00 mHa</code> in <code>0.272–0.830 s</code>.</p>
            </div>
          </div>
          <div class="chart-controls">
            <span class="filter-label">Active Space:</span>
            <div id="chemSpaceBtns" class="filter-group"></div>
            <span class="filter-label">Geometry:</span>
            <div id="chemGeomBtns" class="filter-group"></div>
          </div>
          <div id="chemAccuracyChart" class="chart-box"></div>
          <div id="chemAccuracyLegend" class="legend"></div>
          <div class="callout callout-rose">
            <strong>Key falsification result:</strong> <code>2-UCCGSD</code> achieves <code>0.00 mHa</code> noiselessly on 9/9 Hamiltonians (beating active-space <code>CCSD(T)</code>), yet under realistic low local depolarizing noise (<code>p_2q = 1e-4</code>, <code>p_ro = 1e-3</code> + REM) all 3 ansatze fail decisively (<code>0/135</code> noisy seeds &lt;= 1.6 mHa; <code>+8.92</code> to <code>+1,004.83 mHa</code>).
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <div>
              <h3>Gate-Noise Sweep (p_2q = 0..1e-3) &amp; Tier-0 Isomerization Gap</h3>
              <p class="card-desc">Best noiseless-optimal parameters evaluated across local depolarizing noise with exact tensor-product REM (unmitigated <code>p_ro = 1e-3</code> adds +5.33 to +12.21 mHa bias at <code>p_2q = 0</code>).</p>
            </div>
          </div>
          <div id="chemSweepBtns" class="chart-controls"></div>
          <div id="chemSweepChart" class="chart-box"></div>
          <div id="chemSweepLegend" class="legend"></div>
          <div style="margin-top:14px">
            <div class="filter-label" style="margin-bottom:6px">Tier-0 Isomerization Gap Delta E = E(f=0.0 bis-mu-oxo) - E(f=1.0 peroxo)</div>
            <div id="chemIsoBadges" class="badge-row"></div>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <div>
              <h3>Full-Hilbert QWC Shot Budgets &amp; Rule 7 Gate Breakdown</h3>
              <p class="card-desc">Exact QWC-grouped shots for 1-sigma &lt;= 1.6 mHa (caps: 1M cas4 / 2M cas6 / 5M cas8) and spin purity <code>|&lt;S^2&gt;| &lt;= 0.05</code>.</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Ansatz · Space</th>
                  <th class="num">CX Gates</th>
                  <th class="num">Ideal Mean Err</th>
                  <th class="num">Ideal Gate</th>
                  <th class="num">Noisy Mean Err</th>
                  <th class="num">Noisy max |S^2|</th>
                  <th class="num">Noisy max QWC / Cap</th>
                  <th class="num">Noisy Gate</th>
                </tr>
              </thead>
              <tbody id="chemVqeBody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <div>
              <h3>Analytical Pauli-LCU QPE Fault-Tolerant Scaling (eps = 1.6 mHa)</h3>
              <p class="card-desc">Per single QPE run before multiplying by initial-state overlap repetition <code>1/|c_HF|^2</code>. Note zero RHF overlap with the lowest C1 singlet on <code>f00 cas8</code>.</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Hamiltonian</th>
                  <th class="num">Non-I Paulis (L)</th>
                  <th class="num">1-Norm (lambda)</th>
                  <th class="num">Walk Queries</th>
                  <th class="num">Logical Qubits</th>
                  <th class="num">Total T Gates</th>
                  <th class="num">1/|c_HF|^2 (Ag / C1)</th>
                </tr>
              </thead>
              <tbody id="chemQpeBody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- Panel 4: Preregistration & Reviews -->
    <section id="panel-reviews" class="tabpanel" role="tabpanel" aria-labelledby="tab-reviews" hidden>
      <div class="card">
        <div class="card-head">
          <div>
            <h3>Ledger Ground Rules &amp; Verdict Vocabulary</h3>
            <p class="card-desc">Separating execution, task validity, and practical project advantage on every report.</p>
          </div>
        </div>
        <ul id="protocolRules" class="rule-list"></ul>
        <div id="verdictGlossary" class="badge-row" style="margin-top:12px"></div>
      </div>

      <h3 style="font-family:var(--font-serif);margin:18px 0 10px">Preregistered Rules, Thresholds &amp; Kill Switches</h3>
      <div id="preregContainer"></div>

      <h3 style="font-family:var(--font-serif);margin:18px 0 10px">Portfolio Inventories &amp; Bottleneck Reviews</h3>
      <div id="reviewsContainer"></div>
    </section>

    <!-- Panel 5: Provenance, Scope Guard & Export -->
    <section id="panel-provenance" class="tabpanel" role="tabpanel" aria-labelledby="tab-provenance" hidden>
      <div class="card">
        <div class="card-head">
          <div>
            <h3>Zero-Backend Export &amp; Local CLI Verification</h3>
            <p class="card-desc">All downloads are generated locally in browser memory via <code>Blob</code> — zero server or external network requests.</p>
          </div>
        </div>
        <div id="scopeMetaGrid" class="kpi-grid"></div>
        <div class="export-row">
          <button id="dlLedgerJson" class="btn btn-primary" type="button">Download ledger-summary.json</button>
          <button id="dlExperimentsCsv" class="btn" type="button">Download experiments.csv</button>
          <button id="dlHashesCsv" class="btn" type="button">Download frozen-hashes.csv</button>
          <button id="dlFullJson" class="btn" type="button">Download explorer-data.json</button>
          <button id="copyVerifyCmd" class="btn" type="button">Copy CLI commands</button>
        </div>
        <pre id="verifyCmdBlock" class="code-block">python3 tools/validate_experiments.py --root .
python3 tools/check_scope_drift.py --root .
python3 tools/export_ledger_summary.py --root .
python3 scripts/build_explorer.py --check
python3 -m unittest discover -s tests -v</pre>
      </div>

      <div class="card">
        <div class="card-head">
          <div>
            <h3>Frozen Evidence &amp; Document SHA-256 Registry</h3>
            <p class="card-desc">Every committed report, review, scope baseline, and frozen JSON/FCIDUMP evidence digest pinned in the repository.</p>
          </div>
        </div>
        <div class="filter-bar">
          <label for="hashSearch" class="sr-only">Filter artifact hashes</label>
          <input id="hashSearch" class="search-input" type="search" placeholder="Search by path, kind, or SHA-256 prefix...">
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Kind</th>
                <th>Repository Path</th>
                <th>SHA-256 Digest</th>
              </tr>
            </thead>
            <tbody id="hashesBody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="footer-inner">
      <span><strong>quantum-use</strong> · Personal hobby &amp; learning evidence ledger · AI-assisted development, owner review pending</span>
      <span>Generated deterministically by <code>scripts/build_explorer.py</code> · Zero CDN · Offline-first</span>
    </div>
  </footer>

  <script id="explorer-data" type="application/json">{embedded_json}</script>
  <script>{_JS}
  </script>
</body>
</html>
"""
    if len(html.encode("utf-8")) > MAX_HTML_BYTES:
        raise ExplorerBuildError(f"rendered HTML exceeds {MAX_HTML_BYTES} bytes")
    return html


def _write_all(fd: int, data: bytes) -> None:
    offset = 0
    while offset < len(data):
        written = os.write(fd, data[offset:])
        if written <= 0:
            raise OSError("short write made no progress")
        offset += written


def _write_html_atomic(out_path: Path, html_text: str) -> str:
    if out_path.is_symlink():
        raise ExplorerBuildError(f"refusing to write to symbolic link: {out_path}")
    parent = out_path.parent
    if parent.exists():
        if parent.is_symlink() or not parent.is_dir():
            raise ExplorerBuildError(f"output parent must be a real directory: {parent}")
    else:
        parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        info = out_path.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ExplorerBuildError(f"output path must be a regular non-symlink file: {out_path}")

    data = html_text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(parent))
    tmp_path = Path(tmp_name)
    try:
        try:
            _write_all(fd, data)
        finally:
            os.close(fd)
            fd = -1
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return _sha256_bytes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="repository root to read (default: script's repository)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output HTML path (default: <root>/docs/index.html)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing output matches rendered HTML without modifying files",
    )
    args = parser.parse_args(argv)
    resolved_root = args.root.resolve()
    out_path = args.out if args.out is not None else (resolved_root / DEFAULT_OUT_RELATIVE)

    try:
        rendered = render_explorer_html(resolved_root)
        expected_bytes = rendered.encode("utf-8")
        expected_sha = _sha256_bytes(expected_bytes)

        if args.check:
            try:
                info = out_path.lstat()
            except FileNotFoundError:
                print(f"explorer check FAILED: missing output file {out_path}", file=sys.stderr)
                return 1
            except OSError as error:
                print(f"explorer check ERROR: cannot inspect {out_path}: {error}", file=sys.stderr)
                return 2
            if stat.S_ISLNK(info.st_mode) or out_path.is_symlink():
                print(f"explorer check ERROR: refusing symbolic link {out_path}", file=sys.stderr)
                return 2
            if not stat.S_ISREG(info.st_mode):
                print(f"explorer check ERROR: target must be a regular file {out_path}", file=sys.stderr)
                return 2
            existing_raw = _read_regular_bytes(out_path, str(out_path), max_bytes=MAX_HTML_BYTES)
            existing_norm = existing_raw.decode("utf-8").replace("\r\n", "\n")
            if existing_norm != rendered:
                print(
                    f"explorer check FAILED: {out_path} is stale (expected sha256={expected_sha[:16]}...)",
                    file=sys.stderr,
                )
                return 1
            print(f"explorer check OK: {out_path} ({len(expected_bytes)} bytes, sha256={expected_sha})")
            return 0

        written_sha = _write_html_atomic(out_path, rendered)
        print(f"wrote {out_path} ({len(expected_bytes)} bytes, sha256={written_sha})")
        return 0
    except (ExplorerBuildError, OSError, UnicodeError) as error:
        print(f"explorer build ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
