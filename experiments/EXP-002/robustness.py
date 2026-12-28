#!/usr/bin/env python3
"""EXP-002 robustness checks: a stronger classical sampler and stricter accounting for QAOA.

Written after tuning and before any evaluation result was seen. The checks reuse the finished
receipt and cannot change the preregistered decision. The output file is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import exp002_problem as problem
import run_exp002 as run
from exp002_problem import Instance, candidates_to_99, sha256_bytes

RESULTS_PATH = problem.EXP_DIR / "results.json"
SEARCHES = 2000  # simulated searches per instance
CHECKS = ("no_repeats", "cost_layers", "both", "with_training")


# --- Local search that never pays twice for the same assignment -------------------------------


def distinct_scored(values: list[int], neighbours: list[list[int]], starts: Iterable[int], rule: str) -> int:
    """Distinct assignments scored by restarted swap descent, up to and including the first optimum.

    An assignment that was already scored is looked up for free and is never used as a restart.
    """
    best, seen = min(values), set()
    for start in starts:
        if start in seen:
            continue
        seen.add(start)
        if values[start] == best:
            return len(seen)
        current = start
        while current is not None:
            following = None
            for neighbour in neighbours[current]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    if values[neighbour] == best:
                        return len(seen)
                if values[neighbour] < values[current if following is None else following]:
                    following = neighbour
                    if rule == "first":
                        break
            current = following
    raise ValueError("the starts did not cover every assignment")


def no_repeat_candidates(instance: Instance, index: int, rule: str, searches: int = SEARCHES) -> int:
    """Budget within which 99% of simulated no-repeat searches have scored an optimum."""
    values = problem.assignment_costs(instance, problem.permutation_states(instance.n)).tolist()
    neighbours = problem.swap_table(instance.n).T.tolist()
    rng = np.random.default_rng([problem.EVALUATION_SEED, instance.n, index, SEARCHES])
    counts = [distinct_scored(values, neighbours, rng.permutation(len(values)).tolist(), rule) for _ in range(searches)]
    return int(np.percentile(counts, 99, method="inverted_cdf"))


# --- Stricter accounting, computed from the receipt --------------------------------------------


def median_ratio(quantum: list[float], classical: list[float]) -> float:
    return statistics.median(q / c for q, c in zip(quantum, classical, strict=True))


def largest_gate_error(success: list[float], gates: list[int], classical: list[float]) -> float | None:
    """Largest two-qubit error rate that keeps the median ratio within the threshold, if any error wastes the shot."""

    def passes(error: float) -> bool:
        shots = [candidates_to_99(p * (1.0 - error) ** count) for p, count in zip(success, gates, strict=True)]
        return median_ratio(shots, classical) <= run.MAX_CANDIDATE_RATIO

    if not passes(0.0):
        return None
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if passes(middle) else (low, middle)
    return low


def summarize(records: list[dict[str, Any]], no_repeats: list[int]) -> dict[str, Any]:
    """Median QAOA / classical ratio for every configuration and size under each check."""
    summary: dict[str, Any] = {}
    for name in records[0]["quantum"]:
        layers = int(name.rsplit("p", 1)[1])
        sizes = {}
        for n in sorted({record["n"] for record in records if name in record["quantum"]}):
            rows = [(record, count) for record, count in zip(records, no_repeats, strict=True) if record["n"] == n]
            cells = [record["quantum"][name] for record, _ in rows]
            success = [cell["runs"]["p_optimum"][cell["selected_run"]] for cell in cells]
            shots = [candidates_to_99(p) for p in success]
            evaluations = [(layers + 1) * count for count in shots]
            trained = [count + sum(cell["runs"]["training_evaluations"]) for count, cell in zip(shots, cells)]
            local = [record["local_search"]["candidates_to_99"] for record, _ in rows]
            strict = [count for _, count in rows]
            sizes[str(n)] = {
                "preregistered": median_ratio(shots, local),
                "no_repeats": median_ratio(shots, strict),
                "cost_layers": median_ratio(evaluations, local),
                "both": median_ratio(evaluations, strict),
                "with_training": median_ratio(trained, local),
                "largest_gate_error": largest_gate_error(success, [cell["two_qubit_gates"] for cell in cells], local),
            }
        passed = {check: all(row[check] <= run.MAX_CANDIDATE_RATIO for row in sizes.values()) for check in CHECKS}
        summary[name] = {"passes_at_every_size": passed, "sizes": sizes}
    return summary


def check(results_path: Path = RESULTS_PATH, tuning_path: Path = run.TUNING_PATH) -> dict[str, Any]:
    raw_results, raw_tuning = results_path.read_bytes(), tuning_path.read_bytes()
    receipt, rules = json.loads(raw_results), json.loads(raw_tuning)["classical"]["local_search"]
    if receipt["tuning_sha256"] != sha256_bytes(raw_tuning):
        raise ValueError("the receipt was made with a different tuning record")
    suites = problem.load_evaluation()
    no_repeats, seen = [], dict.fromkeys(suites, 0)
    for record in receipt["records"]:
        n, index = record["n"], seen[record["n"]]
        if suites[n][index].instance_id != record["id"]:
            raise ValueError(f"unexpected instance {record['id']}")
        no_repeats.append(no_repeat_candidates(suites[n][index], index, rules[str(n)]["rule"]))
        seen[n] += 1
    return {
        "schema_version": 1,
        "experiment_id": "EXP-002",
        "stage": "robustness",
        "provenance": run.provenance(),
        "script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "results_sha256": sha256_bytes(raw_results),
        "summary": summarize(receipt["records"], no_repeats),
        "records": [
            {"id": record["id"], "n": record["n"], "no_repeat_candidates": count}
            for record, count in zip(receipt["records"], no_repeats, strict=True)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH, help="finished evaluation receipt")
    parser.add_argument("--tuning", type=Path, default=run.TUNING_PATH, help="tuning record used by that receipt")
    parser.add_argument("--out", type=Path, required=True, help="new JSON file (never overwritten)")
    arguments = parser.parse_args(argv)
    if arguments.out.exists():
        parser.error(f"refusing to overwrite {arguments.out}")
    record = check(arguments.results, arguments.tuning)
    for name, row in record["summary"].items():
        ratios = "  ".join(f"n={n} {cell['both']:.2f}" for n, cell in row["sizes"].items())
        print(f"{name:24s} no repeats and cost layers: {ratios}")
    print(f"{arguments.out} SHA-256: {run.write_new(arguments.out, run.render(record))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
