#!/usr/bin/env python3
"""EXP-002: constraint-preserving QAOA vs. tuned exact solvers and equal-budget classical sampling.

Two stages keep the evaluation data out of every tuning choice:

``tune``      uses only the tuning instances to pick transferred QAOA angles, the xy penalty, the
              CP-SAT and HiGHS settings, and the local-search rule.
``evaluate``  applies those frozen choices to the evaluation instances and scores the
              preregistered thresholds in experiments/EXP-002.md.

Output files are never overwritten.
"""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):  # must precede the NumPy import
    os.environ.setdefault(_name, "1")

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import ortools
import scipy
from scipy.optimize import minimize

import exp002_problem as problem
from exp002_ansatz import MIXERS, Ansatz, two_qubit_gates
from exp002_problem import SIZES, Instance, candidates_to_99, local_search, sha256_bytes

TUNING_PATH = problem.EXP_DIR / "tuning.json"
SOURCE_FILES = ("exp002_problem.py", "exp002_ansatz.py", "run_exp002.py")

MIXER_SIZES = {"swap": SIZES, "xy": (4, 5, 6)}  # 7**7 amplitudes make xy tuning impractical at n = 7
DEPTHS = (1, 2, 3)
PROTOCOLS = ("per-instance", "transferred")
RUNS = 5  # optimizer restarts (per-instance) or sampling seeds (transferred, random)
MAXITER = 150
SHOTS = 4096

XY_PENALTIES = (5_000, 10_000, 20_000)
TUNING_STARTS = 8
TUNING_MAXITER = 200
TUNING_TIME_LIMIT_S = 20.0
LOCAL_SEARCH_RULES = ("best", "first")

MAX_MEAN_GAP_PCT = 1.0
MAX_SEED_STD_PP = 0.5
MIN_FEASIBLE_RATE = 0.5
MAX_TIME_FLOOR_S = 0.10
MAX_CANDIDATE_RATIO = 0.5


# --- Shared pieces ---------------------------------------------------------------------------


def optimize_angles(loss: Any, start: np.ndarray, maxiter: int) -> Any:
    return minimize(loss, start, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3, "tol": 1e-4})


def random_angles(rng: np.random.Generator, depth: int) -> np.ndarray:
    return np.concatenate([rng.uniform(0.0, 2.0, depth), rng.uniform(0.0, math.pi, depth)])


def sample(ansatz: Ansatz, probabilities: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    """Draw SHOTS basis states and keep the best valid assignment."""
    cdf = np.cumsum(probabilities)
    drawn = np.searchsorted(cdf / cdf[-1], rng.random(SHOTS), side="right")
    drawn = drawn[ansatz.feasible[drawn]]
    if not len(drawn):
        return {"feasible_shots": 0, "tasks": None, "objective": None}
    best = drawn[np.argmin(ansatz.costs[drawn])]
    return {
        "feasible_shots": len(drawn),
        "tasks": ansatz.states[best].tolist(),
        "objective": int(ansatz.costs[best]),
    }


def short(value: float) -> float:
    """Nine significant digits keep the receipt compact; the summary is derived from these values."""
    return float(f"{value:.9g}")


def columns(runs: list[dict[str, Any]]) -> dict[str, list[Any]]:
    return {key: [run[key] for run in runs] for key in runs[0]}


def write_new(path: Path, text: str) -> str:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(text)
    return sha256_bytes(text.encode())


def provenance() -> dict[str, Any]:
    def git(*arguments: str) -> str | None:
        done = subprocess.run(
            ["git", "-C", str(problem.EXP_DIR), *arguments], capture_output=True, text=True, check=False
        )
        return done.stdout.strip() if done.returncode == 0 else None

    cpu = platform.processor() or "unknown"
    if Path("/proc/cpuinfo").is_file():
        names = [line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(git("status", "--porcelain")),
        "source_sha256": {name: sha256_bytes((problem.EXP_DIR / name).read_bytes()) for name in SOURCE_FILES},
        "instances_sha256": problem.INSTANCES_SHA256,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "ortools": ortools.__version__,
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "load_average_at_start": [round(value, 2) for value in os.getloadavg()] if hasattr(os, "getloadavg") else None,
    }


# --- Stage 1: tuning -------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _tuning_ansatze(mixer: str, n: int, penalty: int) -> list[Ansatz]:
    return [Ansatz(instance, mixer, penalty) for instance in problem.load_tuning()[n]]


def tune_angles(task: tuple[str, int, int, int, int]) -> tuple[float, list[float]]:
    """Maximize the mean log probability of an optimum over the tuning instances of one size."""
    mixer, n, penalty, depth, start = task
    ansatze = _tuning_ansatze(mixer, n, penalty)
    if start == 0:  # a linear annealing-style ramp; the other starts are random
        ramp = (np.arange(depth) + 0.5) / depth
        angles = np.concatenate([ramp, 1.0 - ramp])
    else:
        angles = random_angles(np.random.default_rng([problem.TUNING_SEED, *map(ord, mixer), n, penalty, depth, start]), depth)

    def loss(params: np.ndarray) -> float:
        hits = [float(a.probabilities(params)[a.optimal].sum()) for a in ansatze]
        return -statistics.fmean(math.log(max(hit, 1e-300)) for hit in hits)

    result = optimize_angles(loss, angles, TUNING_MAXITER)
    return loss(result.x), [float(value) for value in result.x]


def tune_all_angles(sizes: tuple[int, ...], workers: int) -> dict[str, Any]:
    tasks = [
        (mixer, n, penalty, depth, start)
        for mixer in MIXERS
        for n in MIXER_SIZES[mixer]
        if n in sizes
        for penalty in (XY_PENALTIES if mixer == "xy" else (0,))
        for depth in DEPTHS
        for start in range(TUNING_STARTS)
    ]
    with ProcessPoolExecutor(workers) as pool:
        results = dict(zip(tasks, pool.map(tune_angles, tasks)))
    angles: dict[str, Any] = {mixer: {} for mixer in MIXERS}
    for mixer in MIXERS:
        for n in sorted({task[1] for task in tasks if task[0] == mixer}):
            best = {
                (task[2], task[3]): min(results[t] for t in tasks if t[:4] == task[:4])
                for task in tasks
                if task[:2] == (mixer, n)
            }
            # One penalty per size, chosen at the deepest circuit and used for every depth and protocol.
            penalty = min((loss, penalty) for (penalty, depth), (loss, _) in best.items() if depth == DEPTHS[-1])[1]
            angles[mixer][str(n)] = {
                "penalty": penalty,
                "params": {str(depth): best[penalty, depth][1] for depth in DEPTHS},
                "mean_log_optimum_probability": {
                    f"penalty={key[0]},depth={key[1]}": -loss for key, (loss, _) in sorted(best.items())
                },
            }
    return angles


def tune_classical(sizes: tuple[int, ...]) -> dict[str, Any]:
    solvers = {
        "cpsat": (problem.solve_cpsat, problem.CPSAT_CONFIGS),
        "highs": (problem.solve_highs, problem.HIGHS_CONFIGS),
    }
    chosen: dict[str, Any] = {name: {} for name in (*solvers, "local_search")}
    for n in sizes:
        instances = problem.load_tuning()[n]
        for name, (solve, configs) in solvers.items():
            solve(instances[0], **configs[0], time_limit_s=TUNING_TIME_LIMIT_S)  # library warm-up
            medians = [
                statistics.median(solve(i, **config, time_limit_s=TUNING_TIME_LIMIT_S)["time_s"] for i in instances)
                for config in configs
            ]
            best = min(range(len(configs)), key=medians.__getitem__)
            chosen[name][str(n)] = {
                "config": configs[best],
                "median_time_s": [{**config, "time_s": time_s} for config, time_s in zip(configs, medians)],
            }
        tables = [problem.assignment_costs(i, problem.permutation_states(n)) for i in instances]
        medians = {
            rule: statistics.median(local_search(costs, n, rule)["candidates_to_99"] for costs in tables)
            for rule in LOCAL_SEARCH_RULES
        }
        chosen["local_search"][str(n)] = {"rule": min(medians, key=medians.get), "median_candidates_to_99": medians}
        print(f"n={n}: classical settings tuned", flush=True)
    return chosen


def tune(sizes: tuple[int, ...] = SIZES, workers: int = 1) -> dict[str, Any]:
    start = time.perf_counter()
    record = {"schema_version": 1, "experiment_id": "EXP-002", "stage": "tuning", "provenance": provenance()}
    record["classical"] = tune_classical(sizes)
    record["angles"] = tune_all_angles(sizes, workers)
    record["wall_time_s"] = time.perf_counter() - start
    return record


# --- Stage 2: evaluation ---------------------------------------------------------------------


def run_quantum(
    instance: Instance, index: int, mixer: str, depth: int, protocol: str, settings: dict[str, Any]
) -> dict[str, Any]:
    """Solve one instance; the time includes building the cost table, which enumerates all states."""
    started = time.perf_counter()
    ansatz = Ansatz(instance, mixer, settings["penalty"])
    setup_s = time.perf_counter() - started
    runs: list[dict[str, Any]] = []
    used_params: list[list[float]] = []
    for run in range(RUNS):
        rng = np.random.default_rng(
            [problem.EVALUATION_SEED, *map(ord, mixer + protocol), instance.n, index, depth, run]
        )
        started = time.perf_counter()
        if protocol == "per-instance":
            result = optimize_angles(ansatz.expected_energy, random_angles(rng, depth), MAXITER)
            params, evaluations = result.x, int(result.nfev)
        else:
            params, evaluations = np.array(settings["params"][str(depth)]), 0
        probabilities = ansatz.probabilities(params)
        drawn = sample(ansatz, probabilities, rng)
        elapsed = time.perf_counter() - started
        used_params.append([short(value) for value in params])
        runs.append(
            {
                "training_evaluations": evaluations,
                "expected_energy": short(probabilities @ ansatz.scaled_energy),
                "p_optimum": short(probabilities[ansatz.optimal].sum()),
                "p_feasible": short(probabilities[ansatz.feasible].sum()),
                **drawn,
                "time_s": short(elapsed),
            }
        )
    # Select without looking at the optimum: lowest expected energy, or the first sampling seed.
    selected = min(range(RUNS), key=lambda i: runs[i]["expected_energy"]) if protocol == "per-instance" else 0
    solve_s = sum(run["time_s"] for run in runs) if protocol == "per-instance" else runs[0]["time_s"]
    return {
        "selected_run": selected,
        "params": used_params[selected],
        "time_s": short(setup_s + solve_s),
        "two_qubit_gates": two_qubit_gates(instance, mixer, depth),
        "runs": columns(runs),
    }


def evaluate_instance(instance: Instance, index: int, tuning: dict[str, Any]) -> dict[str, Any]:
    key = str(instance.n)
    exact = {
        "enumeration": problem.solve_enumeration(instance),
        "cpsat": problem.solve_cpsat(instance, **tuning["classical"]["cpsat"][key]["config"]),
        "highs": problem.solve_highs(instance, **tuning["classical"]["highs"][key]["config"]),
    }
    optimum = exact["enumeration"]["objective"]
    for name, solution in exact.items():
        if solution["proven"] and solution["objective"] != optimum:
            raise AssertionError(f"{name} disagrees with enumeration on {instance.instance_id}")

    uniform = Ansatz(instance, "swap")
    flat = np.full(len(uniform.costs), 1.0 / len(uniform.costs))
    record: dict[str, Any] = {
        "id": instance.instance_id,
        "n": instance.n,
        "optimum": optimum,
        "optimal_assignments": int(uniform.optimal.sum()),
        "exact": exact,
        "local_search": local_search(uniform.costs, instance.n, tuning["classical"]["local_search"][key]["rule"]),
        "random": {
            "p_optimum": float(uniform.optimal.mean()),
            "runs": columns(
                [
                    sample(uniform, flat, np.random.default_rng([problem.EVALUATION_SEED, instance.n, index, run]))
                    for run in range(RUNS)
                ]
            ),
        },
        "quantum": {},
    }
    for mixer in MIXERS:
        if instance.n not in MIXER_SIZES[mixer]:
            continue
        settings = tuning["angles"][mixer][key]
        for protocol in PROTOCOLS:
            for depth in DEPTHS:
                record["quantum"][f"{mixer}/{protocol}/p{depth}"] = run_quantum(
                    instance, index, mixer, depth, protocol, settings
                )
    return record


def gap_pct(record: dict[str, Any], value: int | None) -> float | None:
    return None if value is None else 100.0 * (value - record["optimum"]) / record["optimum"]


def sampling_summary(
    records: list[dict[str, Any]], runs: list[dict[str, list[Any]]], selected: list[int]
) -> dict[str, Any]:
    """Best-of-4,096 quality, seed-to-seed spread, and raw feasibility for one sampler at one size."""
    gaps = [[gap_pct(record, value) for value in run["objective"]] for record, run in zip(records, runs, strict=True)]
    complete = [statistics.fmean(suite) for suite in zip(*gaps, strict=True) if None not in suite]
    found = [row[i] for row, i in zip(gaps, selected, strict=True) if row[i] is not None]
    return {
        "instances_with_valid_result": len(found),
        "mean_best_gap_pct": statistics.fmean(found) if found else None,
        "complete_seed_suites": len(complete),
        "seed_std_pp": statistics.pstdev(complete) if len(complete) == RUNS else None,
        "mean_feasible_shot_rate": statistics.fmean(shots / SHOTS for run in runs for shots in run["feasible_shots"]),
    }


def median_interval(values: list[float]) -> list[float]:
    """Percentile bootstrap 95% interval for the median over instances."""
    draws = np.random.default_rng(0).integers(0, len(values), size=(10_000, len(values)))
    medians = np.median(np.array(values)[draws], axis=1)
    return [float(value) for value in np.percentile(medians, [2.5, 97.5])]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive every reported number and threshold from the per-instance records alone."""
    summary: dict[str, Any] = {"classical": {}, "random": {}, "quantum": {}}
    sizes = sorted({record["n"] for record in records})
    for n in sizes:
        rows = [record for record in records if record["n"] == n]
        exact = {}
        for name in ("enumeration", "cpsat", "highs"):
            times = [row["exact"][name]["time_s"] for row in rows]
            exact[name] = {
                "median_time_s": statistics.median(times),
                "max_time_s": max(times),
                "proven_optimal": sum(row["exact"][name]["proven"] for row in rows),
            }
        summary["classical"][str(n)] = {
            "instances": len(rows),
            **exact,
            "local_search_median_success": statistics.median(row["local_search"]["success"] for row in rows),
            "local_search_median_candidates": statistics.median(row["local_search"]["candidates_to_99"] for row in rows),
        }
        random_candidates = [candidates_to_99(row["random"]["p_optimum"]) for row in rows]
        summary["random"][str(n)] = {
            "median_candidates": statistics.median(random_candidates),
            **sampling_summary(rows, [row["random"]["runs"] for row in rows], [0] * len(rows)),
        }

    for name in sorted({name for record in records for name in record["quantum"]}):
        summary["quantum"][name] = {}
        for n in sizes:
            rows = [record for record in records if record["n"] == n and name in record["quantum"]]
            if not rows:
                continue
            cells = [row["quantum"][name] for row in rows]
            p_optimum = [cell["runs"]["p_optimum"][cell["selected_run"]] for cell in cells]
            candidates = [candidates_to_99(p) for p in p_optimum]
            ratios = [c / row["local_search"]["candidates_to_99"] for c, row in zip(candidates, rows)]
            classical = summary["classical"][str(n)]
            time_limit = max(min(classical[s]["median_time_s"] for s in ("cpsat", "highs")), MAX_TIME_FLOOR_S)
            entry = {
                "median_p_optimum": statistics.median(p_optimum),
                "median_candidates": statistics.median(candidates),
                "median_ratio_to_local_search": statistics.median(ratios),
                "ratio_interval_95": median_interval(ratios),
                "instances_below_local_search": sum(ratio < 1.0 for ratio in ratios),
                "median_time_s": statistics.median(cell["time_s"] for cell in cells),
                "median_two_qubit_gates": statistics.median(cell["two_qubit_gates"] for cell in cells),
                "mean_training_evaluations": statistics.fmean(sum(cell["runs"]["training_evaluations"]) for cell in cells),
                **sampling_summary(rows, [cell["runs"] for cell in cells], [cell["selected_run"] for cell in cells]),
            }
            entry["thresholds"] = {
                "task_quality": entry["instances_with_valid_result"] == len(rows)
                and entry["mean_best_gap_pct"] <= MAX_MEAN_GAP_PCT,
                "wall_clock": entry["median_time_s"] <= time_limit,
                "cost": True,  # local CPU only
                "reliability": entry["seed_std_pp"] is not None and entry["seed_std_pp"] <= MAX_SEED_STD_PP,
                "feasibility": entry["mean_feasible_shot_rate"] >= MIN_FEASIBLE_RATE,
                "sample_efficiency": entry["median_ratio_to_local_search"] <= MAX_CANDIDATE_RATIO,
            }
            summary["quantum"][name][str(n)] = entry
    return summary


def decide(summary: dict[str, Any]) -> str:
    """Preregistered rule: continue only if one configuration is sample-efficient and valid at every size."""
    for cells in summary["quantum"].values():
        if all(c["thresholds"]["sample_efficiency"] and c["thresholds"]["feasibility"] for c in cells.values()):
            return "continue research"
    return "defer"


def evaluate(
    tuning_path: Path = TUNING_PATH, sizes: tuple[int, ...] = SIZES, limit: int | None = None
) -> dict[str, Any]:
    start = time.perf_counter()
    raw = tuning_path.read_bytes()
    tuning = json.loads(raw)
    record = {"schema_version": 1, "experiment_id": "EXP-002", "stage": "evaluation", "provenance": provenance()}
    record["tuning_sha256"] = sha256_bytes(raw)
    suites, warmup = problem.load_evaluation(), problem.load_tuning()
    records = []
    for n in sizes:
        evaluate_instance_warmup(warmup[n][0], tuning)
        for index, instance in enumerate(suites[n][:limit]):
            records.append(evaluate_instance(instance, index, tuning))
            print(f"{instance.instance_id} done at {time.perf_counter() - start:.0f} s", flush=True)
    record["summary"] = summarize(records)
    complete = tuple(sizes) == SIZES and limit is None
    record["decision_rule_outcome"] = decide(record["summary"]) if complete else None
    record["wall_time_s"] = time.perf_counter() - start
    record["load_average_at_end"] = [round(value, 2) for value in os.getloadavg()] if hasattr(os, "getloadavg") else None
    record["records"] = records
    return record


def evaluate_instance_warmup(instance: Instance, tuning: dict[str, Any]) -> None:
    """Build shared tables and initialize solver libraries on a tuning instance, outside the timings."""
    key = str(instance.n)
    problem.solve_cpsat(instance, **tuning["classical"]["cpsat"][key]["config"])
    problem.solve_highs(instance, **tuning["classical"]["highs"][key]["config"])
    for mixer in MIXERS:
        if instance.n in MIXER_SIZES[mixer]:
            Ansatz(instance, mixer, tuning["angles"][mixer][key]["penalty"]).probabilities(np.zeros(2))


def render(record: dict[str, Any]) -> str:
    """JSON with one instance per line, so a changed record shows up as a one-line diff."""
    record = dict(record)
    records = record.pop("records", None)
    text = json.dumps(record, indent=1, allow_nan=False)
    if records is not None:
        lines = ",\n".join(json.dumps(row, separators=(",", ":"), allow_nan=False) for row in records)
        text = text[: text.rindex("\n}")] + f',\n "records": [\n{lines}\n]\n}}'
    return text + "\n"


def print_summary(record: dict[str, Any]) -> None:
    summary = record["summary"]
    for n, row in summary["classical"].items():
        times = "  ".join(f"{s} {1e3 * row[s]['median_time_s']:.2f} ms" for s in ("enumeration", "cpsat", "highs"))
        print(
            f"n={n}: {times}  candidates to 99%: local search {row['local_search_median_candidates']:.0f}, "
            f"random {summary['random'][n]['median_candidates']:.0f}"
        )
    for name, cells in summary["quantum"].items():
        for n, cell in cells.items():
            low, high = cell["ratio_interval_95"]
            print(
                f"{name:24s} n={n}  candidates {cell['median_candidates']:9.1f}  ratio "
                f"{cell['median_ratio_to_local_search']:.2f} [{low:.2f}, {high:.2f}]  "
                f"feasible {100 * cell['mean_feasible_shot_rate']:5.1f}%  time {cell['median_time_s']:.3f} s  "
                f"met {sum(cell['thresholds'].values())}/6"
            )
    print(f"Decision rule outcome: {record['decision_rule_outcome']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    tuning = stages.add_parser("tune", help="choose settings on the tuning instances")
    tuning.add_argument("--workers", type=int, default=1, help="processes for the angle search")
    evaluation = stages.add_parser("evaluate", help="score the evaluation instances with frozen settings")
    evaluation.add_argument("--tuning", type=Path, default=TUNING_PATH, help="tuning record to apply")
    for stage in (tuning, evaluation):
        stage.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=list(SIZES))
        stage.add_argument("--out", type=Path, required=True, help="new JSON file (never overwritten)")
    arguments = parser.parse_args(argv)
    if arguments.out.exists():
        parser.error(f"refusing to overwrite {arguments.out}")
    if not arguments.out.parent.is_dir():
        parser.error(f"output directory does not exist: {arguments.out.parent}")

    sizes = tuple(sorted(set(arguments.sizes)))
    if arguments.stage == "tune":
        record = tune(sizes, arguments.workers)
    else:
        record = evaluate(arguments.tuning, sizes)
        print_summary(record)
    print(f"{arguments.out} SHA-256: {write_new(arguments.out, render(record))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
