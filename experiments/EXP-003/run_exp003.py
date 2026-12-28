#!/usr/bin/env python3
"""EXP-003: extrapolated swap-mixer angles at n = 9 and 10, and gate-level noise at n = 3 and 4.

``tune``    picks one tabu-search setting on the EXP-002 tuning instances (n = 4 to 8) and freezes the angles.
``part-a``  noiseless circuits, classical searches and exact solvers for 9 and 10 robots.
``part-b``  noisy gate-by-gate circuits, classical searches and exact solvers for 3 and 4 robots.
``score``   applies the preregistered thresholds in experiments/EXP-003.md to both receipts.

Output files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterator

EXP_DIR = Path(__file__).resolve().parent
EXP002_DIR = EXP_DIR.parent / "EXP-002"
sys.path.insert(0, str(EXP002_DIR))

import run_exp002 as base  # noqa: E402  (sets the BLAS thread count before NumPy loads)

import numpy as np  # noqa: E402
import ortools  # noqa: E402
import scipy  # noqa: E402

import exp002_problem as problem  # noqa: E402
import exp003_circuit as circuit  # noqa: E402
import exp003_noise as noise  # noqa: E402
import exp003_search as search  # noqa: E402
from exp002_ansatz import Ansatz, two_qubit_gates  # noqa: E402
from exp002_problem import Instance, candidates_to_99, sha256_bytes  # noqa: E402

INSTANCES_PATH = EXP_DIR / "instances.json"
INSTANCES_SHA256 = "b696b327ce595cb9e7d1b4ffed6c9c6510527292873a94161af6cb4edca89e05"
UPSTREAM_TUNING_SHA256 = "b5026b4ab89d80e6d7504dd17af6b36b942cd2d4572ce17757c507971d75414d"
TUNING_PATH = EXP_DIR / "tuning.json"
PART_A_PATH = EXP_DIR / "part_a.json"
PART_B_PATH = EXP_DIR / "part_b.json"
SOURCE_FILES = ("exp003_circuit.py", "exp003_noise.py", "exp003_search.py", "run_exp003.py")
UPSTREAM_FILES = ("exp002_problem.py", "exp002_ansatz.py", "run_exp002.py")

EVALUATION_SEED = 20261230
PART_A_SIZES = (9, 10)
PART_B_SIZES = (3, 4)
PART_A_PER_SIZE = 20
PART_B_NEW_INSTANCES = 10  # at n = 3; n = 4 reuses the 20 EXP-001 instances

PROTOCOLS = ("frozen-n8", "linear-extrap")
DEPTHS = (2, 3)
CX_ERRORS = (0.0, 1e-4, 3e-4, 8e-4, 2e-3)
READOUT_ERRORS = (0.0, 1e-3)
PRIMARY_CX_ERROR = 1e-4
PRIMARY_READOUT_ERROR = 1e-3
TRAJECTORIES = 2048

TABU_TENURES = (0.5, 1.0, 2.0)  # tabu list size in units of n
TABU_PATIENCE = (1, 2, 4, 8)  # steps without a new best before a restart, in units of n
TABU_RULES = ("best", "first")
METHODS = ("local_search", "tabu")


# --- Frozen inputs -----------------------------------------------------------------------------


def frozen_instances_bytes() -> bytes:
    """New instances from the EXP-001 and EXP-002 cost distribution, one per line."""
    counts = {3: PART_B_NEW_INSTANCES, **dict.fromkeys(PART_A_SIZES, PART_A_PER_SIZE)}
    rows = [
        row for n, count in counts.items() for row in problem.generate_rows(EVALUATION_SEED, (n,), count, "exp003")
    ]
    body = ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows)
    head = f'"schema_version": 1, "experiment_id": "EXP-003", "cost_unit": 0.001, "seed": {EVALUATION_SEED}'
    return f'{{{head}, "evaluation": [\n{body}\n]}}\n'.encode()


def read_checked(path: Path, expected_sha256: str) -> Any:
    raw = path.read_bytes()
    if sha256_bytes(raw) != expected_sha256:
        raise ValueError(f"{path} does not match its frozen SHA-256")
    return json.loads(raw)


def load_evaluation(sizes: tuple[int, ...]) -> dict[int, list[Instance]]:
    """Evaluation instances by size; n = 4 is the unchanged EXP-001 suite."""
    suites: dict[int, list[Instance]] = {n: [] for n in sizes}
    if 4 in suites:
        suites[4] = problem.load_evaluation()[4]
    for row in read_checked(INSTANCES_PATH, INSTANCES_SHA256)["evaluation"]:
        if row["n"] in suites:
            suites[row["n"]].append(problem.make_instance(row["id"], row["n"], row["linear"], row["pair_weights"]))
    return suites


def frozen_angles() -> dict[str, dict[str, list[float]]]:
    """Angles of each configuration at every size, from the committed EXP-002 tuning record alone.

    ``frozen-n8`` reuses the n = 8 angles. ``linear-extrap`` fits each angle by least squares as a
    line in n over n = 4 to 8 and reads the line off at the requested size.
    """
    settings = read_checked(base.TUNING_PATH, UPSTREAM_TUNING_SHA256)["angles"]["swap"]
    trained_sizes = np.array(problem.SIZES, dtype=float)
    offsets = trained_sizes - trained_sizes.mean()
    angles: dict[str, dict[str, list[float]]] = {}
    for depth in DEPTHS:
        trained = np.array([settings[str(n)]["params"][str(depth)] for n in problem.SIZES])
        slope = offsets @ trained / (offsets @ offsets)
        for n in (*PART_B_SIZES, *PART_A_SIZES):
            line = trained.mean(axis=0) + slope * (n - trained_sizes.mean())
            for protocol, values in zip(PROTOCOLS, (trained[-1], line)):
                angles.setdefault(f"{protocol}/p{depth}", {})[str(n)] = [float(value) for value in values]
    return angles


def classical_settings(n: int) -> dict[str, Any]:
    """EXP-002 solver settings and local-search rule from the nearest size it tuned (4 to 8)."""
    tuned, key = read_checked(base.TUNING_PATH, UPSTREAM_TUNING_SHA256)["classical"], str(min(max(n, 4), 8))
    return {
        "cpsat": tuned["cpsat"][key]["config"],
        "highs": tuned["highs"][key]["config"],
        "rule": tuned["local_search"][key]["rule"],
    }


# --- Shared pieces -----------------------------------------------------------------------------


def provenance() -> dict[str, Any]:
    def git(*arguments: str) -> str | None:
        command = ["git", "-C", str(EXP_DIR), *arguments]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else None

    cpu = platform.processor() or "unknown"
    if Path("/proc/cpuinfo").is_file():
        names = [line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    files = [EXP_DIR / name for name in SOURCE_FILES] + [EXP002_DIR / name for name in UPSTREAM_FILES]
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(git("status", "--porcelain")),
        "source_sha256": {path.name: sha256_bytes(path.read_bytes()) for path in files},
        "instances_sha256": INSTANCES_SHA256,
        "upstream_tuning_sha256": UPSTREAM_TUNING_SHA256,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "ortools": ortools.__version__,
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "load_average_at_start": [round(value, 2) for value in os.getloadavg()] if hasattr(os, "getloadavg") else None,
    }


def new_record(stage: str) -> dict[str, Any]:
    return {"schema_version": 1, "experiment_id": "EXP-003", "stage": stage, "provenance": provenance()}


def finish(record: dict[str, Any], started: float, records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    record["wall_time_s"] = time.perf_counter() - started
    record["load_average_at_end"] = [round(value, 2) for value in os.getloadavg()] if hasattr(os, "getloadavg") else None
    if records is not None:
        record["records"] = records
    return record


def run_jobs(function: Any, jobs: list[Any], workers: int) -> Iterator[Any]:
    """Results in job order. Extra workers share this process's cached tables where the system can fork."""
    if workers == 1:
        yield from map(function, jobs)
        return
    method = "fork" if "fork" in multiprocessing.get_all_start_methods() else None
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context(method)) as pool:
        yield from pool.map(function, jobs)


def rounded(values: Any) -> list[float]:
    return [base.short(value) for value in values]


def count_searches(instance: Instance, seed: list[int], rule: str, tabu: list[dict[str, Any]]) -> list[list[int]]:
    """Counts of every seeded search: local search first, then each tabu setting, all from the same starts."""
    neighbours = search.Neighbours(instance.n)
    values = problem.assignment_costs(instance, neighbours.states).tolist()
    optimum, size = min(values), len(values)

    def starts(number: int) -> Any:
        return search.random_starts(np.random.default_rng([*seed, number]), size)

    numbers = range(search.SEARCHES)
    counts = [[search.local_search_scored(values, optimum, neighbours, starts(k), rule) for k in numbers]]
    return counts + [[search.tabu_scored(values, optimum, neighbours, starts(k), s) for k in numbers] for s in tabu]


def with_cpu_time(function: Any, *arguments: Any, **options: Any) -> tuple[Any, float]:
    """Result and CPU seconds over all threads, which other jobs on the machine inflate far less than wall time."""
    started = time.process_time()
    result = function(*arguments, **options)
    return result, base.short(time.process_time() - started)


def exact_solutions(instance: Instance, settings: dict[str, Any]) -> dict[str, Any]:
    exact = {}
    for name, solve, options in (
        ("enumeration", problem.solve_enumeration, {}),
        ("cpsat", problem.solve_cpsat, settings["cpsat"]),
        ("highs", problem.solve_highs, settings["highs"]),
    ):
        solution, cpu_s = with_cpu_time(solve, instance, **options)
        exact[name] = {**solution, "cpu_s": cpu_s}
    for name, solution in exact.items():
        if solution["proven"] and solution["objective"] != exact["enumeration"]["objective"]:
            raise AssertionError(f"{name} disagrees with enumeration on {instance.instance_id}")
    return exact


def warm_up(n: int) -> None:
    """Build shared tables and start the solver libraries on a throwaway instance, outside the timings."""
    row = problem.generate_rows(7, (n,), 1, "warm-up")[0]
    instance, settings = problem.make_instance(row["id"], n, row["linear"], row["pair_weights"]), classical_settings(4)
    problem.solve_cpsat(instance, **settings["cpsat"], time_limit_s=1.0)
    problem.solve_highs(instance, **settings["highs"], time_limit_s=1.0)
    Ansatz(instance, "swap").probabilities(np.zeros(2))


# --- Stage 1: tabu tuning on EXP-002 tuning instances only --------------------------------------


def tabu_grid() -> list[dict[str, Any]]:
    return [
        {"tenure": tenure, "patience": patience, "rule": rule}
        for tenure in TABU_TENURES
        for patience in TABU_PATIENCE
        for rule in TABU_RULES
    ]


def tuning_budgets(job: tuple[int, int]) -> list[int]:
    n, index = job
    instance = problem.load_tuning()[n][index]
    counts = count_searches(instance, [problem.TUNING_SEED, 3, n, index], classical_settings(n)["rule"], tabu_grid())
    return [search.budget_99(row) for row in counts]


def tune(workers: int) -> dict[str, Any]:
    """Choose one tabu setting for every size: the lowest mean log of the median budget over n = 4 to 8."""
    started, record = time.perf_counter(), new_record("tuning")
    jobs = [(n, index) for n in problem.SIZES for index in range(problem.TUNING_PER_SIZE)]
    budgets = dict(zip(jobs, run_jobs(tuning_budgets, jobs, workers)))
    medians = np.array(
        [np.median([budgets[n, index] for index in range(problem.TUNING_PER_SIZE)], axis=0) for n in problem.SIZES]
    )
    scores = np.log(medians).mean(axis=0)
    keys = [str(n) for n in problem.SIZES]
    rows = [
        {**setting, "median_candidates": dict(zip(keys, medians[:, place].tolist())), "score": float(scores[place])}
        for place, setting in enumerate(tabu_grid(), 1)
    ]
    record["local_search"] = {"median_candidates": dict(zip(keys, medians[:, 0].tolist())), "score": float(scores[0])}
    record["tabu"] = {"chosen": tabu_grid()[int(np.argmin(scores[1:]))], "grid": rows}
    record["angles"] = frozen_angles()
    return finish(record, started)


def load_tuning(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    tuning = json.loads(raw)
    if tuning["angles"] != frozen_angles():
        raise ValueError("the recorded angles do not follow from the EXP-002 tuning record")
    return tuning, sha256_bytes(raw)


def evaluation_budgets(job: tuple[int, int, dict[str, Any]]) -> dict[str, dict[str, float]]:
    n, index, tabu = job
    instance = load_evaluation((n,))[n][index]
    counts = count_searches(instance, [EVALUATION_SEED, 3, n, index], classical_settings(n)["rule"], [tabu])
    return {
        method: {"candidates_to_99": search.budget_99(row), "mean": statistics.fmean(row), "max": max(row)}
        for method, row in zip(METHODS, counts, strict=True)
    }


# --- Stage 2: Part A, extrapolated angles without noise -----------------------------------------


def run_extrapolated(instance: Instance, index: int, angles: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Exact probabilities and sampled shots of all configurations; times include building the cost table."""
    started = time.perf_counter()
    prepared, setup_cpu_s = with_cpu_time(Ansatz, instance, "swap")
    setup_s = time.perf_counter() - started
    uniform = np.full(len(prepared.costs), 1.0 / len(prepared.costs))

    def samples(probabilities: np.ndarray, place: int) -> dict[str, list[Any]]:
        seeds = ([EVALUATION_SEED, 1, instance.n, index, place, run] for run in range(base.RUNS))
        return base.columns([base.sample(prepared, probabilities, np.random.default_rng(seed)) for seed in seeds])

    quantum = {}
    for place, (name, by_size) in enumerate(angles.items(), 1):
        params = np.array(by_size[str(instance.n)])
        started = time.perf_counter()
        probabilities, cpu_s = with_cpu_time(prepared.probabilities, params)
        elapsed = time.perf_counter() - started
        quantum[name] = {
            "p_optimum": base.short(probabilities[prepared.optimal].sum()),
            "cx_layers": two_qubit_gates(instance, "swap", len(params) // 2),
            "time_s": base.short(setup_s + elapsed),
            "cpu_s": base.short(setup_cpu_s + cpu_s),
            "runs": samples(probabilities, place),
        }
    return {
        "optimum": prepared.optimum,
        "optimal_assignments": int(prepared.optimal.sum()),
        "random": {"p_optimum": float(prepared.optimal.mean()), "runs": samples(uniform, 0)},
        "quantum": quantum,
    }


def part_a(tuning_path: Path = TUNING_PATH, workers: int = 1) -> dict[str, Any]:
    started, record = time.perf_counter(), new_record("part-a")
    tuning, record["tuning_sha256"] = load_tuning(tuning_path)
    suites, budgets, records = load_evaluation(PART_A_SIZES), {}, []
    for n in PART_A_SIZES:  # before any solver starts threads in this process, because the workers are forked
        search.Neighbours(n)  # build the shared tables first
        jobs = [(n, index, tuning["tabu"]["chosen"]) for index in range(len(suites[n]))]
        budgets[n] = list(run_jobs(evaluation_budgets, jobs, workers))
        print(f"n={n}: classical searches done at {time.perf_counter() - started:.0f} s", flush=True)
    for n in PART_A_SIZES:
        warm_up(n)
        for index, instance in enumerate(suites[n]):
            entry = {"id": instance.instance_id, "n": n, **run_extrapolated(instance, index, tuning["angles"])}
            entry["exact"] = exact_solutions(instance, classical_settings(n))
            entry["search"] = budgets[n][index]
            if entry["exact"]["enumeration"]["objective"] != entry["optimum"]:
                raise AssertionError(f"{instance.instance_id}: inconsistent optimum")
            records.append(entry)
            print(f"{instance.instance_id} done at {time.perf_counter() - started:.0f} s", flush=True)
    return finish(record, started, records)


# --- Stage 3: Part B, gate-level noise ----------------------------------------------------------


def noisy_cells(job: tuple[int, int, int, str, list[float]]) -> dict[str, Any]:
    """One instance and configuration at every CX error rate, with ideal and with noisy state preparation.

    At n = 3 the reported numbers are exact and the trajectories are a cross-check. At n = 4 the
    trajectories are the result. Each quantity is given for every readout error, in order.
    """
    n, index, place, _, angles = job
    instance, params = load_evaluation((n,))[n][index], np.array(angles)
    compact, size = Ansatz(instance, "swap"), 1 << (n * n)
    valid = (compact.states + n * np.arange(n)).astype(np.int64)
    outcomes = (1 << valid).sum(axis=1)
    optimal, feasible, costs = np.zeros(size), np.zeros(size), np.full(size, np.iinfo(np.int64).max)
    optimal[outcomes[compact.optimal]], feasible[outcomes], costs[outcomes] = 1.0, 1.0, compact.costs
    weights = np.array([noise.flip_readout(row, error) for row in (optimal, feasible) for error in READOUT_ERRORS])
    uniform = (outcomes, np.full(len(outcomes), 1.0 / math.sqrt(len(outcomes)), dtype=complex))
    empty = (np.zeros(1, dtype=np.int64), np.ones(1, dtype=complex))
    split = len(READOUT_ERRORS)

    result: dict[str, Any] = {"cells": []}
    for prepare in (False, True):
        blocks = circuit.qaoa_blocks(instance, params, prepare)
        simulator = noise.Trajectories(blocks, empty if prepare else uniform, weights)
        for rate, error in enumerate(CX_ERRORS):
            started = time.perf_counter()
            if error:
                seed = [EVALUATION_SEED, 2, n, index, place, int(prepare), rate]
                mean, spread, distribution = simulator.run(error, TRAJECTORIES, np.random.default_rng(seed))
            else:
                drawn, probabilities, mean = simulator.ideal
                spread, distribution = np.zeros(len(mean)), np.bincount(drawn, probabilities, minlength=size)
            cell = {"prepare": prepare, "cx_error": error}
            sampled = {
                "p_optimum": rounded(mean[:split]),
                "p_feasible": rounded(mean[split:]),
                "se_optimum": rounded(spread[:split]),
                "se_feasible": rounded(spread[split:]),
            }
            if n == 3:
                started = time.perf_counter()
                stages = [(blocks, error)] if prepare else [(circuit.preparation_blocks(n), 0.0), (blocks, error)]
                distribution = noise.exact_distribution(n * n + 1, stages)
                exact = weights @ distribution
                cell |= {"p_optimum": rounded(exact[:split]), "p_feasible": rounded(exact[split:])}
                cell["trajectories"] = sampled
            else:
                cell |= sampled
            cell["time_s"] = base.short(time.perf_counter() - started)
            result["cells"].append(cell)
            if prepare and error == PRIMARY_CX_ERROR:
                observed = np.cumsum(noise.flip_readout(np.maximum(distribution, 0.0), PRIMARY_READOUT_ERROR))
                runs = []
                for run in range(base.RUNS):
                    rng = np.random.default_rng([EVALUATION_SEED, 1, n, index, place, run])
                    shots = np.searchsorted(observed / observed[-1], rng.random(base.SHOTS), side="right")
                    best = int(costs[shots].min())
                    hits = int(feasible[shots].sum())
                    runs.append({"feasible_shots": hits, "objective": best if hits else None})
                result["runs"] = base.columns(runs)
    result["cx_layers"] = two_qubit_gates(instance, "swap", len(params) // 2)
    return result


def part_b(tuning_path: Path = TUNING_PATH, workers: int = 1) -> dict[str, Any]:
    started, record = time.perf_counter(), new_record("part-b")
    tuning, record["tuning_sha256"] = load_tuning(tuning_path)
    suites = load_evaluation(PART_B_SIZES)
    places = [(n, index) for n, rows in suites.items() for index in range(len(rows))]
    jobs = [
        (n, index, place, name, by_size[str(n)])
        for n, index in places
        for place, (name, by_size) in enumerate(tuning["angles"].items(), 1)
    ]
    searches = [(*key, tuning["tabu"]["chosen"]) for key in places]
    budgets = dict(zip(places, run_jobs(evaluation_budgets, searches, workers)))
    print(f"classical searches done at {time.perf_counter() - started:.0f} s", flush=True)
    noisy = {}
    for job, result in zip(jobs, run_jobs(noisy_cells, jobs, workers)):
        noisy[job[:2] + (job[3],)] = result
        print(f"n={job[0]} instance {job[1] + 1} {job[3]} done at {time.perf_counter() - started:.0f} s", flush=True)
    records = []
    for n, rows in suites.items():
        warm_up(n)
        for index, instance in enumerate(rows):
            exact = exact_solutions(instance, classical_settings(n))
            records.append(
                {
                    "id": instance.instance_id,
                    "n": n,
                    "optimum": exact["enumeration"]["objective"],
                    "exact": exact,
                    "search": budgets[n, index],
                    "quantum": {name: noisy[n, index, name] for name in tuning["angles"]},
                }
            )
    return finish(record, started, records)


# --- Stage 4: scoring ---------------------------------------------------------------------------


def ratios(p_optimum: list[float], depth: int, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Stricter ratio to each classical search: (depth + 1) * shots over distinct scored assignments."""
    summary = {}
    for method in METHODS:
        budgets = [row["search"][method]["candidates_to_99"] for row in rows]
        values = [(depth + 1) * candidates_to_99(p) / budget for p, budget in zip(p_optimum, budgets, strict=True)]
        summary[method] = {
            "median": statistics.median(values),
            "interval_95": base.median_interval(values),
            "instances_within": sum(value <= base.MAX_CANDIDATE_RATIO for value in values),
        }
    return summary


def within(ratio: dict[str, dict[str, Any]], method: str) -> bool:
    return ratio[method]["median"] <= base.MAX_CANDIDATE_RATIO


def classical_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"instances": len(rows)}
    for name in ("enumeration", "cpsat", "highs"):
        times = [row["exact"][name]["time_s"] for row in rows]
        summary[name] = {
            "median_time_s": statistics.median(times),
            "max_time_s": max(times),
            "median_cpu_s": statistics.median(row["exact"][name]["cpu_s"] for row in rows),
            "proven_optimal": sum(row["exact"][name]["proven"] for row in rows),
        }
    for method in METHODS:
        summary[method] = statistics.median(row["search"][method]["candidates_to_99"] for row in rows)
    return summary


def secondary(
    rows: list[dict[str, Any]], cells: list[dict[str, Any]], times: list[float], classical: dict[str, Any]
) -> dict[str, Any]:
    """The four thresholds carried over from EXP-001 and EXP-002, for one configuration and size."""
    entry = base.sampling_summary(rows, [cell["runs"] for cell in cells], [0] * len(rows))
    entry["median_time_s"] = statistics.median(times)
    limit = max(min(classical[name]["median_time_s"] for name in ("cpsat", "highs")), base.MAX_TIME_FLOOR_S)
    complete = entry["instances_with_valid_result"] == len(rows)
    entry["thresholds"] = {
        "task_quality": complete and entry["mean_best_gap_pct"] <= base.MAX_MEAN_GAP_PCT,
        "wall_clock": entry["median_time_s"] <= limit,
        "cost": True,  # local CPU only
        "reliability": entry["seed_std_pp"] is not None and entry["seed_std_pp"] <= base.MAX_SEED_STD_PP,
    }
    return entry


def loss_exponent(kept: float, cx_error: float, gates: int) -> float:
    """How much of the EXP-002 check 5 loss is seen: 1 if every CX error wastes the shot, 0 if none does."""
    return math.log(kept) / (gates * math.log1p(-cx_error))


def summarize_noise(name: str, n: int, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Feasibility, ratios and measured loss at every noise setting for one configuration and size."""
    depth, table = int(name[-1]), []
    cells = [row["quantum"][name] for row in rows]
    for place, first in enumerate(cells[0]["cells"]):
        column = [cell["cells"][place] for cell in cells]
        if any((item["prepare"], item["cx_error"]) != (first["prepare"], first["cx_error"]) for item in column):
            raise ValueError("noise settings are not in the same order for every instance")
        extra = circuit.preparation_cx(n) if first["prepare"] else 0
        gates = [cell["cx_layers"] + extra for cell in cells]
        ideal = [cell["cells"][place - place % len(CX_ERRORS)]["p_optimum"][0] for cell in cells]
        for slot, readout in enumerate(READOUT_ERRORS):
            p_optimum = [item["p_optimum"][slot] for item in column]
            entry = {
                "prepare": first["prepare"],
                "cx_error": first["cx_error"],
                "readout_error": readout,
                "median_cx": statistics.median(gates),
                "feasible_rate": statistics.fmean(item["p_feasible"][slot] for item in column),
                "median_p_optimum": statistics.median(p_optimum),
                "ratio": ratios(p_optimum, depth, rows),
            }
            if first["cx_error"]:
                kept = [p / q for p, q in zip(p_optimum, ideal, strict=True)]
                valid = [item["p_feasible"][slot] for item in column]
                entry["check_5_survival"] = statistics.median((1 - first["cx_error"]) ** count for count in gates)
                entry["optimum_kept"] = statistics.median(kept)
                if not readout:
                    for key, values in (("optimum_loss_exponent", kept), ("feasible_loss_exponent", valid)):
                        entry[key] = statistics.median(
                            loss_exponent(value, first["cx_error"], count) for value, count in zip(values, gates)
                        )
            table.append(entry)
    return table


def pick(table: list[dict[str, Any]], prepare: bool, cx_error: float, readout: float) -> dict[str, Any]:
    wanted = (prepare, cx_error, readout)
    return next(row for row in table if (row["prepare"], row["cx_error"], row["readout_error"]) == wanted)


def project_noise(name: str, rows: list[dict[str, Any]], exponent: float) -> list[dict[str, Any]]:
    """Part A ratios if noise removed success as measured at n = 4, scaled by CX and qubit count."""
    depth, n, table = int(name[-1]), rows[0]["n"], []
    for cx_error in CX_ERRORS[1:]:
        noisy = []
        for row in rows:
            cell = row["quantum"][name]
            gates = cell["cx_layers"] + circuit.preparation_cx(n)
            kept = (1 - cx_error) ** (exponent * gates) * (1 - PRIMARY_READOUT_ERROR) ** (n * n)
            noisy.append(cell["p_optimum"] * kept)
        ratio = ratios(noisy, depth, rows)
        table.append({"cx_error": cx_error, **{method: ratio[method]["median"] for method in METHODS}})
    return table


def cross_check(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Trajectory estimates minus exact density-matrix values at n = 3, in standard errors."""
    scores = [
        (cell["trajectories"][key][0] - cell[key][0]) / cell["trajectories"][spread][0]
        for row in records
        if row["n"] == 3
        for entry in row["quantum"].values()
        for cell in entry["cells"]
        if cell["cx_error"]
        for key, spread in (("p_optimum", "se_optimum"), ("p_feasible", "se_feasible"))
    ]
    return {
        "comparisons": len(scores),
        "mean": statistics.fmean(scores),  # far from zero only if one engine is biased
        "root_mean_square": math.sqrt(statistics.fmean(score**2 for score in scores)),
        "largest": max(map(abs, scores)),
    }


def summarize(records_a: list[dict[str, Any]], records_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Derive every reported number and threshold from the per-instance records alone."""
    rows = {n: [row for row in (*records_b, *records_a) if row["n"] == n] for n in (*PART_B_SIZES, *PART_A_SIZES)}
    summary: dict[str, Any] = {"classical": {str(n): classical_summary(group) for n, group in rows.items()}}
    summary["random"] = {
        str(n): {
            "median_candidates": statistics.median(candidates_to_99(row["random"]["p_optimum"]) for row in rows[n]),
            **base.sampling_summary(rows[n], [row["random"]["runs"] for row in rows[n]], [0] * len(rows[n])),
        }
        for n in PART_A_SIZES
    }
    summary["cross_check_n3"] = cross_check(records_b)
    summary["quantum"] = {}
    for name in records_a[0]["quantum"]:
        depth, entry = int(name[-1]), {"part_a": {}, "part_b": {}, "projection": {}}
        for n in PART_A_SIZES:
            cells = [row["quantum"][name] for row in rows[n]]
            p_optimum = [cell["p_optimum"] for cell in cells]
            entry["part_a"][str(n)] = {
                "median_p_optimum": statistics.median(p_optimum),
                "median_shots": statistics.median(map(candidates_to_99, p_optimum)),
                "median_cx": statistics.median(cell["cx_layers"] for cell in cells),
                "median_cpu_s": statistics.median(cell["cpu_s"] for cell in cells),
                "ratio": ratios(p_optimum, depth, rows[n]),
                **secondary(rows[n], cells, [cell["time_s"] for cell in cells], summary["classical"][str(n)]),
            }
        for n in PART_B_SIZES:
            cells = [row["quantum"][name] for row in rows[n]]
            times = [
                next(c["time_s"] for c in cell["cells"] if c["prepare"] and c["cx_error"] == PRIMARY_CX_ERROR)
                for cell in cells
            ]
            entry["part_b"][str(n)] = {
                "noise": summarize_noise(name, n, rows[n]),
                **secondary(rows[n], cells, times, summary["classical"][str(n)]),
            }
        measured = pick(entry["part_b"]["4"]["noise"], True, PRIMARY_CX_ERROR, 0.0)["optimum_loss_exponent"]
        entry["projection"] = {"exponent": measured}
        for n in PART_A_SIZES:
            entry["projection"][str(n)] = {
                "measured": project_noise(name, rows[n], measured),
                "check_5": project_noise(name, rows[n], 1.0),
            }
        primary = [
            pick(entry["part_b"][str(n)]["noise"], True, PRIMARY_CX_ERROR, PRIMARY_READOUT_ERROR) for n in PART_B_SIZES
        ]
        entry["conditions"] = {
            "part_a_local_search": all(within(cell["ratio"], "local_search") for cell in entry["part_a"].values()),
            "part_a_tabu": all(within(cell["ratio"], "tabu") for cell in entry["part_a"].values()),
            "part_b_feasible": all(cell["feasible_rate"] >= base.MIN_FEASIBLE_RATE for cell in primary),
            "part_b_ratio": all(within(cell["ratio"], method) for cell in primary for method in METHODS),
        }
        summary["quantum"][name] = entry
    return summary


def decide(summary: dict[str, Any]) -> str:
    """Preregistered rule 7: continue only if one configuration meets every primary condition."""
    passed = any(all(entry["conditions"].values()) for entry in summary["quantum"].values())
    return "continue research" if passed else "defer"


def score(part_a_path: Path = PART_A_PATH, part_b_path: Path = PART_B_PATH) -> dict[str, Any]:
    raw = {"part_a": part_a_path.read_bytes(), "part_b": part_b_path.read_bytes()}
    receipts = {name: json.loads(data) for name, data in raw.items()}
    if receipts["part_a"]["tuning_sha256"] != receipts["part_b"]["tuning_sha256"]:
        raise ValueError("the two parts were run with different tuning records")
    for name, sizes in (("part_a", PART_A_SIZES), ("part_b", PART_B_SIZES)):
        frozen = [instance.instance_id for suite in load_evaluation(sizes).values() for instance in suite]
        if [row["id"] for row in receipts[name]["records"]] != frozen:
            raise ValueError(f"{name} is partial: it must hold every frozen instance once, in order")
    record = new_record("score")
    record["inputs_sha256"] = {name: sha256_bytes(data) for name, data in raw.items()}
    record["summary"] = summarize(receipts["part_a"]["records"], receipts["part_b"]["records"])
    record["decision_rule_outcome"] = decide(record["summary"])
    return record


def print_score(record: dict[str, Any]) -> None:
    for name, entry in record["summary"]["quantum"].items():
        cells = "  ".join(
            f"n={n}: {cell['ratio']['local_search']['median']:.2f} local, {cell['ratio']['tabu']['median']:.2f} tabu"
            for n, cell in entry["part_a"].items()
        )
        met = ", ".join(key for key, passed in entry["conditions"].items() if passed) or "none"
        print(f"{name:18s} Part A ratios {cells}; primary conditions met: {met}")
    print(f"Decision rule outcome: {record['decision_rule_outcome']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("tune", "part-a", "part-b", "score"):
        stage = stages.add_parser(name)
        stage.add_argument("--out", type=Path, required=True, help="new JSON file (never overwritten)")
        if name != "score":
            stage.add_argument("--workers", type=int, default=1, help="processes for the untimed work")
        if name.startswith("part"):
            stage.add_argument("--tuning", type=Path, default=TUNING_PATH, help="tuning record to apply")
        if name == "score":
            stage.add_argument("--part-a", type=Path, default=PART_A_PATH)
            stage.add_argument("--part-b", type=Path, default=PART_B_PATH)
    arguments = parser.parse_args(argv)
    if arguments.out.exists():
        parser.error(f"refusing to overwrite {arguments.out}")
    if not arguments.out.parent.is_dir():
        parser.error(f"output directory does not exist: {arguments.out.parent}")

    if arguments.stage == "tune":
        record = tune(arguments.workers)
        print(f"Chosen tabu setting: {record['tabu']['chosen']}")
    elif arguments.stage == "part-a":
        record = part_a(arguments.tuning, arguments.workers)
    elif arguments.stage == "part-b":
        record = part_b(arguments.tuning, arguments.workers)
    else:
        record = score(arguments.part_a, arguments.part_b)
        print_score(record)
    print(f"{arguments.out} SHA-256: {base.write_new(arguments.out, base.render(record))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
