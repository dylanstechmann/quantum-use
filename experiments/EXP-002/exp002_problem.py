"""EXP-002 problem data, exact classical solvers, and classical sampling controls.

Costs are integers in thousandths of a cost unit, so every optimality check is exact.
An assignment is a tuple ``tasks`` where ``tasks[robot]`` is the task of that robot.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

EXP_DIR = Path(__file__).resolve().parent
INSTANCES_PATH = EXP_DIR / "instances.json"
INSTANCES_SHA256 = "863c9855b7f9f5dd5b206905ef5e5374efbce994be30b0561929b31dd26ab308"
EXP001_INSTANCES_PATH = EXP_DIR.parent / "EXP-001" / "instances.json"
EXP001_INSTANCES_SHA256 = "89db395551e33f689ecc1ec116bc121874fbb7882930ccc3952e18fea49b1146"

SIZES = (4, 5, 6, 7, 8)
EVALUATION_SEED = 20261228
TUNING_SEED = 20261229
EVALUATION_PER_SIZE = 20
TUNING_PER_SIZE = 10
COUPLING_DENSITY = 0.5
TIME_LIMIT_S = 60.0

CPSAT_CONFIGS = tuple(
    {"workers": workers, "linearization_level": level} for workers in (1, 8) for level in (1, 2)
)
HIGHS_CONFIGS = tuple({"formulation": name} for name in ("mccormick", "one-sided", "rlt1"))


@dataclass(frozen=True)
class Instance:
    instance_id: str
    linear: np.ndarray  # (n, n) cost of robot r doing task t
    pair: np.ndarray  # (n*n, n*n) symmetric; zero where two entries share a robot or a task

    @property
    def n(self) -> int:
        return len(self.linear)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=None)
def candidate_pairs(n: int) -> tuple[tuple[int, int], ...]:
    """Pairs of robot-task entries that can both be active in a one-to-one assignment."""
    return tuple(
        (a, b)
        for a, b in itertools.combinations(range(n * n), 2)
        if a // n != b // n and a % n != b % n
    )


def make_instance(instance_id: str, n: int, linear: Any, weights: Any) -> Instance:
    """Build an instance from row-major linear costs and weights in candidate_pairs order."""
    pairs = np.array(candidate_pairs(n))
    pair = np.zeros((n * n, n * n), dtype=np.int64)
    pair[pairs[:, 0], pairs[:, 1]] = weights
    return Instance(instance_id, np.array(linear, dtype=np.int64).reshape(n, n), pair + pair.T)


# --- Frozen data -----------------------------------------------------------------------------


def generate_rows(seed: int, sizes: tuple[int, ...], count: int, label: str) -> list[dict[str, Any]]:
    """Draw instances from the EXP-001 cost distribution, rounded to integer thousandths."""
    rows = []
    for n in sizes:
        rng = np.random.default_rng([seed, n])
        for index in range(count):
            linear = np.rint(1000 * rng.uniform(5.0, 15.0, size=n * n)).astype(int)
            weights = np.rint(1000 * rng.uniform(-2.0, 4.0, size=len(candidate_pairs(n)))).astype(int)
            weights[rng.random(len(weights)) >= COUPLING_DENSITY] = 0
            rows.append(
                {
                    "id": f"{label}-n{n}-{index + 1:02d}",
                    "n": n,
                    "linear": linear.tolist(),
                    "pair_weights": weights.tolist(),
                }
            )
    return rows


def frozen_instances_bytes() -> bytes:
    """Serialize the evaluation (n = 5..8) and tuning (n = 4..8) data, one instance per line."""
    sections = {
        "evaluation": generate_rows(EVALUATION_SEED, SIZES[1:], EVALUATION_PER_SIZE, "eval"),
        "tuning": generate_rows(TUNING_SEED, SIZES, TUNING_PER_SIZE, "tune"),
    }
    body = ",\n".join(
        f'"{name}": [\n' + ",\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n]"
        for name, rows in sections.items()
    )
    return f'{{"schema_version": 1, "experiment_id": "EXP-002", "cost_unit": 0.001,\n{body}}}\n'.encode()


def _read_frozen(path: Path, expected_sha256: str) -> dict[str, Any]:
    raw = path.read_bytes()
    if sha256_bytes(raw) != expected_sha256:
        raise ValueError(f"{path} does not match its frozen SHA-256")
    return json.loads(raw)


def load_tuning() -> dict[int, list[Instance]]:
    rows = _read_frozen(INSTANCES_PATH, INSTANCES_SHA256)["tuning"]
    return _group(make_instance(row["id"], row["n"], row["linear"], row["pair_weights"]) for row in rows)


def load_evaluation() -> dict[int, list[Instance]]:
    """Return the untouched EXP-001 suite at n = 4 and the new suites at n = 5..8."""
    instances = []
    for row in _read_frozen(EXP001_INSTANCES_PATH, EXP001_INSTANCES_SHA256)["instances"]:
        n = row["num_robots"]
        weights = dict.fromkeys(candidate_pairs(n), 0)
        for a, b, weight in row["pairwise_couplings"]:
            weights[(a, b)] = round(1000 * weight)
        linear = [round(1000 * cost) for cost in row["linear_costs"]]
        instances.append(make_instance(f"exp001-{row['instance_id']}", n, linear, list(weights.values())))
    for row in _read_frozen(INSTANCES_PATH, INSTANCES_SHA256)["evaluation"]:
        instances.append(make_instance(row["id"], row["n"], row["linear"], row["pair_weights"]))
    return _group(instances)


def _group(instances: Any) -> dict[int, list[Instance]]:
    grouped: dict[int, list[Instance]] = {}
    for instance in instances:
        grouped.setdefault(instance.n, []).append(instance)
    return grouped


# --- Direct enumeration ----------------------------------------------------------------------


@lru_cache(maxsize=None)
def permutation_states(n: int) -> np.ndarray:
    """All n! one-to-one assignments in lexicographic order, shape (n!, n)."""
    return np.array(list(itertools.permutations(range(n))), dtype=np.int64)


def assignment_costs(instance: Instance, states: np.ndarray) -> np.ndarray:
    """Exact integer objective for every row of ``states``."""
    entries = states + instance.n * np.arange(instance.n)
    total = instance.linear.ravel()[entries].sum(axis=1)
    for r, s in itertools.combinations(range(instance.n), 2):
        total += instance.pair[entries[:, r], entries[:, s]]
    return total


def objective(instance: Instance, tasks: Any) -> int:
    """Direct, loop-based objective used to check every solver independently."""
    entries = [robot * instance.n + int(task) for robot, task in enumerate(tasks)]
    linear = sum(int(instance.linear[robot, int(task)]) for robot, task in enumerate(tasks))
    return linear + sum(int(instance.pair[a, b]) for a, b in itertools.combinations(entries, 2))


def solve_enumeration(instance: Instance) -> dict[str, Any]:
    states = permutation_states(instance.n)
    start = time.perf_counter()
    best = int(np.argmin(assignment_costs(instance, states)))
    elapsed = time.perf_counter() - start
    return _solution(instance, states[best], True, elapsed, assignment_costs(instance, states[[best]])[0])


def _solution(instance: Instance, tasks: Any, proven: bool, elapsed: float, claimed: float) -> dict[str, Any]:
    """Check a solver's assignment, and its claimed optimum, against the direct objective."""
    tasks = [int(task) for task in tasks]
    if sorted(tasks) != list(range(instance.n)):
        raise RuntimeError(f"{instance.instance_id}: solver returned an invalid assignment {tasks}")
    value = objective(instance, tasks)
    if proven and abs(claimed - value) > 0.5:  # costs are integers, so this is a modelling error
        raise RuntimeError(f"{instance.instance_id}: solver claimed {claimed} for an assignment costing {value}")
    return {"tasks": tasks, "objective": value, "proven": proven, "time_s": elapsed}


# --- Exact solvers ---------------------------------------------------------------------------


def solve_cpsat(
    instance: Instance, workers: int = 1, linearization_level: int = 1, time_limit_s: float = TIME_LIMIT_S
) -> dict[str, Any]:
    """OR-Tools CP-SAT; each product literal is constrained only in the direction the objective needs."""
    start = time.perf_counter()
    n = instance.n
    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x{a}") for a in range(n * n)]
    for i in range(n):
        model.add_exactly_one(x[i * n + t] for t in range(n))
        model.add_exactly_one(x[r * n + i] for r in range(n))
    literals, weights = list(x), [int(c) for c in instance.linear.ravel()]
    for a, b in candidate_pairs(n):
        weight = int(instance.pair[a, b])
        if not weight:
            continue
        product = model.new_bool_var("")
        if weight > 0:
            model.add_bool_or(~x[a], ~x[b], product)
        else:
            model.add_implication(product, x[a])
            model.add_implication(product, x[b])
        literals.append(product)
        weights.append(weight)
    model.minimize(cp_model.LinearExpr.weighted_sum(literals, weights))

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = workers
    solver.parameters.linearization_level = linearization_level
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.random_seed = 1
    status = solver.solve(model)
    elapsed = time.perf_counter() - start
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"tasks": None, "objective": None, "proven": False, "time_s": elapsed}
    tasks = [next(t for t in range(n) if solver.boolean_value(x[r * n + t])) for r in range(n)]
    return _solution(instance, tasks, status == cp_model.OPTIMAL, elapsed, solver.objective_value)


def solve_highs(
    instance: Instance, formulation: str = "mccormick", time_limit_s: float = TIME_LIMIT_S
) -> dict[str, Any]:
    """SciPy HiGHS on one of three linearizations of the products ``y = x_a * x_b``.

    ``mccormick`` is the EXP-001 model. ``one-sided`` keeps only the inequalities that the
    sign of the weight makes necessary. ``rlt1`` ties every product to its row and column
    sums (Adams-Johnson level-1 reformulation), which is larger but has a tighter relaxation.
    """
    start = time.perf_counter()
    n = instance.n
    pairs = np.array(candidate_pairs(n))
    weights = instance.pair[pairs[:, 0], pairs[:, 1]]
    if formulation != "rlt1":
        pairs, weights = pairs[weights != 0], weights[weights != 0]
    y = n * n + np.arange(len(pairs))
    a, b = pairs[:, 0], pairs[:, 1]

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    lower: list[np.ndarray] = []
    upper: list[np.ndarray] = []

    def add(columns: list[np.ndarray], coefficients: list[float], low: float, high: float) -> None:
        """Append one constraint per position of the equally long column arrays."""
        first, count = sum(map(len, lower)), len(columns[0])
        for column, coefficient in zip(columns, coefficients):
            rows.append(first + np.arange(count))
            cols.append(column)
            vals.append(np.full(count, coefficient))
        lower.append(np.full(count, low))
        upper.append(np.full(count, high))

    grid = np.arange(n * n).reshape(n, n)
    add([grid[:, t] for t in range(n)], [1.0] * n, 1.0, 1.0)
    add([grid[r, :] for r in range(n)], [1.0] * n, 1.0, 1.0)
    if formulation == "rlt1":
        products: dict[tuple[str, int, int], list[int]] = {}
        for column, (first, second) in zip(y, pairs):
            for own, other in ((first, second), (second, first)):
                products.setdefault(("robot", own, other // n), []).append(column)
                products.setdefault(("task", own, other % n), []).append(column)
        members = np.array(list(products.values()))
        owners = np.array([own for _, own, _ in products])
        add([*members.T, owners], [1.0] * members.shape[1] + [-1.0], 0.0, 0.0)
    elif formulation in ("mccormick", "one-sided"):
        need_low = np.ones(len(pairs), bool) if formulation == "mccormick" else weights > 0
        need_high = np.ones(len(pairs), bool) if formulation == "mccormick" else weights < 0
        add([a[need_low], b[need_low], y[need_low]], [1.0, 1.0, -1.0], -np.inf, 1.0)
        add([y[need_high], a[need_high]], [1.0, -1.0], -np.inf, 0.0)
        add([y[need_high], b[need_high]], [1.0, -1.0], -np.inf, 0.0)
    else:
        raise ValueError(f"Unknown formulation: {formulation}")

    size = n * n + len(pairs)
    low, high = np.concatenate(lower), np.concatenate(upper)
    matrix = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(low), size)
    ).tocsr()
    integrality = np.zeros(size)
    integrality[: n * n] = 1
    result = milp(
        c=np.concatenate([instance.linear.ravel(), weights]).astype(float),
        integrality=integrality,
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(matrix, low, high),
        options={"time_limit": time_limit_s, "mip_rel_gap": 0.0},
    )
    elapsed = time.perf_counter() - start
    if result.x is None:
        return {"tasks": None, "objective": None, "proven": False, "time_s": elapsed}
    tasks = np.argmax(result.x[: n * n].reshape(n, n), axis=1)
    return _solution(instance, tasks, result.status == 0, elapsed, result.fun)


# --- Classical sampling controls -------------------------------------------------------------


def candidates_to_99(success_probability: float, cost_per_try: float = 1.0) -> float:
    """Expected candidates scored to see an optimum with 99% probability (time-to-solution form)."""
    if success_probability <= 0.0:
        return math.inf
    if success_probability >= 0.99:
        return cost_per_try
    return cost_per_try * math.log(0.01) / math.log1p(-success_probability)


@lru_cache(maxsize=None)
def round_robin(n: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """All index pairs, grouped into rounds of disjoint pairs (circle method)."""
    players: list[int | None] = list(range(n)) + ([None] if n % 2 else [])
    rounds = []
    for _ in range(len(players) - 1):
        matches = [(players[i], players[-1 - i]) for i in range(len(players) // 2)]
        rounds.append(tuple((min(m), max(m)) for m in matches if None not in m))
        players.insert(1, players.pop())
    return tuple(rounds)


@lru_cache(maxsize=None)
def swap_table(n: int) -> np.ndarray:
    """Entry [k, s] is the index of permutation s after pair k of robots exchange tasks."""
    states = permutation_states(n)
    place = n ** np.arange(n - 1, -1, -1)
    codes = states @ place
    table = []
    for i, j in itertools.chain.from_iterable(round_robin(n)):
        swapped = states.copy()
        swapped[:, [i, j]] = states[:, [j, i]]
        table.append(np.searchsorted(codes, swapped @ place))
    return np.array(table)


def local_search(costs: np.ndarray, n: int, rule: str) -> dict[str, float]:
    """Exact success rate and mean cost of swap descent over every possible starting assignment.

    ``best`` scores all swaps and takes the best one; ``first`` takes the first improving swap.
    Each scored assignment counts once, including the start and the final failed scan.
    """
    table = swap_table(n)
    neighbours = costs[table]
    states = np.arange(len(costs))
    if rule == "best":
        choice = np.argmin(neighbours, axis=0)
        scored = np.full(len(costs), len(table))
    elif rule == "first":
        choice = np.argmax(neighbours < costs, axis=0)
        scored = choice + 1
    else:
        raise ValueError(f"Unknown rule: {rule}")
    improves = neighbours[choice, states] < costs
    scored = np.where(improves, scored, len(table))
    following = np.where(improves, table[choice, states], states)

    current, total = states.copy(), np.ones(len(costs))
    active = np.ones(len(costs), bool)
    while active.any():
        total[active] += scored[current[active]]
        active &= improves[current]
        current = following[current]
    success = float(np.mean(costs[current] == costs.min()))
    mean_scored = float(total.mean())
    return {
        "success": success,
        "mean_scored": mean_scored,
        "candidates_to_99": candidates_to_99(success, mean_scored),
    }
