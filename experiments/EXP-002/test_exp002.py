#!/usr/bin/env python3
"""Tests for EXP-002: circuit fidelity, exact solvers, classical controls, scoring, and frozen data."""

from __future__ import annotations

import io
import itertools
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(EXP_DIR), str(EXP_DIR.parent / "EXP-001")]

import run_exp002 as run  # noqa: E402  (sets the BLAS thread count before NumPy loads)

import numpy as np  # noqa: E402

import exp002_ansatz as ansatz  # noqa: E402
import exp002_problem as problem  # noqa: E402
import robustness  # noqa: E402
import run_exp001 as exp001  # noqa: E402


def small_instance(n: int, seed: int = 5) -> problem.Instance:
    row = problem.generate_rows(seed, (n,), 1, "test")[0]
    return problem.make_instance(row["id"], n, row["linear"], row["pair_weights"])


class Circuit:
    """Plain full-space statevector; qubit q is bit q of the basis index."""

    def __init__(self, qubits: int):
        self.index = np.arange(1 << qubits)
        self.state = np.zeros(1 << qubits, dtype=complex)
        self.fredkins = self.xy_gates = 0

    def bit(self, qubit: int) -> np.ndarray:
        return (self.index >> qubit) & 1

    def diagonal(self, phases: np.ndarray) -> None:
        self.state = self.state * np.exp(1j * phases)

    def hadamard(self, qubit: int) -> None:
        sign = 1 - 2 * self.bit(qubit)
        self.state = (sign * self.state + self.state[self.index ^ (1 << qubit)]) / math.sqrt(2)

    def fredkin(self, control: int, a: int, b: int) -> None:
        exchange = (self.bit(control) == 1) & (self.bit(a) != self.bit(b))
        self.state = self.state[np.where(exchange, self.index ^ (1 << a) ^ (1 << b), self.index)]
        self.fredkins += 1

    def xy(self, a: int, b: int, beta: float) -> None:
        """exp(+i * beta * (XX + YY) / 2) on two qubits."""
        differ = self.bit(a) != self.bit(b)
        partner = self.state[self.index ^ (1 << a) ^ (1 << b)]
        self.state = np.where(differ, math.cos(beta) * self.state + 1j * math.sin(beta) * partner, self.state)
        self.xy_gates += 1


def bit_costs(circuit: Circuit, instance: problem.Instance, penalty: int) -> np.ndarray:
    """Objective plus task penalty from the qubit values alone, for every basis state."""
    n = instance.n
    bits = [circuit.bit(q) for q in range(n * n)]
    cost = sum(int(instance.linear.ravel()[q]) * bits[q] for q in range(n * n))
    cost = cost + sum(int(instance.pair[a, b]) * bits[a] * bits[b] for a, b in problem.candidate_pairs(n))
    return cost + penalty * sum((sum(bits[r * n + t] for r in range(n)) - 1) ** 2 for t in range(n))


def basis_index(n: int, tasks) -> int:
    return sum(1 << (robot * n + int(task)) for robot, task in enumerate(tasks))


class CircuitTests(unittest.TestCase):
    """The stored amplitudes must equal those of the gate-by-gate circuit on all n*n qubits."""

    n = 3
    params = np.array([0.7, 1.3, 1.1, 0.4])  # two cost angles, then two mixer angles

    def assert_matches(self, circuit: Circuit, compact: ansatz.Ansatz) -> None:
        full = np.abs(circuit.state) ** 2
        places = [basis_index(self.n, tasks) for tasks in compact.states]
        np.testing.assert_allclose(full[places], compact.probabilities(self.params), atol=1e-12)
        self.assertAlmostEqual(float(full[places].sum()), 1.0, places=12)  # no leakage, clean ancilla

    def test_swap_mixer_matches_ancilla_and_fredkin_circuit(self):
        n, instance = self.n, small_instance(self.n)
        compact = ansatz.Ansatz(instance, "swap")
        ancilla, circuit = n * n, Circuit(n * n + 1)
        circuit.state[[basis_index(n, tasks) for tasks in compact.states]] = 1 / math.sqrt(math.factorial(n))
        scaled = bit_costs(circuit, instance, 0) / ansatz.cost_scale(instance)
        for gamma, mixer_angle in zip(self.params[:2], self.params[2:]):
            circuit.diagonal(-gamma * scaled)
            for i, j in itertools.chain.from_iterable(problem.round_robin(n)):
                for part in ("compute", "rotate", "uncompute"):
                    if part == "rotate":  # the ancilla holds the eigenvalue of the register swap
                        circuit.diagonal(mixer_angle / n * (1 - 2 * circuit.bit(ancilla)))
                        continue
                    circuit.hadamard(ancilla)
                    for task in range(n):
                        circuit.fredkin(ancilla, i * n + task, j * n + task)
                    circuit.hadamard(ancilla)
        self.assert_matches(circuit, compact)
        products = np.count_nonzero(np.triu(instance.pair))
        counted = 2 * ansatz.CX_PER_ZZ * products + ansatz.CX_PER_FREDKIN * circuit.fredkins
        self.assertEqual(ansatz.two_qubit_gates(instance, "swap", 2), counted)

    def test_xy_mixer_matches_two_qubit_gate_circuit(self):
        n, penalty, instance = self.n, 10_000, small_instance(self.n)
        compact = ansatz.Ansatz(instance, "xy", penalty)
        circuit = Circuit(n * n)
        circuit.state[[basis_index(n, tasks) for tasks in compact.states]] = n ** (-n / 2)  # one W state per robot
        scaled = bit_costs(circuit, instance, penalty) / ansatz.cost_scale(instance)
        for gamma, mixer_angle in zip(self.params[:2], self.params[2:]):
            circuit.diagonal(-gamma * scaled)
            for robot in range(n):
                for i, j in itertools.chain.from_iterable(problem.round_robin(n)):
                    circuit.xy(robot * n + i, robot * n + j, mixer_angle / n)
        self.assert_matches(circuit, compact)
        products = np.count_nonzero(np.triu(instance.pair)) + n * n * (n - 1) // 2
        counted = 2 * ansatz.CX_PER_ZZ * products + ansatz.CX_PER_XY * circuit.xy_gates
        self.assertEqual(ansatz.two_qubit_gates(instance, "xy", 2), counted)

    def test_zero_angles_reproduce_uniform_sampling(self):
        for mixer, states in (("swap", 24), ("xy", 256)):
            compact = ansatz.Ansatz(small_instance(4), mixer, 10_000)
            np.testing.assert_allclose(compact.probabilities(np.zeros(4)), np.full(states, 1 / states))
            self.assertEqual(int(compact.feasible.sum()), 24)

    def test_round_robin_covers_every_pair_once_in_disjoint_rounds(self):
        for n in problem.SIZES:
            rounds = problem.round_robin(n)
            pairs = list(itertools.chain.from_iterable(rounds))
            self.assertEqual(sorted(pairs), list(itertools.combinations(range(n), 2)))
            for matches in rounds:
                used = list(itertools.chain.from_iterable(matches))
                self.assertEqual(len(used), len(set(used)))


class ProblemTests(unittest.TestCase):
    def test_frozen_data_regenerates_and_reuses_the_exp001_suite(self):
        raw = problem.INSTANCES_PATH.read_bytes()
        self.assertEqual(raw, problem.frozen_instances_bytes())
        self.assertEqual(problem.sha256_bytes(raw), problem.INSTANCES_SHA256)
        suites = problem.load_evaluation()
        self.assertEqual({n: len(rows) for n, rows in suites.items()}, dict.fromkeys(problem.SIZES, 20))
        self.assertEqual({n: len(rows) for n, rows in problem.load_tuning().items()}, dict.fromkeys(problem.SIZES, 10))

        source, _ = exp001.load_or_generate_instances()
        receipt = json.loads((EXP_DIR.parent / "EXP-001" / "results.json").read_bytes())
        for instance, original, result in zip(suites[4], source["instances"], receipt["instances"], strict=True):
            for tasks in problem.permutation_states(4):
                bits = exp001.bitstring_to_array(basis_index(4, tasks), 16)
                expected = exp001.evaluate_constrained_objective(original, bits)
                self.assertAlmostEqual(problem.objective(instance, tasks) / 1000, expected, places=9)
            best = problem.solve_enumeration(instance)["objective"]
            self.assertAlmostEqual(best / 1000, result["exact_optimal_objective"], places=9)

    def test_xy_energy_matches_exp001_qubo_on_one_task_per_robot_states(self):
        original = exp001.load_or_generate_instances()[0]["instances"][0]
        instance = problem.load_evaluation()[4][0]
        energies, _ = exp001.qubo_diagonal_energies(original)
        compact = ansatz.Ansatz(instance, "xy", round(1000 * original["penalty_weight"]))
        places = [basis_index(4, tasks) for tasks in compact.states]
        ours = compact.scaled_energy * ansatz.cost_scale(instance) / 1000
        np.testing.assert_allclose(ours, energies[places], atol=1e-8)

    def test_every_exact_solver_setting_matches_enumeration(self):
        settings = [(problem.solve_cpsat, c) for c in problem.CPSAT_CONFIGS]
        settings += [(problem.solve_highs, c) for c in problem.HIGHS_CONFIGS]
        for n in (3, 4, 5):
            instance = small_instance(n)
            costs = [problem.objective(instance, tasks) for tasks in itertools.permutations(range(n))]
            self.assertEqual(problem.solve_enumeration(instance)["objective"], min(costs))
            for solve, config in settings:
                with self.subTest(n=n, solver=solve.__name__, **config):
                    solution = solve(instance, **config)
                    self.assertTrue(solution["proven"])
                    self.assertEqual(solution["objective"], min(costs))

    def test_local_search_matches_plain_descent_from_every_start(self):
        for rule, seed in itertools.product(("best", "first"), range(3)):
            instance = small_instance(4, seed)
            states = [tuple(tasks) for tasks in problem.permutation_states(4).tolist()]
            order = list(itertools.chain.from_iterable(problem.round_robin(4)))
            cost = {tasks: problem.objective(instance, tasks) for tasks in states}
            ends, scored = [], []
            for tasks in states:
                count = 1
                while True:
                    options = []
                    for i, j in order:
                        swapped = list(tasks)
                        swapped[i], swapped[j] = swapped[j], swapped[i]
                        options.append(tuple(swapped))
                        count += 1
                        if rule == "first" and cost[options[-1]] < cost[tasks]:
                            break
                    better = options[-1] if rule == "first" else min(options, key=cost.get)
                    if cost[better] >= cost[tasks]:
                        break
                    tasks = better
                ends.append(cost[tasks])
                scored.append(count)
            result = problem.local_search(np.array([cost[tasks] for tasks in states]), 4, rule)
            self.assertAlmostEqual(result["success"], ends.count(min(cost.values())) / len(states))
            self.assertAlmostEqual(result["mean_scored"], sum(scored) / len(states))

    def test_candidates_to_99_percent(self):
        self.assertEqual(problem.candidates_to_99(1.0, 17.0), 17.0)
        self.assertEqual(problem.candidates_to_99(0.0), math.inf)
        self.assertAlmostEqual(1 - (1 - 0.03) ** problem.candidates_to_99(0.03), 0.99)
        self.assertAlmostEqual(problem.candidates_to_99(0.03, 5.0), 5 * problem.candidates_to_99(0.03))


def tiny_tuning() -> dict:
    """A tuning record for n = 4 with arbitrary angles, so tests never depend on tuned values."""
    params = {str(depth): [0.5] * (2 * depth) for depth in run.DEPTHS}
    return {
        "classical": {
            "cpsat": {"4": {"config": problem.CPSAT_CONFIGS[0]}},
            "highs": {"4": {"config": problem.HIGHS_CONFIGS[2]}},
            "local_search": {"4": {"rule": "first"}},
        },
        "angles": {mixer: {"4": {"penalty": 10_000 * (mixer == "xy"), "params": params}} for mixer in run.MIXERS},
    }


def without_times(value):
    if isinstance(value, dict):
        return {key: without_times(item) for key, item in value.items() if key != "time_s"}
    return [without_times(item) for item in value] if isinstance(value, list) else value


class RunnerTests(unittest.TestCase):
    def test_small_evaluation_is_reproducible_and_self_consistent(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            tuning = Path(folder) / "tuning.json"
            tuning.write_text(json.dumps(tiny_tuning()), encoding="utf-8")
            first = run.evaluate(tuning, sizes=(4,), limit=2)
            second = run.evaluate(tuning, sizes=(4,), limit=2)
        self.assertIsNone(first["decision_rule_outcome"])  # a subset must never be scored as the experiment
        self.assertEqual(without_times(first["records"]), without_times(second["records"]))
        stored = json.loads(run.render(first))
        self.assertEqual(run.summarize(stored["records"]), stored["summary"])

        instances = {i.instance_id: i for i in problem.load_evaluation()[4]}
        for record in stored["records"]:
            instance = instances[record["id"]]
            names = {f"{m}/{p}/p{d}" for m in run.MIXERS for p in run.PROTOCOLS for d in run.DEPTHS}
            self.assertEqual(set(record["quantum"]), names)
            for name, cell in record["quantum"].items():
                energies = cell["runs"]["expected_energy"]
                if "per-instance" in name:
                    self.assertEqual(energies[cell["selected_run"]], min(energies))
                self.assertEqual({len(column) for column in cell["runs"].values()}, {run.RUNS})
                for tasks, value in zip(cell["runs"]["tasks"], cell["runs"]["objective"]):
                    if tasks is not None:
                        self.assertEqual(sorted(tasks), [0, 1, 2, 3])
                        self.assertEqual(problem.objective(instance, tasks), value)
                        self.assertGreaterEqual(value, record["optimum"])
                if name.startswith("swap"):
                    self.assertEqual(cell["runs"]["feasible_shots"], [run.SHOTS] * run.RUNS)
                    np.testing.assert_allclose(cell["runs"]["p_feasible"], 1.0)
                # The recorded angles must reproduce the recorded probability.
                penalty = 10_000 * name.startswith("xy")
                replay = ansatz.Ansatz(instance, name.split("/")[0], penalty)
                hit = float(replay.probabilities(np.array(cell["params"]))[replay.optimal].sum())
                self.assertAlmostEqual(hit, cell["runs"]["p_optimum"][cell["selected_run"]], places=6)

    def test_tuning_uses_only_tuning_instances_and_feeds_evaluation(self):
        def forbidden():
            raise AssertionError("tuning must not read the evaluation instances")

        original, run.problem.load_evaluation = run.problem.load_evaluation, forbidden
        try:
            loss, params = run.tune_angles(("swap", 4, 0, 1, 0))
        finally:
            run.problem.load_evaluation = original
        uniform = math.log(1 / 24)
        self.assertGreater(-loss, uniform)  # tuned angles beat uniform sampling on the tuning data
        self.assertEqual(len(params), 2)

    def scored(self, ratio: float, feasible: float) -> dict:
        return {"thresholds": {"sample_efficiency": ratio <= 0.5, "feasibility": feasible >= 0.5}}

    def test_decision_needs_one_configuration_to_hold_at_every_size(self):
        good, bad = self.scored(0.1, 1), self.scored(0.9, 1)
        split = {"a": {"4": good, "8": bad}, "b": {"4": bad, "8": good}}
        self.assertEqual(run.decide({"quantum": split}), "defer")
        invalid = {"c": {"4": self.scored(0.1, 0.2), "8": self.scored(0.1, 1)}}
        self.assertEqual(run.decide({"quantum": invalid}), "defer")
        holds = {"d": {"4": self.scored(0.5, 0.5), "8": self.scored(0.2, 1)}}
        self.assertEqual(run.decide({"quantum": {**split, **invalid, **holds}}), "continue research")

    def test_missing_valid_samples_cannot_pass_quality_or_reliability(self):
        runs = [
            {"objective": [101] * 4 + [100], "feasible_shots": [4096] * 5},
            {"objective": [100] * 4 + [None], "feasible_shots": [4096] * 4 + [0]},
        ]
        summary = run.sampling_summary([{"optimum": 100}] * 2, runs, [0, 0])
        self.assertEqual(summary["instances_with_valid_result"], 2)
        self.assertAlmostEqual(summary["mean_best_gap_pct"], 0.5)
        summary = run.sampling_summary([{"optimum": 100}] * 2, runs, [4, 4])
        self.assertEqual(summary["instances_with_valid_result"], 1)
        self.assertEqual(summary["complete_seed_suites"], 4)
        self.assertIsNone(summary["seed_std_pp"])
        self.assertAlmostEqual(summary["mean_feasible_shot_rate"], 0.9)

    def test_cli_never_overwrites_output(self):
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder) / "results.json"
            existing.write_text("keep", encoding="utf-8")
            for argv in (["evaluate", "--out", str(existing)], ["tune", "--out", str(existing)], ["evaluate"]):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                    run.main(argv)
                self.assertEqual(raised.exception.code, 2)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")


class RobustnessTests(unittest.TestCase):
    """Counting rules of the added checks, against examples worked out by hand."""

    def test_no_repeat_search_counts_each_assignment_once(self):
        values = [5, 4, 3, 2, 1, 6]  # assignment 4 is the optimum
        neighbours = [[1, 2], [0, 5], [0, 3], [2, 4], [3], [1]]
        # first: 0, 1 (better, taken), 5; restart 5 is skipped because it was scored; then 2, 3, 4.
        self.assertEqual(robustness.distinct_scored(values, neighbours, [0, 5, 2], "first"), 6)
        # best: 0, then both 1 and 2 are scored and 2 is taken; then 3 and 4.
        self.assertEqual(robustness.distinct_scored(values, neighbours, [0, 5, 2], "best"), 5)
        self.assertEqual(robustness.distinct_scored(values, neighbours, [4], "first"), 1)
        with self.assertRaises(ValueError):
            robustness.distinct_scored(values, neighbours, [0], "first")

    def test_no_repeat_budget_never_exceeds_full_enumeration(self):
        for n, instances in list(problem.load_tuning().items())[:2]:
            for index, instance in enumerate(instances):
                budget = robustness.no_repeat_candidates(instance, index, "first", searches=200)
                self.assertTrue(1 <= budget <= math.factorial(n))

    def test_stricter_accounting(self):
        def record(p_optimum, local, trained):
            runs = {"p_optimum": [0.0, p_optimum], "training_evaluations": trained}
            cell = {"selected_run": 1, "two_qubit_gates": 100, "runs": runs}
            return {"n": 4, "local_search": {"candidates_to_99": local}, "quantum": {"swap/per-instance/p3": cell}}

        shots = [math.log(0.01) / math.log(0.5), math.log(0.01) / math.log(0.9)]
        records = [record(0.5, 40.0, [3, 4]), record(0.1, 100.0, [5, 6])]
        row = robustness.summarize(records, [20, 50])["swap/per-instance/p3"]
        expected = {
            "preregistered": shots[0] / 40 + shots[1] / 100,
            "no_repeats": shots[0] / 20 + shots[1] / 50,
            "cost_layers": 4 * (shots[0] / 40 + shots[1] / 100),
            "both": 4 * (shots[0] / 20 + shots[1] / 50),
            "with_training": (shots[0] + 7) / 40 + (shots[1] + 11) / 100,
        }
        for check, total in expected.items():
            self.assertAlmostEqual(row["sizes"]["4"][check], total / 2, msg=check)
        self.assertEqual(
            row["passes_at_every_size"],
            {"no_repeats": False, "cost_layers": False, "both": False, "with_training": True},
        )

    def test_largest_gate_error(self):
        # A ratio of 0.5 against 40 candidates needs 20 shots, so p = 0.5 may shrink to 1 - 0.01 ** (1 / 20).
        expected = 1 - ((1 - 0.01 ** (1 / 20)) / 0.5) ** (1 / 100)
        self.assertAlmostEqual(robustness.largest_gate_error([0.5], [100], [40.0]), expected)
        self.assertIsNone(robustness.largest_gate_error([0.1], [100], [40.0]))


def report_tables(summary: dict, checks: dict, counts: list[dict]) -> list[str]:
    """Results tables for EXP-002.md, generated from the receipts so the report cannot drift from them."""
    sizes = list(summary["classical"])

    def table(title: str, rows: list[list[str]]) -> str:
        header = [title, *(f"n = {n}" for n in sizes)]
        return "\n".join("| " + " | ".join(row) + " |" for row in (header, ["---"] * len(header), *rows))

    primary = []
    for name, cells in summary["quantum"].items():
        row = [f"`{name}`"]
        for cell in map(cells.get, sizes):
            if cell is None:
                row.append("not run")
                continue
            low, high = cell["ratio_interval_95"]
            valid = f"; {100 * cell['mean_feasible_shot_rate']:.0f}% valid" if name.startswith("xy") else ""
            row.append(f"{cell['median_ratio_to_local_search']:.2f} [{low:.2f}, {high:.2f}]{valid}")
        primary.append(row)

    classical, quantum = summary["classical"].values(), summary["quantum"]["swap/transferred/p3"].values()
    no_repeats = [np.median([row["no_repeat_candidates"] for row in counts if row["n"] == int(n)]) for n in sizes]
    medians = (
        ("Random sampling, candidates", [row["median_candidates"] for row in summary["random"].values()], ",.0f"),
        ("Local search, candidates", [row["local_search_median_candidates"] for row in classical], ",.0f"),
        ("Local search without repeats, candidates", no_repeats, ",.0f"),
        ("`swap/transferred/p3`, shots", [row["median_candidates"] for row in quantum], ",.0f"),
        ("Enumeration, ms", [1e3 * row["enumeration"]["median_time_s"] for row in classical], ",.1f"),
        ("HiGHS, ms", [1e3 * row["highs"]["median_time_s"] for row in classical], ",.1f"),
        ("CP-SAT, ms", [1e3 * row["cpsat"]["median_time_s"] for row in classical], ",.1f"),
    )
    reference = [[label, *(format(value, style) for value in values)] for label, values, style in medians]

    def ratios(name: str, key: str) -> list[str]:
        return [f"{row[key]:.2f}" for row in checks[name]["sizes"].values()]

    best = "swap/transferred/p3"
    robustness = [
        ["Preregistered count", *ratios(best, "preregistered")],
        ["1. No repeats", *ratios(best, "no_repeats")],
        ["2. Cost layers", *ratios(best, "cost_layers")],
        ["3. Both", *ratios(best, "both")],
        ["4. Training", *ratios(best, "with_training")],
        ["5. Largest gate error", *(f"{row['largest_gate_error']:.1e}" for row in checks[best]["sizes"].values())],
        ["3. Both, for `swap/per-instance/p2`", *ratios("swap/per-instance/p2", "both")],
        ["3. Both, for `swap/per-instance/p3`", *ratios("swap/per-instance/p3", "both")],
    ]
    return [
        table("Median ratio to local search [95% interval]", primary),
        table("Median per instance", reference),
        table(f"Check, for `{best}`", robustness),
    ]


class ReceiptTests(unittest.TestCase):
    """The committed results must follow from the frozen inputs, and the report must cite them."""

    @classmethod
    def setUpClass(cls):
        cls.tuning_bytes = run.TUNING_PATH.read_bytes()
        cls.result_bytes = (EXP_DIR / "results.json").read_bytes()
        cls.tuning, cls.receipt = json.loads(cls.tuning_bytes), json.loads(cls.result_bytes)
        cls.report = (EXP_DIR.parent / "EXP-002.md").read_text(encoding="utf-8")
        cls.suites = problem.load_evaluation()

    def evaluation_instances(self):
        """Use the frozen order and the within-size index that seeds the search."""
        for n in problem.SIZES:
            for index, instance in enumerate(self.suites[n]):
                yield index, instance

    def assert_same(self, actual, expected):
        """Equal, except that floats may differ by the rounding seen between machines."""
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in expected:
                self.assert_same(actual[key], expected[key])
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected))
            for pair in zip(actual, expected):
                self.assert_same(*pair)
        elif isinstance(expected, float):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-9), (actual, expected))
        else:
            self.assertEqual(actual, expected)

    def test_report_cites_the_exact_inputs_and_outputs(self):
        for raw in (self.tuning_bytes, self.result_bytes, problem.INSTANCES_PATH.read_bytes()):
            self.assertIn(problem.sha256_bytes(raw), self.report)
        self.assertEqual(self.receipt["tuning_sha256"], problem.sha256_bytes(self.tuning_bytes))
        current = {name: problem.sha256_bytes((EXP_DIR / name).read_bytes()) for name in run.SOURCE_FILES}
        for name, stage in (("tuning", self.tuning), ("evaluation", self.receipt)):
            self.assertEqual((stage["experiment_id"], stage["stage"]), ("EXP-002", name))
            self.assertFalse(stage["provenance"]["git_uncommitted_changes"])
            self.assertEqual(stage["provenance"]["instances_sha256"], problem.INSTANCES_SHA256)
            self.assertIn(stage["provenance"]["git_commit"], self.report)
            self.assertEqual(stage["provenance"]["source_sha256"], current)

    def test_tuning_choices_follow_from_recorded_scores(self):
        """Check rule 5 against the original timings, not timings on a different machine."""
        classical = self.tuning["classical"]
        for n in map(str, problem.SIZES):
            for solver, options in (("cpsat", problem.CPSAT_CONFIGS), ("highs", problem.HIGHS_CONFIGS)):
                setting = classical[solver][n]
                rows = setting["median_time_s"]
                configs = [{k: v for k, v in row.items() if k != "time_s"} for row in rows]
                self.assertEqual(configs, list(options))
                self.assertTrue(all(0 < row["time_s"] < math.inf for row in rows))
                winner = min(range(len(rows)), key=lambda i: rows[i]["time_s"])
                self.assertEqual(setting["config"], configs[winner], f"{solver} n={n}")
            search = classical["local_search"][n]
            medians = search["median_candidates_to_99"]
            self.assertEqual(set(medians), set(run.LOCAL_SEARCH_RULES))
            self.assertEqual(search["rule"], min(run.LOCAL_SEARCH_RULES, key=medians.__getitem__))

        for mixer, sizes in run.MIXER_SIZES.items():
            for n in map(str, sizes):
                settings = self.tuning["angles"][mixer][n]
                penalties = run.XY_PENALTIES if mixer == "xy" else (0,)
                scores = settings["mean_log_optimum_probability"]
                self.assertEqual(set(scores), {f"penalty={p},depth={d}" for p in penalties for d in run.DEPTHS})
                # One penalty chosen at the deepest circuit, then reused for every depth.
                best = max(penalties, key=lambda p: scores[f"penalty={p},depth={run.DEPTHS[-1]}"])
                self.assertEqual(settings["penalty"], best, f"{mixer} n={n}")

    def test_summary_and_decision_follow_from_the_records(self):
        records = self.receipt["records"]
        self.assertEqual([r["n"] for r in records], [n for n in problem.SIZES for _ in range(20)])
        self.assert_same(run.summarize(records), self.receipt["summary"])
        self.assertEqual(run.decide(self.receipt["summary"]), self.receipt["decision_rule_outcome"])
        self.assertIn(f"- **Project decision:** {self.receipt['decision_rule_outcome']}\n", self.report)

    def test_robustness_checks_follow_from_the_receipt(self):
        raw = (EXP_DIR / "robustness.json").read_bytes()
        checks = json.loads(raw)
        self.assertEqual((checks["experiment_id"], checks["stage"]), ("EXP-002", "robustness"))
        self.assertIn(problem.sha256_bytes(raw), self.report)
        self.assertEqual(checks["results_sha256"], problem.sha256_bytes(self.result_bytes))
        self.assertEqual(checks["script_sha256"], problem.sha256_bytes((EXP_DIR / "robustness.py").read_bytes()))
        self.assertFalse(checks["provenance"]["git_uncommitted_changes"])
        self.assertEqual(checks["provenance"]["instances_sha256"], problem.INSTANCES_SHA256)
        self.assertIn(checks["provenance"]["git_commit"], self.report)
        current = {name: problem.sha256_bytes((EXP_DIR / name).read_bytes()) for name in run.SOURCE_FILES}
        self.assertEqual(checks["provenance"]["source_sha256"], current)
        self.assertEqual([row["id"] for row in checks["records"]], [row["id"] for row in self.receipt["records"]])
        counts = [row["no_repeat_candidates"] for row in checks["records"]]
        self.assert_same(robustness.summarize(self.receipt["records"], counts), checks["summary"])
        for table in report_tables(self.receipt["summary"], checks["summary"], checks["records"]):
            self.assertIn(table, self.report)
        for (index, instance), entry in zip(self.evaluation_instances(), checks["records"], strict=True):
            self.assertEqual((entry["id"], entry["n"]), (instance.instance_id, instance.n))
            rule = self.tuning["classical"]["local_search"][str(instance.n)]["rule"]
            expected = robustness.no_repeat_candidates(instance, index, rule)
            self.assertEqual(entry["no_repeat_candidates"], expected, instance.instance_id)

    def test_recorded_runs_follow_the_selection_rule(self):
        for record in self.receipt["records"]:
            expected = {
                f"{mixer}/{protocol}/p{depth}"
                for mixer, sizes in run.MIXER_SIZES.items() if record["n"] in sizes
                for protocol in run.PROTOCOLS
                for depth in run.DEPTHS
            }
            self.assertEqual(set(record["quantum"]), expected, record["id"])
            for name, cell in record["quantum"].items():
                label = f"{record['id']} {name}"
                self.assertEqual({len(column) for column in cell["runs"].values()}, {run.RUNS}, label)
                if name.startswith("swap/"):
                    self.assertEqual(cell["runs"]["feasible_shots"], [run.SHOTS] * run.RUNS, label)
                protocol = name.split("/")[1]
                energies = cell["runs"]["expected_energy"]
                selected = cell["selected_run"]
                self.assertIn(selected, range(run.RUNS))
                training = cell["runs"]["training_evaluations"]
                if protocol == "per-instance":
                    # The runner rounds before selection; equal minima go to the first start.
                    self.assertEqual(selected, energies.index(min(energies)), label)
                    self.assertTrue(all(0 < count <= run.MAXITER for count in training), label)
                else:
                    self.assertEqual(selected, 0, label)
                    self.assertEqual(training, [0] * run.RUNS, label)
                    for key in ("p_optimum", "p_feasible", "expected_energy"):
                        self.assertEqual(len(set(cell["runs"][key])), 1, f"{label} {key}")

    def test_recorded_assignments_and_optima_are_correct(self):
        for (_, instance), record in zip(self.evaluation_instances(), self.receipt["records"], strict=True):
            self.assertEqual((instance.instance_id, instance.n), (record["id"], record["n"]))
            costs = problem.assignment_costs(instance, problem.permutation_states(instance.n))
            self.assertEqual(record["optimum"], int(costs.min()))
            self.assertEqual(record["optimal_assignments"], int(np.count_nonzero(costs == costs.min())))
            self.assertAlmostEqual(record["random"]["p_optimum"], float(np.mean(costs == costs.min())))
            self.assertEqual(record["random"]["runs"]["feasible_shots"], [run.SHOTS] * run.RUNS)
            rule = self.tuning["classical"]["local_search"][str(instance.n)]["rule"]
            self.assert_same(problem.local_search(costs, instance.n, rule), record["local_search"])
            self.assertEqual(set(record["exact"]), {"enumeration", "cpsat", "highs"})
            for solver, solution in record["exact"].items():
                self.assertIs(solution["proven"], True, f"{record['id']} {solver}")
                self.assertEqual(sorted(solution["tasks"]), list(range(instance.n)))
                self.assertEqual(problem.objective(instance, solution["tasks"]), solution["objective"])
                self.assertEqual(solution["objective"], record["optimum"])
            for sampler in (record["random"], *record["quantum"].values()):
                runs = sampler["runs"]
                self.assertEqual(len(runs["tasks"]), run.RUNS)
                for tasks, value, hits in zip(runs["tasks"], runs["objective"], runs["feasible_shots"], strict=True):
                    self.assertIn(hits, range(run.SHOTS + 1))
                    self.assertEqual(hits == 0, tasks is None)
                    self.assertEqual(hits == 0, value is None)
                    if tasks is not None:
                        self.assertEqual(sorted(tasks), list(range(instance.n)))
                        self.assertEqual(problem.objective(instance, tasks), value)

    def test_recorded_angles_reproduce_the_recorded_probabilities(self):
        for (_, instance), record in zip(self.evaluation_instances(), self.receipt["records"], strict=True):
            circuits = {}
            for name, cell in record["quantum"].items():
                label = f"{record['id']} {name}"
                mixer, protocol, depth = name.split("/")
                settings = self.tuning["angles"][mixer][str(instance.n)]
                if mixer not in circuits:
                    circuits[mixer] = ansatz.Ansatz(instance, mixer, settings["penalty"])
                prepared = circuits[mixer]
                layers = int(depth[1:])
                self.assertEqual(len(cell["params"]), 2 * layers, label)
                self.assertEqual(cell["two_qubit_gates"], ansatz.two_qubit_gates(instance, mixer, layers), label)
                if protocol == "transferred":
                    np.testing.assert_allclose(cell["params"], settings["params"][depth[1:]], rtol=1e-8)
                probabilities = prepared.probabilities(np.array(cell["params"]))
                self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=10, msg=label)
                expected = {
                    "p_optimum": probabilities[prepared.optimal].sum(),
                    "p_feasible": probabilities[prepared.feasible].sum(),
                    "expected_energy": probabilities @ prepared.scaled_energy,
                }
                for key, value in expected.items():
                    recorded = cell["runs"][key][cell["selected_run"]]
                    self.assertTrue(
                        math.isclose(value, recorded, rel_tol=1e-5), f"{label} {key}: {value} != {recorded}"
                    )


if __name__ == "__main__":
    unittest.main()
