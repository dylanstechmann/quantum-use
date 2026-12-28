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
            self.assertEqual(set(record["quantum"]), {f"{m}/{p}/p{d}" for m in run.MIXERS for p in run.PROTOCOLS for d in run.DEPTHS})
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
        split = {"a": {"4": self.scored(0.1, 1), "8": self.scored(0.9, 1)}, "b": {"4": self.scored(0.9, 1), "8": self.scored(0.1, 1)}}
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


if __name__ == "__main__":
    unittest.main()
