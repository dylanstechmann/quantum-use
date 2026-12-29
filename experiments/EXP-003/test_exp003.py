#!/usr/bin/env python3
"""Tests for EXP-003: gate-level circuits, noise engines, classical searches, frozen inputs, and scoring."""

from __future__ import annotations

import io
import itertools
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

import run_exp003 as run  # noqa: E402  (sets the BLAS thread count before NumPy loads)

import numpy as np  # noqa: E402

import exp003_circuit as circuit  # noqa: E402
import exp003_noise as noise  # noqa: E402
import exp003_search as search  # noqa: E402
import robustness  # noqa: E402
from exp002_ansatz import Ansatz, two_qubit_gates  # noqa: E402

problem = run.problem
ANGLES = np.array([0.7, 1.3, 1.1, 0.4])  # two cost angles, then two mixer angles
RESULTS_PATH = EXP_DIR / "results.json"
BEST_PROTOCOL = "linear-extrap"
BEST = f"{BEST_PROTOCOL}/p3"  # shown in the smaller tables of the report


def small_instance(n: int, seed: int = 5) -> problem.Instance:
    row = problem.generate_rows(seed, (n,), 1, "test")[0]
    return problem.make_instance(row["id"], n, row["linear"], row["pair_weights"])


def assignment_indices(n: int) -> list[int]:
    """Basis-state index of every valid assignment, in the order of permutation_states."""
    return [sum(1 << (robot * n + task) for robot, task in enumerate(tasks)) for tasks in problem.permutation_states(n)]


def all_zero_state() -> noise.State:
    return np.zeros(1, dtype=np.int64), np.ones(1, dtype=complex)


def to_dense(state: noise.State, qubits: int) -> np.ndarray:
    dense = np.zeros(1 << qubits, dtype=complex)
    dense[state[0]] = state[1]
    return dense


# --- Reference simulator: plain matrices on the full state, sharing no code with the engines under test


def dense_gate(state: np.ndarray, gate: circuit.Gate) -> np.ndarray:
    """Apply one gate to a full state vector, or to every column of a matrix."""
    index = np.arange(len(state))
    if gate[0] == "cx":
        return state[np.where((index >> gate[1]) & 1, index ^ (1 << gate[2]), index)]
    zero = ((index >> gate[1]) & 1 == 0).reshape((-1,) + (1,) * (state.ndim - 1))
    other = state[index ^ (1 << gate[1])]
    if gate[0] == "x":
        return other
    if gate[0] == "h":
        return (np.where(zero, state, -state) + other) / math.sqrt(2)
    if gate[0] == "p":
        return np.where(zero, state, np.exp(1j * gate[2]) * state)
    if gate[0] == "ry":
        cosine, sine = math.cos(gate[2] / 2), math.sin(gate[2] / 2)
        return cosine * state + np.where(zero, -sine, sine) * other
    raise ValueError(gate)


def dense_pauli(state: np.ndarray, qubits: tuple[int, ...], letters: str) -> np.ndarray:
    for qubit, letter in zip(qubits, letters, strict=True):
        if letter in "YZ":
            state = dense_gate(state, ("p", qubit, math.pi))
        if letter in "XY":
            state = dense_gate(state, ("x", qubit))
    return state


def dense_run(state: np.ndarray, gates, errors: dict[int, str] | None = None) -> np.ndarray:
    for number, gate in enumerate(gates):
        state = dense_gate(state, gate)
        if errors and number in errors:
            state = dense_pauli(state, gate[1:3] if gate[0] == "cx" else gate[1:2], errors[number])
    return state


def all_gates(blocks) -> list[circuit.Gate]:
    return [gate for block in blocks for gate in block.gates]


class CircuitTests(unittest.TestCase):
    def test_gate_level_circuit_equals_the_exp002_simulator(self):
        n, instance = 3, small_instance(3)
        compact, places = Ansatz(instance, "swap"), assignment_indices(n)
        for prepare in (False, True):
            state = np.zeros(1 << (n * n + 1), dtype=complex)
            state[0 if prepare else places] = 1.0 if prepare else 1 / math.sqrt(6)
            blocks = circuit.qaoa_blocks(instance, ANGLES, prepare)
            probabilities = np.abs(dense_run(state, all_gates(blocks))) ** 2
            np.testing.assert_allclose(probabilities[places], compact.probabilities(ANGLES), atol=1e-12)
            self.assertAlmostEqual(float(probabilities[places].sum()), 1.0, places=12)  # no leakage, clean ancilla

    def test_cx_counts_extend_the_exp002_count_by_the_state_preparation(self):
        for n in run.PART_B_SIZES:
            instance = small_instance(n)
            for depth in run.DEPTHS:
                layers = two_qubit_gates(instance, "swap", depth)
                for prepare in (False, True):
                    blocks = circuit.qaoa_blocks(instance, np.ones(2 * depth), prepare)
                    self.assertEqual(circuit.gate_counts(blocks)[0], layers + prepare * circuit.preparation_cx(n))
        self.assertEqual([circuit.preparation_cx(n) for n in run.PART_B_SIZES], [49, 130])

    def test_state_preparation_reaches_every_assignment_equally(self):
        for n in run.PART_B_SIZES:
            blocks = circuit.preparation_blocks(n)
            keys, amplitudes = noise.evolve(all_zero_state(), blocks)
            self.assertEqual(sorted(keys.tolist()), sorted(assignment_indices(n)))
            np.testing.assert_allclose(amplitudes, 1 / math.sqrt(math.factorial(n)), atol=1e-12)
            self.assertEqual(circuit.gate_counts(blocks)[0], circuit.preparation_cx(n))
        reference = dense_run(to_dense(all_zero_state(), 10), all_gates(circuit.preparation_blocks(3)))
        np.testing.assert_allclose(reference[assignment_indices(3)], 1 / math.sqrt(6), atol=1e-12)

    def test_every_shortcut_equals_its_gates_on_any_state(self):
        """Errors leave the valid subspace, so the shortcuts must hold for arbitrary states."""
        rng, qubits = np.random.default_rng(1), 10
        full = rng.normal(size=(1 << qubits, 2)) @ np.array([1, 1j])
        few = rng.choice(1 << qubits, size=60, replace=False)
        blocks = circuit.qaoa_blocks(small_instance(3), ANGLES, True)
        shortcuts = [block for block in blocks if block.shortcut]
        self.assertEqual({block.shortcut[0] for block in shortcuts}, {"exchange", "phase", "rotate"})
        for block in shortcuts:
            for state in ((np.arange(1 << qubits), full), (few, full[few])):
                expected = dense_run(to_dense(state, qubits), block.gates)
                for result in (noise.apply_shortcut(state, block.shortcut), noise.evolve(state, [block])):
                    np.testing.assert_allclose(to_dense(result, qubits), expected, atol=1e-12)
            if block.parts:
                self.assertEqual(tuple(all_gates(block.parts)), block.gates)


class NoiseTests(unittest.TestCase):
    def test_density_matrix_engine_equals_explicit_error_sums(self):
        gates = [("h", 0), ("cx", 0, 1), ("ry", 2, 0.7), ("cx", 1, 2), ("p", 2, 0.9), ("x", 3), ("cx", 2, 3), ("h", 1)]
        gates += [("cx", 3, 0), ("ry", 1, -1.1), ("cx", 0, 2), ("p", 0, -0.4), ("h", 0), ("cx", 1, 3), ("h", 2)]
        error, clean_gates = 0.06, 4
        density = np.zeros((16, 16), dtype=complex)
        density[0, 0] = 1.0

        def conjugate(matrix, apply):
            return apply(apply(matrix).conj().T).conj().T

        for number, gate in enumerate(gates):
            density = conjugate(density, lambda m: dense_gate(m, gate))
            qubits = gate[1:3] if gate[0] == "cx" else gate[1:2]
            letters = ["".join(word) for word in itertools.product("IXYZ", repeat=len(qubits))][1:]
            rate = 0.0 if number < clean_gates else error if gate[0] == "cx" else error / 10
            spread = sum(conjugate(density, lambda m: dense_pauli(m, qubits, word)) for word in letters)
            density = (1 - rate) * density + rate / len(letters) * spread
        expected = np.diag(density).real.reshape(2, 8).sum(axis=0)  # the highest qubit is not measured
        stages = [([circuit.Block(tuple(gates[:clean_gates]))], 0.0), ([circuit.Block(tuple(gates[clean_gates:]))], error)]
        np.testing.assert_allclose(noise.exact_distribution(4, stages), expected, atol=1e-12)
        self.assertAlmostEqual(float(expected.sum()), 1.0)

    def test_errors_act_right_after_their_gate(self):
        """Saved states, shortcuts and block parts must not change what a given error pattern does."""
        blocks = circuit.qaoa_blocks(small_instance(3), ANGLES, True)
        gates, rng = all_gates(blocks), np.random.default_rng(2)
        letters = {1: "IXYZ", 2: ["".join(word) for word in itertools.product("IXYZ", repeat=2)]}
        simulator = noise.Trajectories(blocks, all_zero_state(), np.ones((1, 512)))
        for count in (1, 1, 1, 1, 2, 2, 3, 5):
            numbers = sorted(rng.choice(len(gates), size=count, replace=False).tolist())
            codes = {k: int(rng.integers(1, 16 if gates[k][0] == "cx" else 4)) for k in numbers}
            words = {k: letters[2 if gates[k][0] == "cx" else 1][code] for k, code in codes.items()}
            expected = dense_run(to_dense(all_zero_state(), 10), gates, words)
            first = noise.bisect_right(simulator.begins, numbers[0]) - 1
            state = noise.evolve(simulator.saved[first], blocks[first:], simulator.begins[first], codes)
            np.testing.assert_allclose(np.abs(to_dense(state, 10)) ** 2, np.abs(expected) ** 2, atol=1e-10)
            self.assertAlmostEqual(abs(np.vdot(expected, to_dense(state, 10))), 1.0, places=9)  # equal up to a phase

    def test_trajectories_agree_with_the_density_matrix(self):
        instance, error = small_instance(3), 2e-3
        blocks = circuit.qaoa_blocks(instance, ANGLES, True)
        exact = noise.exact_distribution(10, [(blocks, error)])
        valid, single = np.zeros(512), np.zeros(512)
        valid[assignment_indices(3)], single[assignment_indices(3)[2]] = 1.0, 1.0
        weights = np.array([valid, single, noise.flip_readout(valid, 0.01), np.ones(512)])
        simulator = noise.Trajectories(blocks, all_zero_state(), weights)
        mean, spread, distribution = simulator.run(error, 2000, np.random.default_rng(3))
        self.assertLess(float(np.abs((mean - weights @ exact)[:3] / spread[:3]).max()), 4.0)
        np.testing.assert_allclose(weights @ distribution, mean, atol=1e-10)
        self.assertAlmostEqual(float(mean[3]), 1.0, places=9)  # probability is conserved
        self.assertLess(float(mean[0]), 0.95)  # noise does leave the valid subspace

    def test_single_errors_add_up_to_the_exact_slope(self):
        """At small rates the loss is the sum over every single error, which random samples only estimate."""
        blocks = circuit.qaoa_blocks(small_instance(3), np.array([0.7, 1.1]), True)
        valid = np.zeros((1, 512))
        valid[0, assignment_indices(3)] = 1.0
        simulator, slope = noise.Trajectories(blocks, all_zero_state(), valid), 0.0
        for numbers, paulis, share in ((simulator.two, 15, 1.0), (simulator.one, 3, 0.1)):
            for number, code in itertools.product(numbers, range(1, paulis + 1)):
                first = noise.bisect_right(simulator.begins, number) - 1
                state = noise.evolve(simulator.saved[first], blocks[first:], simulator.begins[first], {number: code})
                slope += share / paulis * float(simulator.measure(state)[2][0] - simulator.ideal[2][0])
        step = 1e-5
        kept = [float(valid[0] @ noise.exact_distribution(10, [(blocks, k * step)])) for k in (0, 1, 2)]
        exact = (4 * kept[1] - 3 * kept[0] - kept[2]) / (2 * step)  # second-order one-sided difference
        self.assertTrue(math.isclose(slope, exact, rel_tol=1e-5), (slope, exact))

    def test_readout_error_flips_each_bit_independently(self):
        values, channel = np.random.default_rng(4).random(8), np.array([[0.9, 0.1], [0.1, 0.9]])
        expected = np.kron(np.kron(channel, channel), channel) @ values
        np.testing.assert_allclose(noise.flip_readout(values, 0.1), expected)
        np.testing.assert_array_equal(noise.flip_readout(values, 0.0), values)

    def test_noisy_cells_are_reproducible_and_exact_without_noise(self):
        def without_times(cell):
            return {**cell, "cells": [{k: v for k, v in row.items() if k != "time_s"} for row in cell["cells"]]}

        with mock.patch.multiple(run, CX_ERRORS=(0.0, 1e-4), TRAJECTORIES=16):
            for n in run.PART_B_SIZES:
                job = (n, 0, 1, "test", ANGLES.tolist())
                cell = run.noisy_cells(job)
                self.assertEqual(without_times(cell), without_times(run.noisy_cells(job)))
                compact = Ansatz(run.load_evaluation((n,))[n][0], "swap")
                success = float(compact.probabilities(ANGLES)[compact.optimal].sum())
                for row in (cell["cells"][0], cell["cells"][2]):  # no gate error, without and with preparation
                    self.assertAlmostEqual(row["p_optimum"][0], success, places=8)
                    self.assertAlmostEqual(row["p_feasible"][0], 1.0, places=8)
                    # One misread bit always breaks an assignment; only four or more can turn it into another.
                    self.assertAlmostEqual(row["p_feasible"][1], (1 - run.READOUT_ERRORS[1]) ** (n * n), places=8)


class SearchTests(unittest.TestCase):
    def test_local_search_counts_like_the_exp002_no_repeat_search(self):
        for n, rule in itertools.product((4, 5), ("best", "first")):
            values = problem.assignment_costs(small_instance(n), problem.permutation_states(n)).tolist()
            neighbours, lists = search.Neighbours(n), problem.swap_table(n).T.tolist()
            for seed in range(60):
                ours, theirs = (search.random_starts(np.random.default_rng(seed), len(values)) for _ in range(2))
                count = search.local_search_scored(values, min(values), neighbours, ours, rule)
                self.assertEqual(count, robustness.distinct_scored(values, lists, theirs, rule))

    def test_tabu_escapes_a_local_minimum_by_a_worsening_move(self):
        # Assignments 0 to 5 are 012, 021, 102, 120, 201, 210; every exchange links {0, 3, 4} to {1, 2, 5}.
        values, neighbours = [5, 7, 9, 6, 1, 8], search.Neighbours(3)
        setting = {"tenure": 1.0, "patience": 1, "rule": "best"}
        # From 0 it scores 1, 5 and 2, moves to 1 although that is worse, then scores 3 and finds 4.
        self.assertEqual(search.tabu_scored(values, 1, neighbours, [0], setting), 6)
        with self.assertRaises(ValueError):  # descent stops at 0 and would need another start
            search.local_search_scored(values, 1, neighbours, [0], "best")
        self.assertEqual(search.tabu_scored(values, 1, neighbours, [4], setting), 1)

    def test_tabu_matches_a_plain_reimplementation(self):
        def plain(cost, best_cost, n, starts, setting):
            """The documented rules on task tuples, with a list of (expiry step, robot, task) entries."""
            order = list(itertools.chain.from_iterable(problem.round_robin(n)))
            low, high = (max(1, round(share * setting["tenure"] * n)) for share in (0.9, 1.1))
            scored = set()
            for tasks in starts:
                if tasks in scored:
                    continue
                scored.add(tasks)
                if cost[tasks] == best_cost:
                    return len(scored)
                record, stale, step, barred = cost[tasks], 0, 0, []
                while stale < setting["patience"] * n:
                    step += 1
                    allowed = []
                    for i, j in order:
                        swapped = list(tasks)
                        swapped[i], swapped[j] = tasks[j], tasks[i]
                        swapped = tuple(swapped)
                        scored.add(swapped)
                        if cost[swapped] == best_cost:
                            return len(scored)
                        returning = [
                            any(entry[0] >= step and entry[1:] == pair for entry in barred)
                            for pair in ((i, tasks[j]), (j, tasks[i]))
                        ]
                        if all(returning) and cost[swapped] >= record:
                            continue
                        allowed.append((swapped, i, j))
                        if setting["rule"] == "first" and cost[swapped] < cost[tasks]:
                            allowed = allowed[-1:]
                            break
                    if not allowed:
                        break
                    following, i, j = min(allowed, key=lambda move: cost[move[0]])
                    expiry = step + low + step % (high - low + 1)
                    barred += [(expiry, i, tasks[i]), (expiry, j, tasks[j])]
                    tasks, stale = following, stale + 1
                    if cost[tasks] < record:
                        record, stale = cost[tasks], 0
            raise AssertionError("starts used up")

        compared = 0
        for n, seed in itertools.product((4, 5), range(3)):
            values = problem.assignment_costs(small_instance(n, seed), problem.permutation_states(n)).tolist()
            states = [tuple(tasks) for tasks in problem.permutation_states(n).tolist()]
            cost, neighbours = dict(zip(states, values)), search.Neighbours(n)
            for setting, number in itertools.product(run.tabu_grid(), range(4)):
                ours, theirs = (search.random_starts(np.random.default_rng(number), len(values)) for _ in range(2))
                expected = plain(cost, min(values), n, (states[start] for start in theirs), setting)
                self.assertEqual(search.tabu_scored(values, min(values), neighbours, ours, setting), expected)
                compared += 1
        self.assertEqual(compared, 6 * 24 * 4)

    def test_tenure_schedule_and_budget(self):
        self.assertEqual(search.tenures(10, 1.0), (9, 10, 11))
        self.assertEqual(search.tenures(3, 0.5), (1, 2))
        self.assertEqual(search.budget_99([1] * 1980 + [9] * 20), 1)
        self.assertEqual(search.budget_99([1] * 1979 + [9] * 21), 9)


class ProtocolTests(unittest.TestCase):
    def forbid(self, target, name):
        patcher = mock.patch.object(target, name, side_effect=AssertionError(f"{name} must not be read here"))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_frozen_data_regenerates_from_the_declared_seed(self):
        raw = run.INSTANCES_PATH.read_bytes()
        self.assertEqual(raw, run.frozen_instances_bytes())
        self.assertEqual(problem.sha256_bytes(raw), run.INSTANCES_SHA256)
        self.assertNotIn(run.EVALUATION_SEED, (problem.EVALUATION_SEED, problem.TUNING_SEED))
        suites = run.load_evaluation((*run.PART_B_SIZES, *run.PART_A_SIZES))
        self.assertEqual({n: len(rows) for n, rows in suites.items()}, {3: 10, 4: 20, 9: 20, 10: 20})
        self.assertEqual({row.instance_id.split("-")[0] for row in suites[4]}, {"exp001"})

    def test_angles_come_from_the_exp002_tuning_record_alone(self):
        for name in ("load_evaluation", "load_tuning", "make_instance"):
            self.forbid(problem, name)
        self.forbid(run, "load_evaluation")
        angles = run.frozen_angles()
        self.assertEqual(list(angles), ["frozen-n8/p2", "linear-extrap/p2", "frozen-n8/p3", "linear-extrap/p3"])
        tuned = json.loads(run.base.TUNING_PATH.read_bytes())["angles"]["swap"]
        for name, by_size in angles.items():
            protocol, depth = name.split("/p")
            trained = np.array([tuned[str(n)]["params"][depth] for n in problem.SIZES])
            for n, values in by_size.items():
                line = [np.polyval(np.polyfit(problem.SIZES, column, 1), int(n)) for column in trained.T]
                np.testing.assert_allclose(values, trained[-1] if protocol == "frozen-n8" else line, atol=1e-9)

    def test_tabu_tuning_cannot_read_evaluation_instances(self):
        self.forbid(problem, "load_evaluation")
        self.forbid(run, "load_evaluation")
        with mock.patch.object(search, "SEARCHES", 20):
            budgets = run.tuning_budgets((4, 0))
        self.assertEqual(len(budgets), 1 + len(run.tabu_grid()))  # local search, then every tabu setting
        self.assertTrue(all(1 <= budget <= 24 for budget in budgets))

    def test_target_sizes_reuse_settings_tuned_at_the_nearest_size(self):
        tuned = json.loads(run.base.TUNING_PATH.read_bytes())["classical"]
        for n, source in ((3, "4"), (4, "4"), (9, "8"), (10, "8")):
            settings = run.classical_settings(n)
            self.assertEqual(settings["cpsat"], tuned["cpsat"][source]["config"])
            self.assertEqual(settings["highs"], tuned["highs"][source]["config"])
            self.assertEqual(settings["rule"], tuned["local_search"][source]["rule"])

    def test_a_tuning_record_with_other_angles_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tuning.json"
            angles = run.frozen_angles()
            path.write_text(json.dumps({"angles": angles}), encoding="utf-8")
            self.assertEqual(run.load_tuning(path)[0]["angles"], angles)
            angles["frozen-n8/p2"]["9"][0] += 1e-6
            path.write_text(json.dumps({"angles": angles}), encoding="utf-8")
            with self.assertRaises(ValueError):
                run.load_tuning(path)


class ScoringTests(unittest.TestCase):
    def test_every_shot_counts_as_depth_plus_one_candidates(self):
        rows = [
            {"search": {"local_search": {"candidates_to_99": local}, "tabu": {"candidates_to_99": tabu}}}
            for local, tabu in ((40, 20), (100, 50), (10, 400))
        ]
        success = [0.5, 0.1, 0.995]
        shots = [math.log(0.01) / math.log(0.5), math.log(0.01) / math.log(0.9), 1.0]
        ratio = run.ratios(success, 3, rows)
        self.assertAlmostEqual(ratio["local_search"]["median"], sorted([4 * shots[0] / 40, 4 * shots[1] / 100, 0.4])[1])
        self.assertAlmostEqual(ratio["tabu"]["median"], sorted([4 * shots[0] / 20, 4 * shots[1] / 50, 0.01])[1])
        self.assertEqual(ratio["tabu"]["instances_within"], 1)

    def test_decision_needs_one_configuration_to_meet_every_condition(self):
        names = ("part_a_local_search", "part_a_tabu", "part_b_feasible", "part_b_ratio")
        almost = {f"c{k}": {"conditions": {name: name != missing for name in names}} for k, missing in enumerate(names)}
        self.assertEqual(run.decide({"quantum": almost}), "defer")
        whole = {"whole": {"conditions": dict.fromkeys(names, True)}}
        self.assertEqual(run.decide({"quantum": {**almost, **whole}}), "continue research")

    def test_three_robots_leave_no_room_for_the_part_b_ratio(self):
        """Known before running: six assignments bound the classical budget, so depth 3 can never pass at n = 3."""
        best_case = {name: {"candidates_to_99": math.factorial(3)} for name in run.METHODS}
        for depth, success, passes in ((3, 1.0, False), (2, 0.99, True), (2, 0.985, False)):
            ratio = run.ratios([success], depth, [{"search": best_case}])
            self.assertEqual(run.within(ratio, "local_search"), passes, (depth, success))

    def test_partial_or_mismatched_receipts_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("a.json", "b.json")]
            rows = [
                [{"id": row.instance_id} for suite in run.load_evaluation(sizes).values() for row in suite]
                for sizes in (run.PART_A_SIZES, run.PART_B_SIZES)
            ]

            def write(first, second, tuning="same"):
                paths[0].write_text(json.dumps({"tuning_sha256": "same", "records": first}), encoding="utf-8")
                paths[1].write_text(json.dumps({"tuning_sha256": tuning, "records": second}), encoding="utf-8")

            for first, second in ((rows[0][:-1], rows[1]), (rows[0], rows[1][1:]), (rows[0], rows[1][:-1] + rows[1][:1])):
                write(first, second)
                with self.assertRaisesRegex(ValueError, "partial"):
                    run.score(*paths)
            write(*rows, tuning="other")
            with self.assertRaisesRegex(ValueError, "different tuning"):
                run.score(*paths)

    def test_all_stages_run_end_to_end_on_throwaway_data(self):
        """Sizes 5 and 6 stand in for 9 and 10, so no evaluation instance is read or scored here."""

        def throwaway(sizes):
            return {n: [small_instance(n, seed) for seed in (1, 2)][: 1 if n == 3 else 2] for n in sizes}

        small = {"PART_A_SIZES": (5, 6), "DEPTHS": (2,), "CX_ERRORS": (0.0, 1e-4), "TRAJECTORIES": 64}
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.multiple(run, load_evaluation=throwaway, **small),
            mock.patch.object(search, "SEARCHES", 25),
            redirect_stdout(io.StringIO()) as printed,
        ):
            paths = {name: Path(folder) / f"{name}.json" for name in ("tune", "part-a", "part-b", "score")}
            for stage in ("tune", "part-a", "part-b"):
                extra = ["--tuning", str(paths["tune"])] if stage != "tune" else []
                self.assertEqual(run.main([stage, "--out", str(paths[stage]), *extra]), 0)
            inputs = ["--part-a", str(paths["part-a"]), "--part-b", str(paths["part-b"])]
            self.assertEqual(run.main(["score", "--out", str(paths["score"]), *inputs]), 0)
            stored = {name: json.loads(path.read_bytes()) for name, path in paths.items()}
            self.assertEqual(
                run.summarize(stored["part-a"]["records"], stored["part-b"]["records"]), stored["score"]["summary"]
            )
        self.assertIn("Decision rule outcome: defer", printed.getvalue())  # Part B cannot pass at n = 3
        for stage, sizes in (("part-a", (5, 6)), ("part-b", (3, 4))):
            instances = [instance for suite in throwaway(sizes).values() for instance in suite]
            for instance, record in zip(instances, stored[stage]["records"], strict=True):
                costs = problem.assignment_costs(instance, problem.permutation_states(instance.n))
                self.assertEqual((record["n"], record["optimum"]), (instance.n, int(costs.min())))
                self.assertEqual({row["objective"] for row in record["exact"].values()}, {record["optimum"]})
                self.assertEqual(set(record["quantum"]), {"frozen-n8/p2", "linear-extrap/p2"})
                for method in run.METHODS:
                    self.assertIn(record["search"][method]["candidates_to_99"], range(1, len(costs) + 1))

    def test_cli_never_overwrites_output(self):
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder) / "existing.json"
            existing.write_text("keep", encoding="utf-8")
            for stage in ("tune", "part-a", "part-b", "score"):
                for arguments in ([stage, "--out", str(existing)], [stage], [stage, "--out", f"{folder}/no/x.json"]):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                        run.main(arguments)
                    self.assertEqual(raised.exception.code, 2)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")



def noise_cell(summary: dict, name: str, n: int, *setting) -> dict:
    """``setting`` is (with state preparation, CX error, readout error)."""
    return run.pick(summary["quantum"][name]["part_b"][str(n)]["noise"], *setting)


def report_tables(summary: dict) -> list[str]:
    """Results tables for EXP-003.md, generated from the receipts so the report cannot drift from them."""
    quantum, classical = summary["quantum"], summary["classical"]
    labels = {"local_search": "local search", "tabu": "tabu search"}

    def table(header: list[str], rows: list[list[str]]) -> str:
        return "\n".join("| " + " | ".join(row) + " |" for row in (header, ["---"] * len(header), *rows))

    def seconds(value: float) -> str:
        return f"{1000 * value:.2g} ms" if value < 0.1 else f"{value:.2g} s" if value < 10 else f"{value:.0f} s"

    part_a, part_b = [], []
    for name, entry in quantum.items():
        part_a.append([f"`{name}`"])
        for cell in (entry["part_a"][str(n)] for n in run.PART_A_SIZES):
            part_a[-1].append(f"{cell['median_shots']:,.0f}")
            for method in run.METHODS:
                low, high = cell["ratio"][method]["interval_95"]
                part_a[-1].append(f"{cell['ratio'][method]['median']:.2f} [{low:.2f}, {high:.2f}]")
        part_b.append([f"`{name}`"])
        for n in run.PART_B_SIZES:
            cell = noise_cell(summary, name, n, True, run.PRIMARY_CX_ERROR, run.PRIMARY_READOUT_ERROR)
            part_b[-1].append(f"{100 * cell['feasible_rate']:.1f}%")
            part_b[-1] += [f"{cell['ratio'][method]['median']:.2f}" for method in run.METHODS]

    def header(sizes: tuple[int, ...], first: str) -> list[str]:
        return [f"n = {n}, {what}" for n in sizes for what in (first, *labels.values())]

    valid, bound = [], []
    for n, depth in itertools.product(run.PART_B_SIZES, run.DEPTHS):
        name, readout = f"{BEST_PROTOCOL}/p{depth}", run.PRIMARY_READOUT_ERROR
        for prepare, label in ((False, "layers only"), (True, "with preparation")):
            cells = [noise_cell(summary, name, n, prepare, error, readout) for error in run.CX_ERRORS]
            rates = [f"{100 * cell['feasible_rate']:.1f}%" for cell in cells]
            valid.append([f"n = {n}, p = {depth}, {label}", f"{cells[0]['median_cx']:,.0f}", *rates])
        sweeps = [[noise_cell(summary, name, n, True, e, r) for e in run.CX_ERRORS[1:]] for r in run.READOUT_ERRORS]
        for label, cells, key in (
            ("bound", sweeps[0], "check_5_survival"),
            ("gate errors", sweeps[0], "optimum_kept"),
            ("gate and readout errors", sweeps[1], "optimum_kept"),
        ):
            bound.append([f"n = {n}, p = {depth}, {label}", *(f"{100 * cell[key]:.1f}%" for cell in cells)])

    sizes = [str(n) for n in (*run.PART_B_SIZES, *run.PART_A_SIZES)]
    reference = [
        [f"{label.capitalize()}, assignments", *(f"{classical[n][method]:,g}" for n in sizes)]
        for method, label in labels.items()
    ]
    for solver, label in (("enumeration", "Enumeration"), ("highs", "HiGHS"), ("cpsat", "CP-SAT")):
        rows = [classical[n][solver] for n in sizes]
        times = [f"{seconds(row['median_time_s'])} ({seconds(row['median_cpu_s'])})" for row in rows]
        reference.append([f"{label}, wall time (CPU time)", *times])
        if solver != "enumeration":
            proven = [f"{row['proven_optimal']} of {classical[n]['instances']}" for n, row in zip(sizes, rows)]
            reference.append([f"{label}, optimum proven in 60 s", *proven])
    errors = ["0", *(f"{error:.0e}".replace("e-0", "e-") for error in run.CX_ERRORS[1:])]
    return [
        table(["Median ratio [95% interval]", *header(run.PART_A_SIZES, "shots")], part_a),
        table(["At the target error rates", *header(run.PART_B_SIZES, "valid shots")], part_b),
        table(["Valid shots by CX error rate", "CX gates", *errors], valid),
        table(["Probability of the optimum kept, by CX error rate", *errors[1:]], bound),
        table(["Median per instance", *(f"n = {n}" for n in sizes)], reference),
    ]


def without_times(value):
    if isinstance(value, dict):
        return {key: without_times(item) for key, item in value.items() if key not in ("time_s", "cpu_s")}
    return [without_times(item) for item in value] if isinstance(value, list) else value


class ReceiptTests(unittest.TestCase):
    """The committed results must follow from the frozen inputs, and the report must match them.

    By default the replays recompute a sample. EXP003_FULL_REPLAY=1 recomputes every recorded number except
    solver timings, which takes hours.
    """

    full = os.environ.get("EXP003_FULL_REPLAY") == "1"

    @classmethod
    def setUpClass(cls):
        paths = {"tuning": run.TUNING_PATH, "part-a": run.PART_A_PATH, "part-b": run.PART_B_PATH, "score": RESULTS_PATH}
        cls.raw = {stage: path.read_bytes() for stage, path in paths.items()}
        cls.receipts = {stage: json.loads(raw) for stage, raw in cls.raw.items()}
        cls.tuning, cls.summary = cls.receipts["tuning"], cls.receipts["score"]["summary"]
        cls.report = (EXP_DIR.parent / "EXP-003.md").read_text(encoding="utf-8")

    def cases(self, sizes, sample: int):
        """(place within its size, instance, record); the place is part of every random seed."""
        records = {row["id"]: row for stage in ("part-a", "part-b") for row in self.receipts[stage]["records"]}
        for suite in run.load_evaluation(sizes).values():
            for index, instance in enumerate(suite[: None if self.full else sample]):
                yield index, instance, records[instance.instance_id]

    def assert_same(self, actual, expected, label=""):
        """Equal, except that floats may differ by the rounding seen between machines."""
        if isinstance(expected, dict):
            self.assertEqual(actual.keys(), expected.keys(), label)
            for key in expected:
                self.assert_same(actual[key], expected[key], f"{label}/{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected), label)
            for place, pair in enumerate(zip(actual, expected)):
                self.assert_same(*pair, f"{label}/{place}")
        elif isinstance(expected, float):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-12), (label, actual, expected))
        else:
            self.assertEqual(actual, expected, label)

    def test_report_cites_the_exact_inputs_and_outputs(self):
        digests = {stage: problem.sha256_bytes(raw) for stage, raw in self.raw.items()}
        for digest in (*digests.values(), run.INSTANCES_SHA256, run.UPSTREAM_TUNING_SHA256):
            self.assertIn(digest, self.report)
        folders = dict.fromkeys(run.SOURCE_FILES, EXP_DIR) | dict.fromkeys(run.UPSTREAM_FILES, run.EXP002_DIR)
        current = {name: problem.sha256_bytes((folder / name).read_bytes()) for name, folder in folders.items()}
        for stage, receipt in self.receipts.items():
            self.assertEqual((receipt["experiment_id"], receipt["stage"]), ("EXP-003", stage))
            source = receipt["provenance"]
            self.assertFalse(source["git_uncommitted_changes"], stage)
            self.assertIn(source["git_commit"], self.report)
            self.assertEqual(source["source_sha256"], current, stage)
            self.assertEqual(source["instances_sha256"], run.INSTANCES_SHA256)
            self.assertEqual(source["upstream_tuning_sha256"], run.UPSTREAM_TUNING_SHA256)
        for stage in ("part-a", "part-b"):
            self.assertEqual(self.receipts[stage]["tuning_sha256"], digests["tuning"])
        inputs = {"part_a": digests["part-a"], "part_b": digests["part-b"]}
        self.assertEqual(self.receipts["score"]["inputs_sha256"], inputs)

    def test_tabu_choice_follows_from_the_recorded_and_replayed_budgets(self):
        grid = self.tuning["tabu"]["grid"]
        self.assertEqual([{key: row[key] for key in ("tenure", "patience", "rule")} for row in grid], run.tabu_grid())
        for row in (self.tuning["local_search"], *grid):
            self.assertAlmostEqual(row["score"], float(np.mean(np.log(list(row["median_candidates"].values())))))
        best = min(range(len(grid)), key=lambda place: grid[place]["score"])
        self.assertEqual(self.tuning["tabu"]["chosen"], run.tabu_grid()[best])
        for n in problem.SIZES if self.full else problem.SIZES[:1]:
            budgets = [run.tuning_budgets((n, index)) for index in range(problem.TUNING_PER_SIZE)]
            recorded = [row["median_candidates"][str(n)] for row in (self.tuning["local_search"], *grid)]
            self.assertEqual(np.median(budgets, axis=0).tolist(), recorded)

    def test_summary_decision_and_tables_follow_from_the_records(self):
        records = [self.receipts[stage]["records"] for stage in ("part-a", "part-b")]
        self.assert_same(run.summarize(*records), self.summary)
        decision = run.decide(self.summary)
        self.assertEqual(self.receipts["score"]["decision_rule_outcome"], decision)
        self.assertTrue(f"- **Project decision:** {decision}\n" in self.report, decision)
        for table in report_tables(self.summary):
            self.assertTrue(table in self.report, f"not in the report:\n{table}")

    def test_numbers_in_the_text_follow_from_the_records(self):
        """The key sentences are rebuilt from the receipts, so the prose cannot drift from them either."""
        quantum, records = self.summary["quantum"], self.receipts["part-a"]["records"]
        best = quantum[BEST]
        local, tabu = ([best["part_a"][n]["ratio"][m]["median"] for n in ("9", "10")] for m in run.METHODS)
        noisy = [best["projection"][n]["measured"][0] for n in ("9", "10")]
        self.assertEqual([row["cx_error"] for row in noisy], [run.PRIMARY_CX_ERROR] * 2)
        noisy = [row["local_search"] for row in noisy]
        gates = [best["part_a"][n]["median_cx"] for n in ("9", "10")]

        def spread(key):
            tables = [entry["part_b"][n]["noise"] for entry in quantum.values() for n in ("3", "4")]
            values = [cell[key] for table in tables for cell in table if key in cell]
            return f"{min(values):.2f} to {max(values):.2f}"

        rows = [row for row in self.receipts["part-b"]["records"] if row["n"] == 3]
        perfect = [run.ratios([1.0] * len(rows), p, rows)["local_search"]["median"] for p in run.DEPTHS]
        self.assertGreater(min(perfect), run.base.MAX_CANDIDATE_RATIO)  # Part B was impossible to pass
        part_a = [cell for entry in quantum.values() for cell in entry["part_a"].values()]
        self.assertEqual({cell["ratio"]["tabu"]["instances_within"] for cell in part_a}, {0})  # none of 40 instances
        fewer = []
        for n in run.PART_A_SIZES:
            rows = [row for row in records if row["n"] == n]
            shots = [run.candidates_to_99(row["quantum"][BEST]["p_optimum"]) for row in rows]
            budgets = [row["search"]["tabu"]["candidates_to_99"] for row in rows]
            fewer.append(sum(4 * count < budget for count, budget in zip(shots, budgets)))
        self.assertEqual(fewer[0], fewer[1])
        found = {
            solver: sum(row["exact"][solver]["objective"] == row["optimum"] for row in records if row["n"] == 10)
            for solver in ("highs", "cpsat")
        }
        table_rows = [(n, depth) for n in run.PART_B_SIZES for depth in run.DEPTHS]
        larger = {
            error: sum(
                noise_cell(self.summary, f"{BEST_PROTOCOL}/p{depth}", n, True, error, run.PRIMARY_READOUT_ERROR)["optimum_kept"]
                < noise_cell(self.summary, f"{BEST_PROTOCOL}/p{depth}", n, True, error, 0.0)["check_5_survival"]
                for n, depth in table_rows
            )
            for error in run.CX_ERRORS[1:]
        }
        self.assertEqual(larger[run.CX_ERRORS[1]], len(table_rows))
        self.assertEqual(larger[run.CX_ERRORS[2]], 3)
        self.assertEqual(larger[run.CX_ERRORS[3]], 0)
        self.assertEqual(larger[run.CX_ERRORS[4]], 0)
        for phrase in (
            f"{local[0]:.2f} and {local[1]:.2f} against local search",
            f"{tabu[0]:.2f} and {tabu[1]:.2f} against tabu search",
            f"fewer candidates than tabu search on {fewer[0]} of the 20 instances at each size",
            f"{tabu[0] / 4:.2f} at `n = 9` and {tabu[1] / 4:.2f} at `n = 10`",  # one candidate per shot, not p + 1
            f"from {local[0]:.2f} to {noisy[0]:.1f} at `n = 9` and from {local[1]:.2f} to {noisy[1]:.0f} at `n = 10`",
            f"{gates[0]:,.0f} and {gates[1]:,.0f} CX gates",
            f"loss exponent {spread('optimum_loss_exponent')}",
            f"loss exponent {spread('feasible_loss_exponent')}",
            f"would score {perfect[0]:.2f} at `p = 2` and {perfect[1]:.2f} at `p = 3`",
            f"HiGHS found the optimum on {found['highs']} of 20 instances and CP-SAT on {found['cpsat']}",
            "larger than the bound at `1e-4` in every row of the table below and at `3e-4` in three of the four rows; from `8e-4` up the total stays smaller in every row",
        ):
            self.assertTrue(phrase in self.report, f"not in the report: {phrase}")

    def test_projection_includes_state_preparation_and_readout_error(self):
        """Recomputed from the raw records, because the report states what the projection covers."""
        projection = self.summary["quantum"][BEST]["projection"]
        depth = int(BEST.rsplit("p", 1)[1])
        cx_error, readout = run.PRIMARY_CX_ERROR, run.PRIMARY_READOUT_ERROR
        kept, gates = [], []
        for row in (r for r in self.receipts["part-b"]["records"] if r["n"] == 4):
            cells = row["quantum"][BEST]["cells"]
            noisy = next(c for c in cells if c["prepare"] and c["cx_error"] == cx_error)["p_optimum"][0]
            ideal = next(c for c in cells if c["prepare"] and c["cx_error"] == 0.0)["p_optimum"][0]
            kept.append(noisy / ideal)
            gates.append(row["quantum"][BEST]["cx_layers"] + circuit.preparation_cx(4))
        measured = float(np.median([run.loss_exponent(p, cx_error, g) for p, g in zip(kept, gates)]))
        self.assertAlmostEqual(measured, projection["exponent"], places=12)
        for n in run.PART_A_SIZES:
            rows = [row for row in self.receipts["part-a"]["records"] if row["n"] == n]
            for method in run.METHODS:
                projected = []
                for row in rows:
                    cell = row["quantum"][BEST]
                    gates_n = cell["cx_layers"] + circuit.preparation_cx(n)
                    decay = (1 - cx_error) ** (projection["exponent"] * gates_n) * (1 - readout) ** (n * n)
                    shots = run.candidates_to_99(cell["p_optimum"] * decay)
                    projected.append((depth + 1) * shots / row["search"][method]["candidates_to_99"])
                self.assertAlmostEqual(float(np.median(projected)), projection[str(n)]["measured"][0][method])
        for phrase in (
            "a CX error rate of `1e-4` and a readout error of `1e-3` would raise the ratio",
            "CX gates before state preparation, which the projection includes",
        ):
            self.assertTrue(phrase in self.report, f"not in the report: {phrase}")

    def test_both_noise_engines_agree_over_the_whole_run(self):
        check = self.summary["cross_check_n3"]
        self.assertEqual(check["comparisons"], 10 * 4 * 8 * 2)
        self.assertLess(abs(check["mean"]), 0.25)
        self.assertTrue(0.8 < check["root_mean_square"] < 1.2, check)
        self.assertLess(check["largest"], 5.0)

    def test_recorded_solutions_are_valid_and_optimal(self):
        for _, instance, record in self.cases(run.PART_B_SIZES + run.PART_A_SIZES, 20):
            for solver, solution in record["exact"].items():
                self.assertEqual(sorted(solution["tasks"]), list(range(instance.n)))
                self.assertEqual(problem.objective(instance, solution["tasks"]), solution["objective"])
                if solution["proven"]:
                    self.assertEqual(solution["objective"], record["optimum"], (record["id"], solver))
            self.assertIs(record["exact"]["enumeration"]["proven"], True)
            if instance.n < 10 or self.full:
                costs = problem.assignment_costs(instance, problem.permutation_states(instance.n))
                self.assertEqual(record["optimum"], int(costs.min()))

    def test_part_a_circuits_replay(self):
        for index, instance, record in self.cases(run.PART_A_SIZES if self.full else (9,), 1):
            replay = json.loads(json.dumps(run.run_extrapolated(instance, index, self.tuning["angles"])))
            self.assert_same(without_times(replay), without_times({key: record[key] for key in replay}), record["id"])

    def test_part_b_noise_replays(self):
        for index, instance, record in self.cases(run.PART_B_SIZES, 1):
            for place, (name, angles) in enumerate(self.tuning["angles"].items(), 1):
                if self.full or place == instance.n - 2:  # another configuration at each size
                    replay = run.noisy_cells((instance.n, index, place, name, angles[str(instance.n)]))
                    self.assert_same(without_times(replay), without_times(record["quantum"][name]), record["id"])

    def test_search_budgets_replay(self):
        for sizes, sample in ((run.PART_B_SIZES, 10), (run.PART_A_SIZES if self.full else (9,), 1)):
            for index, instance, record in self.cases(sizes, sample):
                replay = run.evaluation_budgets((instance.n, index, self.tuning["tabu"]["chosen"]))
                self.assertEqual(replay, record["search"], record["id"])


if __name__ == "__main__":
    unittest.main()
