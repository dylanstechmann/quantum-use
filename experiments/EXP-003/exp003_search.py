"""Classical searches for EXP-003, both counting each distinct scored assignment once.

``local_search_scored`` is the no-repeat search of EXP-002 robustness check 1. ``tabu_scored`` follows
the robust tabu search of Taillard (1991, https://doi.org/10.1016/S0167-8191(05)80147-4) with two
changes: tenures cycle through a fixed schedule instead of being drawn at random, and a walk that stops
improving restarts from an assignment that has not been scored. Assignments are row numbers of
``exp002_problem.permutation_states``.
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from exp002_problem import permutation_states, round_robin, swap_table

SEARCHES = 2000  # seeded searches per instance and method


class Neighbours:
    """Assignments one exchange away, in the EXP-002 pair order; rows are read only when needed."""

    def __init__(self, n: int):
        self.n, self.table, self.states = n, swap_table(n), permutation_states(n)
        self.pairs = tuple(itertools.chain.from_iterable(round_robin(n)))

    def __getitem__(self, state: int) -> list[int]:
        return self.table[:, state].tolist()


def random_starts(rng: np.random.Generator, count: int) -> Iterator[int]:
    """Endless uniform draws. Searches skip scored ones, which leaves a uniform draw from the rest."""
    while True:
        yield from rng.integers(count, size=32).tolist()


def local_search_scored(
    values: Sequence[int], optimum: int, neighbours: Any, starts: Iterable[int], rule: str
) -> int:
    """Same count as ``robustness.distinct_scored``, without recomputing the minimum for every search."""
    seen: set[int] = set()
    for start in starts:
        if start in seen:
            continue
        seen.add(start)
        if values[start] == optimum:
            return len(seen)
        current: int | None = start
        while current is not None:
            following, lowest = None, values[current]
            for neighbour in neighbours[current]:
                value = values[neighbour]
                if neighbour not in seen:
                    seen.add(neighbour)
                    if value == optimum:
                        return len(seen)
                if value < lowest:
                    following, lowest = neighbour, value
                    if rule == "first":
                        break
            current = following
    raise ValueError("the starts did not cover every assignment")


def tenures(n: int, factor: float) -> tuple[int, ...]:
    """Taillard's range of 0.9 to 1.1 times the tabu list size, visited in order instead of at random."""
    low, high = max(1, round(0.9 * factor * n)), max(1, round(1.1 * factor * n))
    return tuple(range(low, high + 1))


def tabu_scored(
    values: Sequence[int], optimum: int, neighbours: Neighbours, starts: Iterable[int], setting: dict[str, Any]
) -> int:
    """Distinct assignments scored by restarted tabu search, up to and including the first optimum.

    A move is tabu while both robots would return to tasks they gave up within the current tenure,
    unless it beats the best cost of this walk. The walk takes the cheapest allowed move, or the first
    improving one under the ``first`` rule, and restarts after ``patience * n`` steps without a new best.
    """
    n, seen = neighbours.n, set()
    schedule, patience, first = tenures(n, setting["tenure"]), setting["patience"] * n, setting["rule"] == "first"
    for start in starts:
        if start in seen:
            continue
        seen.add(start)
        if values[start] == optimum:
            return len(seen)
        current, record = start, values[start]
        tasks = neighbours.states[start].tolist()
        free_from = [[0] * n for _ in range(n)]  # first step at which a robot may take a task back
        step = last_gain = 0
        while step - last_gain < patience:
            step += 1
            move, lowest = None, None
            for (i, j), neighbour in zip(neighbours.pairs, neighbours[current]):
                value = values[neighbour]
                if neighbour not in seen:
                    seen.add(neighbour)
                    if value == optimum:
                        return len(seen)
                if value >= record and free_from[i][tasks[j]] > step and free_from[j][tasks[i]] > step:
                    continue
                if lowest is None or value < lowest:
                    move, lowest = (i, j, neighbour), value
                    if first and value < values[current]:
                        break
            if move is None:
                break  # every exchange is tabu
            i, j, current = move
            until = step + 1 + schedule[step % len(schedule)]
            free_from[i][tasks[i]] = free_from[j][tasks[j]] = until
            tasks[i], tasks[j] = tasks[j], tasks[i]
            if lowest < record:
                record, last_gain = lowest, step
    raise ValueError("the starts did not cover every assignment")


def budget_99(counts: Sequence[int]) -> int:
    """Budget within which 99% of the searches have scored an optimum."""
    return int(np.percentile(counts, 99, method="inverted_cdf"))
