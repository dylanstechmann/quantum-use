"""Exact noiseless simulation of two constraint-preserving QAOA circuits for EXP-002.

Both circuits use one qubit per robot-task entry (n*n qubits) and never leave a small set of
basis states, so only those amplitudes are stored:

``swap``  starts in the uniform superposition of all n! one-to-one assignments. Each mixer
          gate is exp(+i*b*S_rs), where S_rs exchanges the task registers of robots r and s.
          Every sample satisfies every constraint.
``xy``    starts with one W state per robot (n**n basis states with one task per robot). Each
          mixer gate is exp(+i*b*(XX+YY)/2) on two task qubits of one robot. Two robots can
          still pick the same task, so an objective penalty discourages that.

The mixers are ordered products of these gates, not approximations of a summed Hamiltonian,
so the simulated circuit is exactly the one whose gates are counted. With the positive sign,
small positive angles follow the adiabatic direction for minimization.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np

from exp002_problem import Instance, assignment_costs, candidate_pairs, permutation_states, round_robin, swap_table

MIXERS = ("swap", "xy")
CX_PER_ZZ = 2
CX_PER_XY = 2
CX_PER_FREDKIN = 8  # two CX around a six-CX Toffoli


@lru_cache(maxsize=None)
def one_task_per_robot_states(n: int) -> np.ndarray:
    """All n**n task tuples in row-major order, shape (n**n, n)."""
    return np.indices((n,) * n).reshape(n, -1).T


@lru_cache(maxsize=None)
def task_conflicts(n: int) -> np.ndarray:
    """Sum over tasks of (number of robots on the task - 1)**2; zero only for valid assignments."""
    states = one_task_per_robot_states(n)
    return sum(((states == task).sum(axis=1) - 1) ** 2 for task in range(n))


def cost_scale(instance: Instance) -> float:
    """Cheap estimate of the objective's spread over random assignments, used to normalize angles.

    It combines the exact variance of the linear part with the pair weights treated as
    independent, and needs only the input data, never an enumeration or a solution.
    """
    n = instance.n
    centred = instance.linear - instance.linear.mean(0) - instance.linear.mean(1)[:, None] + instance.linear.mean()
    linear = float((centred**2).sum()) / (n - 1)
    pairs = float((np.triu(instance.pair).astype(float) ** 2).sum()) / (n * (n - 1))
    return math.sqrt(linear + pairs)


def xy_row_unitary(n: int, beta: float) -> np.ndarray:
    """One robot's mixer in its one-hot basis: the ordered product of two-qubit XY gates."""
    unitary = np.eye(n, dtype=complex)
    c, s = math.cos(beta), 1j * math.sin(beta)
    for i, j in itertools.chain.from_iterable(round_robin(n)):
        unitary[[i, j]] = c * unitary[[i, j]] + s * unitary[[j, i]]
    return unitary


class Ansatz:
    """One instance prepared for one mixer. ``params`` holds p cost angles, then p mixer angles."""

    def __init__(self, instance: Instance, mixer: str, penalty: int = 0):
        self.instance, self.mixer, self.n = instance, mixer, instance.n
        if mixer == "swap":
            self.states = permutation_states(self.n)
            self.costs = assignment_costs(instance, self.states)
            self.feasible = np.ones(len(self.costs), bool)
            energy = self.costs
        elif mixer == "xy":
            self.states = one_task_per_robot_states(self.n)
            conflicts = task_conflicts(self.n)
            self.costs = assignment_costs(instance, self.states)
            self.feasible = conflicts == 0
            energy = self.costs + penalty * conflicts
        else:
            raise ValueError(f"Unknown mixer: {mixer}")
        self.optimum = int(self.costs[self.feasible].min())
        self.optimal = self.feasible & (self.costs == self.optimum)
        self.scaled_energy = energy / cost_scale(instance)

    def _mix(self, psi: np.ndarray, beta: float) -> np.ndarray:
        """Apply one mixer layer; ``psi`` may be overwritten."""
        if self.mixer == "swap":
            c, s = math.cos(beta), 1j * math.sin(beta)
            exchanged = np.empty_like(psi)
            for partner in swap_table(self.n):
                np.take(psi, partner, out=exchanged, mode="clip")
                exchanged *= s
                psi *= c
                psi += exchanged
            return psi
        unitary = xy_row_unitary(self.n, beta)
        for _ in range(self.n):  # each pass mixes the leading robot, then rotates it to the back
            psi = (unitary @ psi.reshape(self.n, -1)).T.reshape(-1)
        return psi

    def probabilities(self, params: np.ndarray) -> np.ndarray:
        depth = len(params) // 2
        psi = np.full(len(self.costs), 1.0 / math.sqrt(len(self.costs)), dtype=complex)
        for gamma, mixer_angle in zip(params[:depth], params[depth:]):
            psi = self._mix(psi * np.exp(-1j * gamma * self.scaled_energy), mixer_angle / self.n)
        return psi.real**2 + psi.imag**2

    def expected_energy(self, params: np.ndarray) -> float:
        return float(self.probabilities(params) @ self.scaled_energy)


def two_qubit_gates(instance: Instance, mixer: str, depth: int) -> int:
    """CX count of the cost and mixer layers with textbook decompositions, excluding state preparation.

    A register swap rotation uses one ancilla and two controlled register swaps, each made of
    n Fredkin gates. No cancellation, routing, or hardware-native gate is assumed.
    """
    n, robot_pairs = instance.n, instance.n * (instance.n - 1) // 2
    products = sum(1 for a, b in candidate_pairs(n) if instance.pair[a, b])
    if mixer == "swap":
        layer = CX_PER_ZZ * products + robot_pairs * 2 * n * CX_PER_FREDKIN
    else:
        layer = CX_PER_ZZ * (products + n * robot_pairs) + CX_PER_XY * n * robot_pairs
    return depth * layer
