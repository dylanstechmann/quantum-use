"""Two independent noisy simulators for the EXP-003 circuits, plus readout error.

``exact_distribution`` evolves the exact density matrix and is used at n = 3 (10 qubits).
``Trajectories`` samples Pauli errors gate by gate and is used at n = 4 (17 qubits). It stores only
nonzero amplitudes, so its state is exact but far smaller than 2**17.

Noise model: after every CX, one of the 15 non-identity two-qubit Paulis with total probability
``error``; after every one-qubit gate, X, Y or Z with total probability ``error / 10``. That makes
``(1 - error)**G`` the chance that G CX gates are all error-free, as in EXP-002 check 5. Each measured
qubit is then misread with a fixed probability. The ancilla is never measured.
"""

from __future__ import annotations

import cmath
import math
from bisect import bisect_right
from functools import lru_cache
from typing import Any, Iterator, Sequence

import numpy as np

from exp003_circuit import Block, Gate

MAX_QUBITS = 17  # n = 4: sixteen problem qubits and the ancilla
ONE_QUBIT_FRACTION = 0.1
PRUNE = 1e-12  # amplitudes below this are rounding residue of exact cancellations

State = tuple[np.ndarray, np.ndarray]  # basis-state indices (all distinct) and their amplitudes


def one_qubit_matrix(gate: Gate) -> np.ndarray:
    if gate[0] == "h":
        return np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    if gate[0] == "ry":
        c, s = math.cos(gate[2] / 2.0), math.sin(gate[2] / 2.0)
        return np.array([[c, -s], [s, c]])
    raise ValueError(f"unknown gate: {gate}")


def flip_readout(values: np.ndarray, error: float) -> np.ndarray:
    """Independent symmetric bit flips on a vector over bit strings.

    The channel is symmetric, so this maps true to observed probabilities, and it also maps the
    indicator of a set of outcomes to the chance that each true outcome is read as one of them.
    """
    bits = int(values.size).bit_length() - 1
    out = values.astype(float).reshape((2,) * bits)
    for axis in range(bits):
        out = (1.0 - error) * out + error * np.flip(out, axis)
    return out.reshape(-1)


# --- Exact density matrix ----------------------------------------------------------------------
#
# A density matrix is stored as its real coefficients Tr(P * rho) over all Pauli strings P, one axis of
# length 4 (I, X, Y, Z) per qubit. Gates are then real matrices and Pauli noise only shrinks coefficients.

PAULIS = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
FUSED_QUBITS = 3


def gate_qubits(gate: Gate) -> tuple[int, ...]:
    return gate[1:3] if gate[0] == "cx" else gate[1:2]


def gate_unitary(gate: Gate) -> np.ndarray:
    """Matrix of a gate on its own qubits, first listed qubit most significant."""
    if gate[0] == "cx":
        return np.eye(4)[[0, 1, 3, 2]]
    if gate[0] == "x":
        return PAULIS[1]
    if gate[0] == "p":
        return np.diag([1.0, cmath.exp(1j * gate[2])])
    return one_qubit_matrix(gate)


def noisy_transfer(gate: Gate, error: float) -> np.ndarray:
    """Pauli transfer matrix of one gate followed by its depolarizing error."""
    unitary, count = gate_unitary(gate), len(gate_qubits(gate))
    paulis = PAULIS if count == 1 else np.array([np.kron(a, b) for a in PAULIS for b in PAULIS])
    moved = unitary @ paulis @ unitary.conj().T
    transfer = np.einsum("aij,bji->ab", paulis, moved).real / 2**count
    rate = error if count == 2 else error * ONE_QUBIT_FRACTION
    transfer[1:] *= 1.0 - rate * 4**count / (4**count - 1)  # every string but the identity shrinks
    return transfer


def _contract(matrix: np.ndarray, array: np.ndarray, axes: list[int]) -> np.ndarray:
    """Apply a matrix to some axes of length 4; those axes come first in the result."""
    count = len(axes)
    return np.tensordot(matrix.reshape((4,) * (2 * count)), array, axes=(list(range(count, 2 * count)), axes))


@lru_cache(maxsize=512)
def fused_transfer(gates: tuple[Gate, ...], qubits: tuple[int, ...], error: float) -> np.ndarray:
    """Exact product of the noisy gates of a group, on the listed qubits only."""
    size = len(qubits)
    total, order = np.eye(4**size).reshape((4,) * size + (-1,)), list(qubits)
    for gate in gates:
        axes = [order.index(qubit) for qubit in gate_qubits(gate)]
        total = _contract(noisy_transfer(gate, error), total, axes)
        order = [*gate_qubits(gate), *(qubit for qubit in order if qubit not in gate_qubits(gate))]
    return total.transpose([order.index(qubit) for qubit in qubits] + [size]).reshape(4**size, 4**size)


def fused_groups(blocks: list[Block]) -> Iterator[tuple[tuple[int, ...], tuple[Gate, ...]]]:
    """Runs of consecutive gates that touch at most FUSED_QUBITS qubits."""
    qubits: tuple[int, ...] = ()
    group: list[Gate] = []
    for gate in (gate for block in blocks for gate in block.gates):
        joined = tuple(dict.fromkeys((*qubits, *gate_qubits(gate))))
        if len(joined) > FUSED_QUBITS:
            yield qubits, tuple(group)
            joined, group = gate_qubits(gate), []
        qubits = joined
        group.append(gate)
    if group:
        yield qubits, tuple(group)


def exact_distribution(qubits: int, stages: Sequence[tuple[list[Block], float]]) -> np.ndarray:
    """Outcome probabilities of all qubits but the highest, starting from the all-zero state.

    ``stages`` lists (blocks, CX error) pairs, so an ideal state preparation can precede a noisy circuit.
    """
    state = np.zeros((4,) * qubits)
    state[np.ix_(*[[0, 3]] * qubits)] = 1.0  # |0><0| has coefficient 1 on every string of I and Z
    order = list(range(qubits))
    for blocks, error in stages:
        for touched, gates in fused_groups(blocks):
            local = {qubit: place for place, qubit in enumerate(touched)}  # renamed, so equal groups share a matrix
            renamed = tuple(
                (gate[0], *(local[qubit] for qubit in gate_qubits(gate)), *gate[1 + len(gate_qubits(gate)) :])
                for gate in gates
            )
            transfer = fused_transfer(renamed, tuple(range(len(touched))), error)
            state = _contract(transfer, state, [order.index(qubit) for qubit in touched])
            order = [*touched, *(qubit for qubit in order if qubit not in touched)]
    state = state.transpose([order.index(qubit) for qubit in reversed(range(qubits))])
    signs = np.array([[1.0, 1.0], [1.0, -1.0]]) / 2.0
    probabilities = state[0][np.ix_(*[[0, 3]] * (qubits - 1))]  # identity on the highest qubit traces it out
    for _ in range(qubits - 1):
        probabilities = np.tensordot(probabilities, signs, axes=(0, 0))
    return probabilities.reshape(-1)


# --- Pauli trajectories on stored amplitudes ---------------------------------------------------

_PLACE = np.full(1 << MAX_QUBITS, -1)  # scratch: position of each stored basis state, reset after use


def _mix(state: State, partners: np.ndarray, own: Any, across: Any, new: Any) -> State:
    """Set a(x) to own * a(x) + across * a(partner of x), adding partners that were not stored yet.

    ``new`` is the factor from a(x) to an added partner. The factors are scalars or arrays over x.
    """
    keys, amplitudes = state
    _PLACE[keys] = np.arange(len(keys))
    place = _PLACE[partners]
    _PLACE[keys] = -1
    absent = np.flatnonzero(place < 0)
    held = amplitudes[place]
    held[absent] = 0.0
    mixed = own * amplitudes + across * held
    if not len(absent):
        return keys, mixed
    factor = new if np.isscalar(new) else new[absent]
    return np.concatenate([keys, partners[absent]]), np.concatenate([mixed, factor * amplitudes[absent]])


def apply_gate(state: State, gate: Gate) -> State:
    keys, amplitudes = state
    kind, qubit = gate[0], gate[1]
    if kind == "cx":
        return keys ^ (((keys >> qubit) & 1) << gate[2]), amplitudes
    if kind == "x":
        return keys ^ (1 << qubit), amplitudes
    bit = (keys >> qubit) & 1
    if kind == "p":
        return keys, amplitudes * np.array([1.0, cmath.exp(1j * gate[2])])[bit]
    matrix = one_qubit_matrix(gate)
    keys, amplitudes = _mix(state, keys ^ (1 << qubit), matrix[bit, bit], matrix[bit, 1 - bit], matrix[1 - bit, bit])
    keep = amplitudes.real**2 + amplitudes.imag**2 > PRUNE**2
    return keys[keep], amplitudes[keep]


def apply_shortcut(state: State, shortcut: tuple[Any, ...]) -> State:
    """Effect of an error-free block in one step."""
    keys, amplitudes = state
    if shortcut[0] == "phase":
        table = shortcut[1]
        return keys, amplitudes * table[keys & (len(table) - 1)]
    control, a, b, mask = shortcut[1:5]
    differ, on = ((keys >> a) ^ (keys >> b)) & mask, (keys >> control) & 1
    if shortcut[0] == "exchange":  # exchange the bits under the mask at a and b where the control is 1
        differ &= -on
        return keys ^ (differ << a) ^ (differ << b), amplitudes
    beta = shortcut[5]  # rotate: exp(i * beta * S), or its inverse where the ancilla is 1
    phase = cmath.exp(-1j * beta)
    across = 1j * phase * math.sin(beta) * (1 - 2 * on)
    return _mix(state, keys ^ (differ << a) ^ (differ << b), phase * math.cos(beta), across, across)


def apply_pauli(state: State, qubits: Sequence[int], code: int) -> State:
    """Pauli error numbered in base 4, one digit per qubit (0 I, 1 X, 2 Y, 3 Z), up to a global phase."""
    keys, amplitudes = state
    for qubit in reversed(qubits):
        code, digit = divmod(code, 4)
        if digit in (2, 3):
            amplitudes = amplitudes * (1 - 2 * ((keys >> qubit) & 1))
        if digit in (1, 2):
            keys = keys ^ (1 << qubit)
    return keys, amplitudes


def evolve(state: State, blocks: Sequence[Block], begin: int = 0, errors: dict[int, int] | None = None) -> State:
    """Run blocks whose first gate is number ``begin``; ``errors`` maps gate numbers to Pauli codes."""
    errors = errors or {}
    for block in blocks:
        end = begin + len(block.gates)
        if block.shortcut and not any(begin <= number < end for number in errors):
            state = apply_shortcut(state, block.shortcut)
        elif block.parts:
            state = evolve(state, block.parts, begin, errors)
        else:
            for number, gate in enumerate(block.gates, begin):
                state = apply_gate(state, gate)
                if number in errors:
                    state = apply_pauli(state, gate_qubits(gate), errors[number])
        begin = end
    return state


class Trajectories:
    """One circuit with its error-free states saved, so a run can start at the first block with an error.

    ``weights`` has one row per reported quantity and one column per outcome of the problem qubits.
    """

    def __init__(self, blocks: Sequence[Block], start: State, weights: np.ndarray):
        self.blocks, self.weights = blocks, weights
        self.saved, self.begins = [start], [0]
        for block in blocks:
            self.saved.append(evolve(self.saved[-1], [block]))
            self.begins.append(self.begins[-1] + len(block.gates))
        kinds = [gate[0] for block in blocks for gate in block.gates]
        self.two = [number for number, kind in enumerate(kinds) if kind == "cx"]
        self.one = [number for number, kind in enumerate(kinds) if kind != "cx"]
        self.ideal = self.measure(self.saved[-1])

    def measure(self, state: State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Outcomes, their probabilities, and the reported quantities of one final state."""
        outcomes = state[0] & (self.weights.shape[1] - 1)
        probabilities = state[1].real ** 2 + state[1].imag ** 2
        return outcomes, probabilities, self.weights[:, outcomes] @ probabilities

    def run(self, error: float, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean and standard error of each quantity, and the mean outcome distribution, over ``count`` runs."""
        two_hits = rng.binomial(len(self.two), error, size=count)
        one_hits = rng.binomial(len(self.one), error * ONE_QUBIT_FRACTION, size=count)
        values = np.empty((count, len(self.weights)))
        distribution = np.zeros(self.weights.shape[1])
        for shot, hits in enumerate(zip(two_hits.tolist(), one_hits.tolist())):
            outcomes, probabilities, values[shot] = self.ideal if not any(hits) else self._noisy(hits, rng)
            np.add.at(distribution, outcomes, probabilities)
        return values.mean(axis=0), values.std(axis=0, ddof=1) / math.sqrt(count), distribution / count

    def _noisy(self, hits: tuple[int, int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One run with the given numbers of CX and one-qubit errors at distinct random gates."""
        errors: dict[int, int] = {}
        for numbers, count, paulis in ((self.two, hits[0], 15), (self.one, hits[1], 3)):
            chosen = rng.choice(len(numbers), size=count, replace=False)
            errors.update(zip((numbers[spot] for spot in chosen), rng.integers(1, paulis + 1, size=count).tolist()))
        first = bisect_right(self.begins, min(errors)) - 1
        return self.measure(evolve(self.saved[first], self.blocks[first:], self.begins[first], errors))
