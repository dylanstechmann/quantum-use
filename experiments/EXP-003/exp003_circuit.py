"""Gate-level circuits for EXP-003: the EXP-002 swap-mixer QAOA written with CX and one-qubit gates.

Qubit ``robot * n + task`` holds one robot-task entry and qubit ``n * n`` is the mixer ancilla. Bit q
of a basis-state index is qubit q. A circuit is a list of blocks. Each block lists its gates and may
name a shortcut with the same effect, which the trajectory simulator uses where no error occurs. A
block may also be split into parts, so that an error only needs the gates of the part it falls in.

Gates: ("cx", control, target), ("x", q), ("h", q), ("p", q, a) = diag(1, exp(i*a)), ("ry", q, a).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Iterable, NamedTuple

import numpy as np

from exp002_ansatz import cost_scale
from exp002_problem import Instance, candidate_pairs, round_robin

Gate = tuple[Any, ...]


class Block(NamedTuple):
    gates: tuple[Gate, ...]
    shortcut: tuple[Any, ...] | None = None
    parts: tuple[Any, ...] = ()  # blocks whose gates, in order, are exactly ``gates``


def join(parts: Iterable[Block], shortcut: tuple[Any, ...]) -> Block:
    parts = tuple(parts)
    return Block(tuple(gate for part in parts for gate in part.gates), shortcut, parts)


def toffoli(a: int, b: int, target: int) -> tuple[Gate, ...]:
    """Textbook Toffoli: six CX and nine one-qubit gates."""
    t = math.pi / 4
    return (
        ("h", target),
        ("cx", b, target),
        ("p", target, -t),
        ("cx", a, target),
        ("p", target, t),
        ("cx", b, target),
        ("p", target, -t),
        ("cx", a, target),
        ("p", b, t),
        ("p", target, t),
        ("h", target),
        ("cx", a, b),
        ("p", a, t),
        ("p", b, -t),
        ("cx", a, b),
    )


def fredkin(control: int, a: int, b: int) -> Block:
    """Controlled exchange of qubits a and b: eight CX, as counted in EXP-002."""
    return Block((("cx", b, a), *toffoli(control, a, b), ("cx", b, a)), ("exchange", control, a, b, 1))


def preparation_blocks(n: int) -> list[Block]:
    """Uniform superposition of all n! assignments from the all-zero state, without an ancilla.

    Robots 0..k-1 already share tasks 0..k-1 in every order. Robot k starts on task k, its entry is
    split evenly over tasks 0..k, and the robot that held the chosen task takes task k instead. This
    uses O(n**3) gates, like Theorem 4 of Bartschi and Eidenbenz (2020), but is not their circuit.
    """
    blocks = [Block((("x", robot * n + robot),)) for robot in range(n)]
    for k in range(1, n):
        source = k * n + k
        for task in range(k):
            target, half = k * n + task, math.asin(1.0 / math.sqrt(k + 1 - task))
            blocks.append(
                Block(
                    (
                        ("ry", target, half),
                        ("cx", source, target),
                        ("ry", target, -half),
                        ("cx", source, target),
                        ("cx", target, source),
                    )
                )
            )
        for task, robot in itertools.product(range(k), range(k)):
            blocks.append(fredkin(k * n + task, robot * n + task, robot * n + k))
    return blocks


def bit_table(bits: int) -> np.ndarray:
    """Every bit string of the given length, shape (2**bits, bits), with bit q in column q."""
    return (np.arange(1 << bits)[:, None] >> np.arange(bits)) & 1


def cost_block(instance: Instance, gamma: float) -> Block:
    """exp(-i * gamma * cost / cost_scale): two CX per nonzero product and one phase gate per qubit."""
    n, scale = instance.n, cost_scale(instance)
    linear, pair = instance.linear.ravel(), instance.pair
    angles = -gamma / scale * (linear + pair.sum(axis=1) / 2)
    gates: list[Gate] = [("p", qubit, float(angle)) for qubit, angle in enumerate(angles)]
    for a, b in candidate_pairs(n):
        if pair[a, b]:
            gates += [("cx", a, b), ("p", b, float(gamma / scale * pair[a, b] / 2)), ("cx", a, b)]
    bits = bit_table(n * n)
    costs = bits @ linear + ((bits @ pair) * bits).sum(axis=1) // 2
    return Block(tuple(gates), ("phase", np.exp(-1j * gamma / scale * costs)))


def exchange_rotation(n: int, i: int, j: int, beta: float) -> Block:
    """exp(i * beta * S_ij) up to a global phase, where S_ij exchanges the task registers of robots i and j."""
    ancilla, registers = n * n, (i * n, j * n, (1 << n) - 1)
    exchange = join(
        (fredkin(ancilla, i * n + task, j * n + task) for task in range(n)), ("exchange", ancilla, *registers)
    )
    hadamard, phase = Block((("h", ancilla),)), Block((("p", ancilla, -2.0 * beta),))
    parts = (hadamard, exchange, hadamard, phase, hadamard, exchange, hadamard)
    return join(parts, ("rotate", ancilla, *registers, beta))


def qaoa_blocks(instance: Instance, params: np.ndarray, prepare: bool) -> list[Block]:
    """The whole circuit; without ``prepare`` it must start in the uniform superposition of assignments."""
    n, depth = instance.n, len(params) // 2
    blocks = preparation_blocks(n) if prepare else []
    for gamma, mixer_angle in zip(params[:depth], params[depth:]):
        blocks.append(cost_block(instance, float(gamma)))
        for i, j in itertools.chain.from_iterable(round_robin(n)):
            blocks.append(exchange_rotation(n, i, j, float(mixer_angle) / n))
    return blocks


def gate_counts(blocks: Iterable[Block]) -> tuple[int, int]:
    """Number of (CX, one-qubit) gates."""
    kinds = [gate[0] == "cx" for block in blocks for gate in block.gates]
    return sum(kinds), len(kinds) - sum(kinds)


def preparation_cx(n: int) -> int:
    """CX count of the state preparation: three per split and eight per controlled exchange."""
    return 3 * (n * (n - 1) // 2) + 8 * ((n - 1) * n * (2 * n - 1) // 6)
