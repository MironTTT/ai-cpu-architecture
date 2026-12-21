"""Benchmark tasks for topology learning.

parity4 has no local signal, add2/add8 need carries, maj4 is the soft case.
Train/test share one full table: the goal is an exact algorithm, not generalization.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Task:
    """Task spec: input/output counts and how the answer is computed."""

    name: str
    n_inputs: int
    n_outputs: int
    description: str

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        raise NotImplementedError

    def table(self) -> tuple[np.ndarray, np.ndarray]:
        """Full truth table: X [2^n, n_in], Y [2^n, n_out] (int32).

        Row ``r`` is the number ``r`` in bits, LSB first (``x[r, i]`` is bit
        ``i``) -- the same numbering as C++ (``(m >> i) & 1``), so row order is
        identical.
        """
        xs: list[tuple[int, ...]] = []
        ys: list[list[int]] = []
        for bits in itertools.product((0, 1), repeat=self.n_inputs):
            xs.append(bits)
            ys.append(self.evaluate(bits))
        return (
            np.asarray(xs, dtype=np.int32),
            np.asarray(ys, dtype=np.int32),
        )

    @property
    def n_examples(self) -> int:
        return 1 << self.n_inputs


@dataclass(frozen=True)
class Parity(Task):
    """Parity of n bits: 1 if the number of ones is odd."""

    n_bits: int = 4

    def __init__(self, n_bits: int = 4) -> None:
        object.__setattr__(self, "name", f"parity{n_bits}")
        object.__setattr__(self, "n_inputs", n_bits)
        object.__setattr__(self, "n_outputs", 1)
        object.__setattr__(self, "description", f"parity of {n_bits} bits (XOR of all inputs)")
        object.__setattr__(self, "n_bits", n_bits)

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        acc = 0
        for b in bits:
            acc ^= b
        return [acc]


@dataclass(frozen=True)
class AddN(Task):
    """Sum of two n-bit numbers.

    Inputs ``a0..a(n-1) b0..b(n-1)``, LSB first; outputs ``s0..s(n)`` (n+1 bits).
    """

    n_bits: int = 2

    def __init__(self, n_bits: int = 2) -> None:
        object.__setattr__(self, "name", f"add{n_bits}")
        object.__setattr__(self, "n_inputs", 2 * n_bits)
        object.__setattr__(self, "n_outputs", n_bits + 1)
        object.__setattr__(
            self,
            "description",
            f"addition of two {n_bits}-bit numbers "
            f"({2 * n_bits} inputs -> {n_bits + 1} outputs)",
        )
        object.__setattr__(self, "n_bits", n_bits)

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        n = self.n_bits
        a = sum(int(bit) << i for i, bit in enumerate(bits[:n]))
        b = sum(int(bit) << i for i, bit in enumerate(bits[n:]))
        s = a + b
        return [(s >> k) & 1 for k in range(n + 1)]

    def table(self) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized variant: 65536 rows for add8.

        Calling ``evaluate`` per row on 65536 rows takes seconds and happens on
        every candidate evaluation, so rows are built with NumPy arrays.
        """
        n = 1 << self.n_inputs
        rows = np.arange(n, dtype=np.int64)
        x = ((rows[:, None] >> np.arange(self.n_inputs, dtype=np.int64)[None, :]) & 1).astype(np.int32)

        weights = np.int64(1) << np.arange(self.n_bits, dtype=np.int64)
        a = x[:, : self.n_bits].astype(np.int64) @ weights
        b = x[:, self.n_bits :].astype(np.int64) @ weights
        s = a + b

        y = ((s[:, None] >> np.arange(self.n_outputs, dtype=np.int64)[None, :]) & 1).astype(np.int32)
        return x, y


@dataclass(frozen=True)
class Majority(Task):
    """Soft majority: 1 if the mean of the inputs is >= 0.5.

    Kept as the "soft" case: its short form ``THRESHOLD(AVG(AVG(a,b), AVG(c,d)))``
    has probability-valued nodes (0, 0.25, 0.5, 0.75, 1) that the integer C++
    executor cannot represent. Hard gates solve it too, but longer.
    """

    n_bits: int = 4

    def __init__(self, n_bits: int = 4) -> None:
        object.__setattr__(self, "name", f"maj{n_bits}")
        object.__setattr__(self, "n_inputs", n_bits)
        object.__setattr__(self, "n_outputs", 1)
        object.__setattr__(
            self,
            "description",
            f"majority of {n_bits} bits (1 if the mean of the inputs >= 0.5)",
        )
        object.__setattr__(self, "n_bits", n_bits)

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        return [1 if 2 * sum(int(b) for b in bits) >= self.n_bits else 0]


TASKS: dict[str, Task] = {
    "parity4": Parity(4),
    "add2": AddN(2),
    "add8": AddN(8),
    "maj4": Majority(4),
}


def get_task(name: str) -> Task:
    try:
        return TASKS[name]
    except KeyError:
        raise SystemExit(
            f"Unknown task: {name!r}. Available: {', '.join(sorted(TASKS))}"
        ) from None
