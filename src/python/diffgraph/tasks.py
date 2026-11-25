"""Задачи, на которых проверяется обучение топологии.

Набор растёт вместе с проектом:

* ``parity4`` — чётность 4 бит: у функции нет локального признака, XOR нужно
  собрать в цепочку или дерево.
* ``add2`` — сложение двух 2-битных чисел: требует переноса, то есть
  AND-условий между разрядами.
* ``add8`` — сложение двух 8-битных чисел: 16 входов, 9 выходов, 65 536 строк.
  Полный перебор всё ещё возможен, но это уже проверка масштабирования: ручной
  перебор соседства в дискретной добивке здесь на порядки дороже, чем на
  16 строках.
* ``maj4`` — большинство из 4 бит. Задача оставлена специально как «мягкая»:
  её естественная запись — среднее плюс порог (``AVG`` и ``THRESHOLD``), а
  значения таких узлов выходят за пределы {0, 1}. Жёсткие вентили её тоже
  решают, но длиннее.

И train, и test — одна и та же полная таблица: задача не про обобщение на новые
примеры, а про то, найден ли точный алгоритм.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Task:
    """Описание задачи: сколько входов/выходов и как считается ответ."""

    name: str
    n_inputs: int
    n_outputs: int
    description: str

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        raise NotImplementedError

    def table(self) -> tuple[np.ndarray, np.ndarray]:
        """Полная таблица истинности: X [2^n, n_in], Y [2^n, n_out] (int32).

        Строка ``r`` — это число ``r``, записанное по битам: ``x[r, i]`` — бит
        ``i``. Та же нумерация используется в C++ (``(m >> i) & 1``), поэтому
        порядок строк в Python и в C++ совпадает.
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
    """Чётность n бит: 1, если единиц нечётное число."""

    n_bits: int = 4

    def __init__(self, n_bits: int = 4) -> None:
        object.__setattr__(self, "name", f"parity{n_bits}")
        object.__setattr__(self, "n_inputs", n_bits)
        object.__setattr__(self, "n_outputs", 1)
        object.__setattr__(self, "description", f"чётность {n_bits} бит (XOR всех входов)")
        object.__setattr__(self, "n_bits", n_bits)

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        acc = 0
        for b in bits:
            acc ^= b
        return [acc]


@dataclass(frozen=True)
class AddN(Task):
    """Сложение двух n-битных чисел.

    Входы:  ``a0 a1 .. a(n-1) b0 b1 .. b(n-1)`` — младшие разряды первыми.
    Выходы: ``s0 .. s(n)`` — n+1 бит суммы.
    """

    n_bits: int = 2

    def __init__(self, n_bits: int = 2) -> None:
        object.__setattr__(self, "name", f"add{n_bits}")
        object.__setattr__(self, "n_inputs", 2 * n_bits)
        object.__setattr__(self, "n_outputs", n_bits + 1)
        object.__setattr__(
            self,
            "description",
            f"сложение двух {n_bits}-битных чисел "
            f"({2 * n_bits} входов -> {n_bits + 1} выходов)",
        )
        object.__setattr__(self, "n_bits", n_bits)

    def evaluate(self, bits: tuple[int, ...]) -> list[int]:
        n = self.n_bits
        a = sum(int(bit) << i for i, bit in enumerate(bits[:n]))
        b = sum(int(bit) << i for i, bit in enumerate(bits[n:]))
        s = a + b
        return [(s >> k) & 1 for k in range(n + 1)]

    def table(self) -> tuple[np.ndarray, np.ndarray]:
        """Векторизованная версия базовой: для add8 это 65 536 строк.

        Построчный вызов ``evaluate`` на 65 536 строках занимает секунды и
        делается на каждой оценке кандидата, поэтому здесь всё считается
        массивами NumPy.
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
    """Мягкое большинство: 1, если среднее входов не меньше 0.5.

    На битах это «хотя бы половина единиц». Настоящая причина, по которой
    задача здесь: её короткая запись — ``THRESHOLD(AVG(AVG(a,b), AVG(c,d)))``,
    то есть узлы, которые считают вероятности, а не биты. Значения внутри
    такого графа — 0, 0.25, 0.5, 0.75, 1, и целочисленный исполнитель C++ их
    в принципе не умеет.
    """

    n_bits: int = 4

    def __init__(self, n_bits: int = 4) -> None:
        object.__setattr__(self, "name", f"maj{n_bits}")
        object.__setattr__(self, "n_inputs", n_bits)
        object.__setattr__(self, "n_outputs", 1)
        object.__setattr__(
            self,
            "description",
            f"большинство из {n_bits} бит (1, если среднее входов >= 0.5)",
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
            f"Неизвестная задача: {name!r}. Доступны: {', '.join(sorted(TASKS))}"
        ) from None
