"""Структурные графы: собраны руками, а не найдены обучением.

Зачем это здесь
---------------
Дифференцируемое обучение ищет *топологию*, но не обязано быть единственным
способом её получить. На `add8` чистый градиент не сходится (см.
`docs/differentiable_graph.md`), а дискретная добивка перебором соседства на
65 536 строках не влезает в разумное время. Поэтому для проверки C++-движка
на настоящем масштабе структура собирается явно — ровно так же, как граф
умножения на первом этапе проекта.

Это не подмена эксперимента: обучение честно прогоняется и его результат
честно записан. Здесь только то, что должно попасть в C++ как эталон.
"""

from __future__ import annotations

from collections.abc import Callable

from .export import HardGraph


def ripple_adder(n_bits: int = 8) -> HardGraph:
    """Каскадный сумматор (ripple-carry) на ``n_bits`` полных сумматоров.

    Входы: ``0 .. n_bits-1`` — биты ``a``, ``n_bits .. 2*n_bits-1`` — биты ``b``,
    младшие разряды первыми (так же, как их подаёт таблица задачи).

    Выходы: ``n_bits + 1`` бит суммы, младший первым.

    Младший разряд — полусумматор (перенос на входе равен нулю), остальные —
    полные сумматоры::

        t     = a ^ b
        s     = t ^ carry
        carry = (a & b) | (t & carry)

    Узлов: ``2 + 5*(n_bits-1)``, все бинарные, поэтому рёбер вдвое больше.
    """
    if n_bits < 1:
        raise ValueError("n_bits должен быть >= 1")

    n_inputs = 2 * n_bits
    ops: list[str] = []
    src: list[tuple[int, int]] = []
    thr: list[float] = []

    def emit(op: str, a: int, b: int) -> int:
        ops.append(op)
        src.append((a, b))
        thr.append(0.5)   # у жёстких узлов порог не используется
        return n_inputs + len(ops) - 1

    # младший бит: полусумматор
    s0 = emit("XOR", 0, n_bits)
    carry = emit("AND", 0, n_bits)
    outputs = [s0]

    for i in range(1, n_bits):
        a, b = i, n_bits + i
        t = emit("XOR", a, b)                 # a ^ b
        outputs.append(emit("XOR", t, carry))  # s = a ^ b ^ carry
        c_ab = emit("AND", a, b)              # a & b
        c_tc = emit("AND", t, carry)          # (a ^ b) & carry
        carry = emit("OR", c_ab, c_tc)        # перенос в следующий разряд

    outputs.append(carry)   # старший бит суммы

    return HardGraph(
        task=f"add{n_bits}",
        n_inputs=n_inputs,
        n_outputs=n_bits + 1,
        ops=ops,
        src=src,
        outputs=outputs,
        thr=thr,
        meta={"source": "structural", "structure": "ripple-carry adder"},
    )


#: Имя задачи -> как собрать её структурный граф.
STRUCTURAL: dict[str, Callable[[], HardGraph]] = {
    "add8": ripple_adder,
}
