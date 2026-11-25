"""Затвердевание обученного графа и экспорт в формат C++-движка.

Здесь нет PyTorch: на вход приходит уже дискретная структура (списки индексов),
на выходе — либо JSON для C++, либо симуляция (целочисленная или float).

Два режима исполнения
---------------------
``execution: "int"`` — все узлы жёсткие, значения остаются в {0, 1}, C++ считает
побитово. Это точная арифметика, и её можно сверить с целочисленной
симуляцией один в один.

``execution: "float"`` — в графе есть хотя бы один вероятностный узел
(``AVG``, ``SOFT_NOT``, ``THRESHOLD`` и т.п.). Значения выходят за пределы
{0, 1}, поэтому C++ обязан считать на ``float``. Жёсткие узлы в этом режиме
исполняются своими полиномиальными формами — на битах они дают тот же
результат, что и побитовые.

Формат JSON (``format: "diffgraph"``)
-------------------------------------
::

    {
      "format": "diffgraph", "version": 1,
      "task": "parity4",
      "n_inputs": 4, "n_outputs": 1,
      "execution": "int",
      "nodes": [
        {"op": "INPUT"}, {"op": "INPUT"}, {"op": "INPUT"}, {"op": "INPUT"},
        {"op": "XOR", "in": [0, 1]},
        {"op": "THRESHOLD", "in": [3], "thr": 0.5},
        ...
      ],
      "outputs": [6],
      "meta": {...}
    }

Узлы идут в топологическом порядке, поэтому ``in`` — это просто индексы более
ранних узлов, ровно как ``Node::in[]`` в C++.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .model import ALL_OPS, HARD_OPS, SOFT_OPS, UNARY_OPS

FORMAT = "diffgraph"
VERSION = 1


def apply_int(op: str, a: int, b: int) -> int:
    """Целочисленная семантика операции — точная копия switch в executeInto().

    Любое расхождение здесь означает, что обученный граф в C++ будет вести
    себя иначе, поэтому эта функция используется и для проверки при экспорте.
    """
    if op == "AND":
        return a & b
    if op == "OR":
        return a | b
    if op == "XOR":
        return a ^ b
    if op == "NAND":
        return 1 - (a & b)
    if op == "ADD":
        return a + b
    if op == "MUL":
        return a * b
    if op == "COPY":
        return a
    raise ValueError(f"операция {op!r} не исполняется целочисленно")


def apply_float(op: str, a: float, b: float, thr: float = 0.5) -> float:
    """Семантика на ``float`` — копия executeFloatInto() в C++.

    Жёсткие операции считаются своими полиномиальными формами: на битах они
    дают ровно булев результат, а на числах из [0, 1] — гладкое продолжение.
    """
    if op in ("AND", "SOFT_AND", "MUL"):
        return a * b
    if op in ("OR", "SOFT_OR"):
        return a + b - a * b
    if op in ("XOR", "SOFT_XOR"):
        return a + b - 2.0 * a * b
    if op == "NAND":
        return 1.0 - a * b
    if op == "ADD":
        return a + b
    if op == "COPY":
        return a
    if op == "SOFT_NOT":
        return 1.0 - a
    if op == "AVG":
        return 0.5 * (a + b)
    if op == "THRESHOLD":
        return 1.0 if a >= thr else 0.0
    raise ValueError(f"неизвестная операция: {op!r}")


def arity_of(op: str) -> int:
    return 1 if op in UNARY_OPS else 2


@dataclass
class HardGraph:
    """Дискретный граф: то, что реально исполнит C++.

    Индексация: ``0 .. n_inputs-1`` — входы задачи, ``n_inputs + j`` — узел ``j``.
    """

    task: str
    n_inputs: int
    n_outputs: int
    ops: list[str] = field(default_factory=list)
    src: list[tuple[int, int]] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)
    thr: list[float] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    # ---------- построение ----------
    @classmethod
    def from_structure(
        cls,
        task: str,
        n_inputs: int,
        n_outputs: int,
        src: Sequence[Sequence[int]],
        ops: Sequence[int],
        outputs: Sequence[int],
        meta: dict[str, Any] | None = None,
        op_names: Sequence[str] = HARD_OPS,
        thr: Sequence[float] | None = None,
    ) -> "HardGraph":
        names = [str(op_names[int(i)]) for i in ops]
        if thr is None:
            thr = [0.5] * len(names)
        return cls(
            task=task,
            n_inputs=n_inputs,
            n_outputs=n_outputs,
            ops=names,
            src=[(int(a), int(b)) for a, b in src],
            outputs=[int(o) for o in outputs],
            thr=[float(t) for t in thr][: len(names)],
            meta=dict(meta or {}),
        )

    @property
    def n_nodes(self) -> int:
        return len(self.ops)

    @property
    def execution(self) -> str:
        """``"float"``, если в графе есть хоть один вероятностный узел."""
        return "float" if any(op in SOFT_OPS for op in self.ops) else "int"

    @property
    def is_soft(self) -> bool:
        return self.execution == "float"

    def threshold(self, j: int) -> float:
        return self.thr[j] if j < len(self.thr) else 0.5

    # ---------- анализ ----------
    def is_valid_dag(self) -> bool:
        for j, (a, b) in enumerate(self.src):
            node = self.n_inputs + j
            if not (0 <= a < node):
                return False
            if arity_of(self.ops[j]) == 2 and not (0 <= b < node):
                return False
        for o in self.outputs:
            if not (0 <= o < self.n_inputs + self.n_nodes):
                return False
        return True

    def edge_count(self) -> int:
        return sum(arity_of(op) for op in self.ops)

    def simulate(self, inputs: Sequence[int]) -> list[int]:
        """Прогон на целых числах — то же, что сделает C++."""
        vals = [int(v) for v in inputs]
        for j, op in enumerate(self.ops):
            a, b = self.src[j]
            vals.append(apply_int(op, vals[a], vals[b]))
        return [vals[o] for o in self.outputs]

    def simulate_float(self, inputs: Sequence[float]) -> list[float]:
        """Прогон на float — то же, что сделает float-путь C++."""
        vals = [float(v) for v in inputs]
        for j, op in enumerate(self.ops):
            a, b = self.src[j]
            vals.append(apply_float(op, vals[a], vals[b], self.threshold(j)))
        return [vals[o] for o in self.outputs]

    def simulate_all(self, x: np.ndarray) -> np.ndarray:
        """Все строки сразу, векторизованно: ``X [N, n_in]`` -> ``[N, n_out]``.

        Нужно для add8: построчная симуляция 65 536 строк на каждой оценке
        кандидата занимала бы секунды.
        """
        vals: list[np.ndarray] = [x[:, i].astype(np.int64) for i in range(self.n_inputs)]
        for op, (a, b) in zip(self.ops, self.src):
            va, vb = vals[a], vals[b]
            if op == "AND":
                v = va & vb
            elif op == "OR":
                v = va | vb
            elif op == "XOR":
                v = va ^ vb
            elif op == "NAND":
                v = 1 - (va & vb)
            elif op == "ADD":
                v = va + vb
            elif op == "MUL":
                v = va * vb
            elif op == "COPY":
                v = va
            else:
                raise ValueError(f"операция {op!r} не исполняется целочисленно")
            vals.append(v)
        return np.stack([vals[o] for o in self.outputs], axis=1)

    def simulate_all_nodes(self, x: np.ndarray) -> np.ndarray:
        """Значения ВСЕХ узлов на всех строках: ``[N, n_inputs + n_nodes]``."""
        vals: list[np.ndarray] = [x[:, i].astype(np.int64) for i in range(self.n_inputs)]
        for op, (a, b) in zip(self.ops, self.src):
            va, vb = vals[a], vals[b]
            if op == "AND":
                v = va & vb
            elif op == "OR":
                v = va | vb
            elif op == "XOR":
                v = va ^ vb
            elif op == "NAND":
                v = 1 - (va & vb)
            elif op == "ADD":
                v = va + vb
            elif op == "MUL":
                v = va * vb
            elif op == "COPY":
                v = va
            else:
                raise ValueError(f"операция {op!r} не исполняется целочисленно")
            vals.append(v)
        return np.stack(vals, axis=1)

    def simulate_all_float(self, x: np.ndarray) -> np.ndarray:
        """Все строки сразу на float32 — зеркало executeFloatInto()."""
        vals: list[np.ndarray] = [x[:, i].astype(np.float32) for i in range(self.n_inputs)]
        for j, (op, (a, b)) in enumerate(zip(self.ops, self.src)):
            va, vb = vals[a], vals[b]
            t = np.float32(self.threshold(j))
            if op in ("AND", "SOFT_AND", "MUL"):
                v = va * vb
            elif op in ("OR", "SOFT_OR"):
                v = va + vb - va * vb
            elif op in ("XOR", "SOFT_XOR"):
                v = va + vb - np.float32(2.0) * va * vb
            elif op == "NAND":
                v = np.float32(1.0) - va * vb
            elif op == "ADD":
                v = va + vb
            elif op == "COPY":
                v = va
            elif op == "SOFT_NOT":
                v = np.float32(1.0) - va
            elif op == "AVG":
                v = np.float32(0.5) * (va + vb)
            elif op == "THRESHOLD":
                v = (va >= t).astype(np.float32)
            else:
                raise ValueError(f"неизвестная операция: {op!r}")
            vals.append(v)
        return np.stack([vals[o] for o in self.outputs], axis=1)

    def with_output_threshold(self, thr: float = 0.5) -> "HardGraph":
        """Обернуть выход мягкого графа в явный узел ``THRESHOLD``.

        Мягкий граф выдаёт **вероятность**, а не бит. Бит получается сравнением
        с порогом, и этот порог лучше сделать узлом графа, чем неявным
        соглашением загрузчика: тогда решение видно в структуре, его можно
        обучать и его исполняет C++.

        На значениях из [0, 1] замена ``x >= 0.5`` на ``THRESHOLD(x)``
        ничего не меняет, поэтому точность сохраняется.
        """
        if not self.is_soft:
            return self

        g = HardGraph(
            task=self.task,
            n_inputs=self.n_inputs,
            n_outputs=self.n_outputs,
            ops=list(self.ops),
            src=list(self.src),
            outputs=list(self.outputs),
            thr=list(self.thr),
            meta=dict(self.meta),
        )
        for o in range(g.n_outputs):
            node = g.outputs[o]
            idx = node - g.n_inputs
            if idx >= 0 and g.ops[idx] == "THRESHOLD":
                continue
            g.ops.append("THRESHOLD")
            g.src.append((node, 0))
            g.thr.append(float(thr))
            g.outputs[o] = g.n_inputs + len(g.ops) - 1
        return g

    def pruned(self) -> "HardGraph":
        """Отрезать узлы, недостижимые из выходов.

        Обучение часто оставляет «мусорные» узлы, которые никто не читает.
        Они стоят такта на каждом примере, поэтому перед экспортом убираются.
        Индексы входов при этом не меняются.
        """
        reach: set[int] = set(self.outputs)
        for j in range(self.n_nodes - 1, -1, -1):
            node = self.n_inputs + j
            if node in reach:
                a, b = self.src[j]
                reach.add(a)
                if arity_of(self.ops[j]) == 2:
                    reach.add(b)

        kept = [j for j in range(self.n_nodes) if self.n_inputs + j in reach]
        remap: dict[int, int] = {i: i for i in range(self.n_inputs)}
        for new_j, j in enumerate(kept):
            remap[self.n_inputs + j] = self.n_inputs + new_j

        new_src: list[tuple[int, int]] = []
        for j in kept:
            a, b = self.src[j]
            # У унарной операции второй слот не читается и может указывать на
            # узел, которого уже нет в отрезанном графе.
            ra = remap[a]
            rb = remap[b] if arity_of(self.ops[j]) == 2 else 0
            new_src.append((ra, rb))

        return HardGraph(
            task=self.task,
            n_inputs=self.n_inputs,
            n_outputs=self.n_outputs,
            ops=[self.ops[j] for j in kept],
            src=new_src,
            outputs=[remap[o] for o in self.outputs],
            thr=[self.threshold(j) for j in kept],
            meta=dict(self.meta),
        )

    def describe(self) -> str:
        def name(idx: int) -> str:
            return f"in{idx}" if idx < self.n_inputs else f"n{idx}"

        lines = []
        for j, (op, (a, b)) in enumerate(zip(self.ops, self.src)):
            if arity_of(op) == 1:
                arg = f"{name(a)} < {self.threshold(j):.4f}" if op == "THRESHOLD" else name(a)
                lines.append(f"n{self.n_inputs + j} = {op}({arg})")
            else:
                lines.append(f"n{self.n_inputs + j} = {op}({name(a)}, {name(b)})")
        lines += [f"out{o} = {name(i)}" for o, i in enumerate(self.outputs)]
        return "\n".join(lines)

    # ---------- сериализация ----------
    def to_dict(self) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = [{"op": "INPUT"} for _ in range(self.n_inputs)]
        for j, (op, (a, b)) in enumerate(zip(self.ops, self.src)):
            node: dict[str, Any] = {"op": op}
            node["in"] = [a] if arity_of(op) == 1 else [a, b]
            if op == "THRESHOLD":
                node["thr"] = round(self.threshold(j), 6)
            nodes.append(node)
        return {
            "format": FORMAT,
            "version": VERSION,
            "task": self.task,
            "n_inputs": self.n_inputs,
            "n_outputs": self.n_outputs,
            "execution": self.execution,
            "nodes": nodes,
            "outputs": list(self.outputs),
            "meta": dict(self.meta),
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HardGraph":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"это не {FORMAT}-файл: {path}")

        ops: list[str] = []
        src: list[tuple[int, int]] = []
        thr: list[float] = []
        for node in data["nodes"]:
            op = node["op"]
            if op == "INPUT":
                continue
            if op not in ALL_OPS:
                raise ValueError(f"неизвестная операция: {op!r}")
            ops.append(op)
            ins = node.get("in", [])
            a = int(ins[0]) if ins else 0
            b = int(ins[1]) if len(ins) > 1 else 0
            src.append((a, b))
            thr.append(float(node.get("thr", 0.5)))

        return cls(
            task=data["task"],
            n_inputs=int(data["n_inputs"]),
            n_outputs=int(data["n_outputs"]),
            ops=ops,
            src=src,
            outputs=[int(o) for o in data["outputs"]],
            thr=thr,
            meta=dict(data.get("meta", {})),
        )
