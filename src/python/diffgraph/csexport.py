"""Затвердевший концепт-граф: исполнение на NumPy и экспорт в C++.

Формат — то же расширение ``diffgraph``, но с ``"mode": "concept"`` и
``"width"``. Отличия от битового графа:

* узел хранит не одно число, а вектор длины ``width``; все операции —
  поэлементные;
* входов у графа не ``width·каналы``, а ``каналы``: каждый входной узел несёт
  вектор. Поэтому ``n_inputs`` в JSON — число каналов, а не скаляров;
* выход считывается не как значение узла, а как **сходство** выходного вектора
  с вектором запроса: ``clamp(mean(out ⊙ query), 0, 1)``. Такой выход — число
  из ``[0, 1]``, то есть уверенность, а не бит.

Числа обязаны совпадать с C++ побитово (в пределах float32), поэтому
``simulate`` — прямая построчная копия ``executeConceptInto``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .concept import CONCEPT_TASKS, DEFAULT_CONF, DEFAULT_WIDTH, readout

FORMAT = "diffgraph"
VERSION = 1
MODE = "concept"

#: Базис концепт-графа. ``BIND`` — это ``SOFT_AND`` для векторов (±1-алгебра),
#: ``GATE`` — это ``THRESHOLD``, ``NEG`` — дополнение, ``BLEND`` — ``AVG``,
#: ``COPY`` — тождество.
CONCEPT_OPS: tuple[str, ...] = ("BIND", "BLEND", "NEG", "GATE", "COPY")

#: Унарные операции: второй источник не читается.
CONCEPT_UNARY = frozenset({"NEG", "GATE", "COPY"})

#: Наборы операций для экспериментов.
#:
#: ``affine`` добавлен на этапе 7. В ±1-алгебре ``BLEND(a, b) = (a + b) / 2``,
#: поэтому аффинная комбинация «A минус B плюс C» выражается через него только
#: с потерянными коэффициентами: ``BLEND(BLEND(A, C), NEG(B))`` даёт
#: ``A/4 + C/4 - B/2`` — слагаемые уже не равноправны, и «король − мужчина +
#: женщина» перестаёт быть той операцией, которую все имеют в виду. Поэтому
#: базис расширен двумя поэлементными операциями: ``PLUS(a, b) = a + b`` и
#: ``MINUS(a, b) = a - b``. Это ровно те же действия, что и у ``BLEND``, но без
#: деления пополам: они не меняют масштаб и остаются линейными по входам.
OP_SETS: dict[str, tuple[str, ...]] = {
    "soft": CONCEPT_OPS,
    "bind": ("BIND", "NEG"),
    "affine": CONCEPT_OPS + ("PLUS", "MINUS"),
}


def apply_concept(op: str, a: np.ndarray, b: np.ndarray, thr: float) -> np.ndarray:
    """Поэлементная семантика — копия ``applyConceptOp`` в C++."""
    if op == "BIND":
        return a * b
    if op == "BLEND":
        return 0.5 * (a + b)
    if op == "NEG":
        return -a
    if op == "GATE":
        return np.where(a >= thr, 1.0, -1.0).astype(np.float32)
    if op == "COPY":
        return a
    if op == "PLUS":
        return (a + b).astype(np.float32)
    if op == "MINUS":
        return (a - b).astype(np.float32)
    raise ValueError(f"операция {op!r} не определена в концепт-базисе")


def arity_of(op: str) -> int:
    return 1 if op in CONCEPT_UNARY else 2


@dataclass
class HardConceptGraph:
    """Дискретный концепт-граф: ровно то, что исполнит C++.

    Индексация как в битовом графе: ``0..n_channels-1`` — входные каналы,
    ``n_channels + j`` — узел ``j``. Значение слота — вектор ``[width]``.
    """

    task: str
    channels: tuple[str, ...]
    width: int
    ops: list[str] = field(default_factory=list)
    src: list[tuple[int, int]] = field(default_factory=list)
    out: list[int] = field(default_factory=list)
    thr: list[float] = field(default_factory=list)
    query_channel: int = 0
    n_concepts: int = DEFAULT_WIDTH - 1
    conf_grid: tuple[float, ...] = DEFAULT_CONF
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_nodes(self) -> int:
        return len(self.ops)

    @property
    def n_inputs(self) -> int:
        """Скалярных входов: каналы × ширина (как их видит движок)."""
        return self.n_channels * self.width

    @property
    def n_outputs(self) -> int:
        return len(self.out)

    # ------------------------------------------------------------------
    def simulate(self, x: np.ndarray) -> np.ndarray:
        """Исполнить на батче: ``x [N, n_channels, width]`` -> ``[N, n_out]``.

        Векторизовано по строкам, но строго в том же порядке операций, что и
        C++: значение узла зависит только от более ранних слотов.
        """
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x.reshape(x.shape[0], self.n_channels, self.width)
        vals: list[np.ndarray] = [x[:, c, :] for c in range(self.n_channels)]
        for j, op in enumerate(self.ops):
            a = vals[self.src[j][0]]
            b = vals[self.src[j][1]]
            vals.append(apply_concept(op, a, b, self.thr[j]).astype(np.float32))
        q = vals[self.query_channel]
        return np.stack([readout(vals[o], q) for o in self.out], axis=1)

    def confidence(self, x: np.ndarray) -> np.ndarray:
        return self.simulate(x)[:, 0]

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> "ConceptScore":
        pred = self.confidence(x)
        want = (np.asarray(y) >= 0.5)
        got = pred >= 0.5
        return ConceptScore(
            n=int(len(y)),
            correct=int((got == want).sum()),
            mae=float(np.abs(pred - y).mean()),
            max_err=float(np.abs(pred - y).max()),
            positive=int(want.sum()),
            predicted_positive=int(got.sum()),
        )

    # ------------------------------------------------------------------
    def reachable(self) -> list[int]:
        """Узлы, от которых зависит выход (в порядке вычисления)."""
        needed: set[int] = set()
        stack = list(self.out) + [self.query_channel]
        while stack:
            s = stack.pop()
            if s < self.n_channels or s in needed:
                continue
            needed.add(s)
            j = s - self.n_channels
            stack.extend(self.src[j])
        return sorted(needed)

    def pruned(self) -> "HardConceptGraph":
        """Выбросить узлы, не влияющие на выход, и перенумеровать индексы."""
        keep = self.reachable()
        if len(keep) == self.n_nodes:
            return self
        remap: dict[int, int] = {}
        for new, s in enumerate(keep):
            remap[s] = self.n_channels + new
        for c in range(self.n_channels):
            remap[c] = c
        ops, src, thr = [], [], []
        for s in keep:
            j = s - self.n_channels
            ops.append(self.ops[j])
            src.append((remap[self.src[j][0]], remap[self.src[j][1]]))
            thr.append(self.thr[j])
        return HardConceptGraph(
            task=self.task, channels=self.channels, width=self.width,
            ops=ops, src=src, out=[remap[o] for o in self.out], thr=thr,
            query_channel=self.query_channel, n_concepts=self.n_concepts,
            conf_grid=self.conf_grid, meta=dict(self.meta),
        )

    def text(self) -> str:
        names = list(self.channels)

        def nm(i: int) -> str:
            return names[i] if i < self.n_channels else f"n{i - self.n_channels}"

        lines = []
        for j, op in enumerate(self.ops):
            a = nm(self.src[j][0])
            if op in CONCEPT_UNARY:
                arg = f"{a} < {self.thr[j]:.3f}" if op == "GATE" else a
                lines.append(f"n{j} = {op}({arg})")
            else:
                lines.append(f"n{j} = {op}({a}, {nm(self.src[j][1])})")
        for o in self.out:
            lines.append(
                f"out = sim({nm(o)}, {nm(self.query_channel)})"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = [{"op": "INPUT"} for _ in range(self.n_channels)]
        for j, op in enumerate(self.ops):
            node: dict[str, Any] = {"op": op, "in": [self.src[j][0], self.src[j][1]]}
            if op == "GATE":
                node["thr"] = round(float(self.thr[j]), 6)
            nodes.append(node)
        return {
            "format": FORMAT,
            "version": VERSION,
            "mode": MODE,
            "task": self.task,
            "width": self.width,
            "n_inputs": self.n_channels,
            "n_outputs": self.n_outputs,
            "execution": "float",
            "channels": list(self.channels),
            "readout": {
                "query_channel": self.query_channel,
                "reduce": "mean",
                "outputs": list(self.out),
            },
            "nodes": nodes,
            "outputs": list(self.out),
            "dataset": {
                "schema": "logic-v1",
                "task": self.task,
                "width": self.width,
                "n_concepts": self.n_concepts,
                "conf_grid": [float(v) for v in self.conf_grid],
                "continuations": int(CONCEPT_TASKS[self.task].continuations),
            },
            "meta": dict(self.meta),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardConceptGraph":
        if data.get("mode") != MODE:
            raise ValueError("файл не в концепт-режиме")
        channels = tuple(data["channels"])
        nodes = data["nodes"]
        ops, src, thr = [], [], []
        for node in nodes:
            op = node["op"]
            if op == "INPUT":
                continue
            if op not in CONCEPT_OPS:
                raise ValueError(f"неизвестная концепт-операция: {op!r}")
            ops.append(op)
            src.append((int(node["in"][0]), int(node["in"][1])))
            thr.append(float(node.get("thr", 0.0)))
        ds = data.get("dataset", {})
        return cls(
            task=data["task"],
            channels=channels,
            width=int(data["width"]),
            ops=ops,
            src=src,
            out=[int(o) for o in data["outputs"]],
            thr=thr,
            query_channel=int(data["readout"]["query_channel"]),
            n_concepts=int(ds.get("n_concepts", data["width"] - 1)),
            conf_grid=tuple(float(v) for v in ds.get("conf_grid", DEFAULT_CONF)),
            meta=dict(data.get("meta", {})),
        )

    @classmethod
    def load(cls, path: Path) -> "HardConceptGraph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------
    def dataset(self, split: str = "full"):
        """Пересоздать таблицу, на которой проверялся граф."""
        task = CONCEPT_TASKS[self.task]
        return task.rows(split=split)

    def verify_dataset(self) -> None:
        """Проверить, что спецификация датасета согласована с графом."""
        task = CONCEPT_TASKS[self.task]
        if task.width != self.width:
            raise ValueError("ширина в графе не совпадает с задачей")
        if tuple(task.channels) != tuple(self.channels):
            raise ValueError("каналы в графе не совпадают с задачей")
        if task.query_channel != self.query_channel:
            raise ValueError("канал запроса не совпадает с задачей")


@dataclass
class ConceptScore:
    n: int
    correct: int
    mae: float
    max_err: float
    positive: int
    predicted_positive: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def solved(self) -> bool:
        return self.correct == self.n and self.mae < 1e-4
