"""Дифференцируемый граф: узлы, «мягкие» операции и выбор структуры.

Идея
----
Жёсткий граф из C++-движка — это набор узлов, у каждого из которых есть тип
операции и два входных индекса. Здесь то же самое, но:

* вместо конкретной операции у узла вектор логитов ``op_logits[j]`` на все
  допустимые операции;
* вместо конкретных входов — логиты ``src_logits[j, k]`` на все источники
  (входы задачи + все предыдущие узлы);
* вместо конкретного выхода — логиты ``out_logits[o]`` на все узлы.

Из логитов Gumbel-Softmax сэмплирует one-hot вектор. Пока температура высокая
и включён режим ``hard=False``, это мягкая смесь («вероятности»), а к концу
обучения температура падает и выбор становится жёстким. В режиме ``hard=True``
вперёд идёт уже настоящий дискретный граф, а градиент — через
straight-through estimator, поэтому обучается ровно то, что потом исполнит C++.

Два семейства операций
----------------------
``HARD_OPS`` — булев базис. Значения остаются в {0, 1}, поэтому граф можно
экспортировать в целочисленный C++-исполнитель и там проверять побитово.

``SOFT_OPS`` — вероятностный базис. Узлы принимают числа из [0, 1] и возвращают
числа из [0, 1]: это вероятности, а не биты. ``AVG`` считает среднее,
``SOFT_NOT`` — дополнение, ``THRESHOLD`` превращает вероятность в решение.
Такие значения уже нельзя исполнить целочисленно, поэтому для них в C++ есть
отдельный путь на ``float``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Порядок обязан совпадать с opFromName() в src/cpp/graph_evolve.cpp.
ALL_OPS: tuple[str, ...] = (
    # жёсткий булев базис
    "AND", "OR", "XOR", "NAND", "ADD", "MUL", "COPY",
    # вероятностный базис
    "SOFT_AND", "SOFT_OR", "SOFT_XOR", "SOFT_NOT", "AVG", "THRESHOLD",
)

#: Операции по умолчанию — только жёсткие: так воспроизводятся результаты
#: parity4/add2, полученные до появления мягких узлов.
OPS: tuple[str, ...] = ALL_OPS

HARD_OPS: tuple[str, ...] = ALL_OPS[:7]
SOFT_OPS: tuple[str, ...] = ALL_OPS[7:]

#: Унарные операции: второй источник не читается.
UNARY_OPS = frozenset({"COPY", "SOFT_NOT", "THRESHOLD"})

#: Операции, которым нужен собственный порог.
THRESHOLD_OPS = frozenset({"THRESHOLD"})

#: Индексы операций, которые считаются «арифметическими» и могут вывести
#: значение за пределы [0, 1]. Используется только для диагностики.
ARITH_OPS = frozenset({"ADD", "MUL"})

_THR_IDX = ALL_OPS.index("THRESHOLD")


def op_values(
    a: torch.Tensor,
    b: torch.Tensor,
    thr: torch.Tensor | float = 0.5,
    ste: bool = False,
) -> torch.Tensor:
    """Все операции сразу: ``a, b`` формы ``[B]`` -> ``[B, 13]``.

    Это гладкие продолжения вентилей (полиномы над вещественными числами). На
    входах 0/1 они дают ровно булев результат, а между 0 и 1 — непрерывную
    интерполяцию, по которой считается градиент:

    ========== ========================= ==========================
    опер.      гладкая форма             на битах
    ========== ========================= ==========================
    AND        ``a*b``                   0/1, как вентиль И
    OR         ``a+b-a*b``               0/1, как вентиль ИЛИ
    XOR        ``a+b-2*a*b``             0/1, как исключающее ИЛИ
    NAND       ``1-a*b``                 0/1, как И-НЕ
    ADD        ``a+b``                   настоящее сложение
    MUL        ``a*b``                   произведение
    COPY       ``a``                     тождество
    SOFT_AND   ``a*b``                   произведение вероятностей
    SOFT_OR    ``a+b-a*b``               дизъюнкция вероятностей
    SOFT_XOR   ``a+b-2*a*b``             «одно из двух» для вероятностей
    SOFT_NOT   ``1-a``                   дополнение вероятности
    AVG        ``(a+b)/2``               среднее (вероятность остаётся в [0,1])
    THRESHOLD  ``[a >= thr]``            порог, см. ниже
    ========== ========================= ==========================

    ``THRESHOLD`` — единственная разрывная операция, поэтому её градиент идёт
    через straight-through: вперёд подставляется ступенька, назад — сигмоида
    ``sigmoid((a - thr) * 8)``. Порог ``thr`` обучается вместе со структурой.
    """
    ab = a * b

    if ste:
        soft = torch.sigmoid((a - thr) * 8.0)
        thr_v = (a >= thr).to(a.dtype) + soft - soft.detach()
    else:
        thr_v = (a >= thr).to(a.dtype)

    return torch.stack(
        (
            ab,                 # AND
            a + b - ab,         # OR
            a + b - 2.0 * ab,   # XOR
            1.0 - ab,           # NAND
            a + b,              # ADD
            ab,                 # MUL
            a,                  # COPY
            ab,                 # SOFT_AND
            a + b - ab,         # SOFT_OR
            a + b - 2.0 * ab,   # SOFT_XOR
            1.0 - a,            # SOFT_NOT
            0.5 * (a + b),      # AVG
            thr_v,              # THRESHOLD
        ),
        dim=-1,
    )


def _one_hot(logits: torch.Tensor, tau: float, hard: bool, noise: bool) -> torch.Tensor:
    """Gumbel-Softmax (обучающий режим) или чистый argmax (оценка)."""
    if noise:
        return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
    idx = logits.argmax(dim=-1, keepdim=True)
    return torch.zeros_like(logits).scatter_(-1, idx, 1.0)


class DifferentiableGraph(nn.Module):
    """Граф с обучаемой топологией.

    Параметры
    ---------
    n_inputs, n_outputs : размерности задачи.
    n_nodes : сколько узлов доступно модели. Лишние узлы ей не мешают:
              после обучения недостижимые из выходов узлы отрезаются.
    op_names : из какого базиса выбирать операции. По умолчанию — жёсткий;
               ``ALL_OPS`` включает вероятностные узлы.
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        n_nodes: int,
        op_names: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.n_nodes = n_nodes

        names = tuple(op_names) if op_names else HARD_OPS
        unknown = [n for n in names if n not in ALL_OPS]
        if unknown:
            raise ValueError(f"неизвестные операции: {unknown}")
        self.op_names = names
        self.n_ops = len(names)
        self.register_buffer(
            "op_idx", torch.tensor([ALL_OPS.index(n) for n in names], dtype=torch.long)
        )

        slots = n_inputs + n_nodes

        # Логиты структуры. Небольшой шум, чтобы сломать симметрию.
        self.op_logits = nn.Parameter(torch.randn(n_nodes, self.n_ops) * 0.3)
        self.src_logits = nn.Parameter(torch.randn(n_nodes, 2, slots) * 0.3)
        self.out_logits = nn.Parameter(torch.randn(n_outputs, slots) * 0.3)

        # Порог для THRESHOLD. Обучается как обычное число.
        self.thr = nn.Parameter(torch.full((n_nodes,), 0.5))

        # Узел j видит только входы задачи и узлы 0..j-1 — это и есть DAG.
        mask = torch.zeros(n_nodes, slots, dtype=torch.bool)
        for j in range(n_nodes):
            mask[j, : n_inputs + j] = True
        self.register_buffer("src_mask", mask)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
        noise: bool = True,
        soft_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Прогон батча ``x [B, n_inputs]`` -> ``(y [B, n_outputs], штраф)``.

        Штраф — мягкое наказание за значения вне [0, 1]: он удерживает граф в
        булевом домене и делает ненужными арифметические операции, из-за
        которых граф перестал бы совпадать с целочисленным C++-исполнителем.
        Для вероятностных узлов этот же штраф означает «оставайся
        вероятностью», что тоже верно.

        ``soft_out`` оставляет выходной слой мягким даже в жёстком режиме.
        Это лечит «холодные» узлы: узел, не подключённый ни к одному выходу,
        при жёстком выходе получает нулевой градиент и уже никогда не сможет
        подключиться. С мягким выходом у каждого узла есть ненулевой вес, а
        значит и градиент.
        """
        src_logits = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9)
        src_w = _one_hot(src_logits, tau, hard, noise)     # [N, 2, S]
        op_w = _one_hot(self.op_logits, tau, hard, noise)  # [N, K]

        vals = x
        penalties: list[torch.Tensor] = []
        for j in range(self.n_nodes):
            width = vals.shape[1]
            v0 = (src_w[j, 0, :width] * vals).sum(dim=-1)
            v1 = (src_w[j, 1, :width] * vals).sum(dim=-1)

            op_all = op_values(v0, v1, self.thr[j], ste=noise)   # [B, 13]
            h = (op_w[j] * op_all[..., self.op_idx]).sum(dim=-1)

            penalties.append(torch.relu(h - 1.0).pow(2) + torch.relu(-h).pow(2))
            vals = torch.cat((vals, h.unsqueeze(1)), dim=1)

        out_w = _one_hot(self.out_logits, tau, False if soft_out else hard, noise)
        y = vals @ out_w.t()                                 # [B, O]
        penalty = torch.cat(penalties).mean() if penalties else x.new_zeros(())
        return y, penalty

    # ------------------------------------------------------------------
    @torch.no_grad()
    def discrete_structure(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Затвердевшая структура: (src [N,2], ops [N], outputs [O])."""
        src_logits = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9)
        return (
            src_logits.argmax(dim=-1).cpu(),
            self.op_logits.argmax(dim=-1).cpu(),
            self.out_logits.argmax(dim=-1).cpu(),
        )

    @torch.no_grad()
    def discrete_thresholds(self) -> list[float]:
        """Пороги узлов, округлённые до float32 — ровно то, что уйдёт в JSON."""
        return [float(t) for t in self.thr.detach().to(torch.float32).cpu()]

    @torch.no_grad()
    def discrete_outputs(self, x: torch.Tensor) -> torch.Tensor:
        """Выход жёсткого графа (без шума, без мягких смесей)."""
        y, _ = self.forward(x, tau=1.0, hard=True, noise=False)
        return y

    def structure_summary(self) -> str:
        """Человекочитаемая формула найденного графа."""
        src, ops, outs = self.discrete_structure()
        return describe(
            src, ops, outs, self.n_inputs, self.op_names, self.discrete_thresholds()
        )


def describe(
    src: torch.Tensor,
    ops: torch.Tensor,
    outs: torch.Tensor,
    n_inputs: int,
    op_names: tuple[str, ...] = HARD_OPS,
    thresholds: list[float] | None = None,
) -> str:
    """Текстовая запись графа: ``n4 = XOR(in0, in1)`` и т.п."""

    def name(idx: int) -> str:
        return f"in{idx}" if idx < n_inputs else f"n{idx}"

    lines: list[str] = []
    for j in range(src.shape[0]):
        op = op_names[int(ops[j])]
        a = name(int(src[j, 0]))
        if op in UNARY_OPS:
            arg = f"{a} < {thresholds[j]:.4f}" if op in THRESHOLD_OPS and thresholds else a
            lines.append(f"n{n_inputs + j} = {op}({arg})")
        else:
            lines.append(f"n{n_inputs + j} = {op}({a}, {name(int(src[j, 1]))})")
    for o in range(outs.shape[0]):
        lines.append(f"out{o} = {name(int(outs[o]))}")
    return "\n".join(lines)
