"""Дифференцируемый концепт-граф: узлы, которые считают векторами.

Отличие от ``model.py`` ровно одно, но принципиальное: значение слота — не
скаляр, а вектор длины ``width``. Узел по-прежнему выбирает операцию и два
источника, только операция применяется **поэлементно**, а источник — это
вектор целиком.

Почему это не то же самое, что ``width`` независимых графов
----------------------------------------------------------
Потому что выбор структуры **общий для всех компонент**. Граф не может
подключить к узлу «первую компоненту концепта A и третью компоненту концепта
B»: он подключает концепт целиком. Один узел — одно правило работы с
concepts, а не с числами. Именно это делает структуру интерпретируемой:
``n0 = BIND(rule, fact)`` читается как «связать правило с посылкой».

Считывание
----------
Выход — не значение узла, а его сходство с каналом запроса:
``y = clamp(mean(out ⊙ query), 0, 1)``. Сходство — линейная функция от
выходного вектора, поэтому градиент не вырождается: если узел собрал
правильную смесь концептов, ошибка падает ещё до того, как структура
затвердела. Это и есть причина, по которой концепты учатся лучше арифметики:
у задачи есть **частичный сигнал** (похожесть), а у переноса в сложении его нет.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .csexport import (
    CONCEPT_OPS,
    CONCEPT_UNARY,
    HardConceptGraph,
    OP_SETS,
    arity_of,
)


def concept_op_values(
    a: torch.Tensor, b: torch.Tensor, thr: torch.Tensor, ops: tuple[str, ...]
) -> torch.Tensor:
    """Все операции базиса сразу: ``[B, width]`` -> ``[B, width, n_ops]``.

    ``GATE`` — единственная разрывная операция, поэтому для неё используется
    straight-through: вперёд идёт знак, назад — производная сигмоиды.
    """
    soft = torch.sigmoid((a - thr) * 8.0)
    hard = torch.where(a >= thr, torch.ones_like(a), -torch.ones_like(a))
    gate = hard + soft - soft.detach()
    table = {
        "BIND": a * b,
        "BLEND": 0.5 * (a + b),
        "NEG": -a,
        "GATE": gate,
        "COPY": a,
        # Этап 7: линейные операции без деления пополам. Нужны для аналогий
        # (A − B + C): через один BLEND их не собрать, коэффициенты съедутся.
        "PLUS": a + b,
        "MINUS": a - b,
    }
    return torch.stack([table[op] for op in ops], dim=-1)


def one_hot(logits: torch.Tensor, tau: float, hard: bool, noise: bool) -> torch.Tensor:
    """Gumbel-Softmax либо детерминированный argmax (для оценки)."""
    if noise:
        return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
    idx = logits.argmax(dim=-1, keepdim=True)
    return torch.zeros_like(logits).scatter_(-1, idx, 1.0)


@dataclass
class GraphShape:
    """Размеры задачи: сколько каналов, узлов и какая ширина вектора."""

    n_channels: int
    n_nodes: int
    width: int
    query_channel: int
    n_outputs: int = 1

    @property
    def slots(self) -> int:
        return self.n_channels + self.n_nodes


class ConceptGraph(nn.Module):
    """Мягкий концепт-граф: логиты операции, двух источников и выхода."""

    def __init__(
        self,
        shape: GraphShape,
        ops: tuple[str, ...] = CONCEPT_OPS,
        init_scale: float = 0.3,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.shape = shape
        self.op_names = tuple(ops)
        if len(self.op_names) < 2:
            raise ValueError("нужно хотя бы две операции")

        gen = torch.Generator().manual_seed(seed) if seed is not None else None

        def randn(*dims: int) -> torch.Tensor:
            t = torch.randn(*dims, generator=gen)
            return t * init_scale

        self.op_logits = nn.Parameter(randn(shape.n_nodes, len(self.op_names)))
        self.src_logits = nn.Parameter(randn(shape.n_nodes, 2, shape.slots))
        self.out_logits = nn.Parameter(randn(shape.n_outputs, shape.slots))
        self.thr = nn.Parameter(torch.zeros(shape.n_nodes))

        mask = torch.zeros(shape.n_nodes, shape.slots, dtype=torch.bool)
        for j in range(shape.n_nodes):
            mask[j, : shape.n_channels + j] = True
        self.register_buffer("src_mask", mask)

    # ------------------------------------------------------------------
    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def slot_values(
        self,
        x: torch.Tensor,
        tau: float,
        hard: bool,
        noise: bool,
    ) -> torch.Tensor:
        """Значения всех слотов: ``[B, K + n_nodes, width]``.

        Общая часть концепт-графа и графа на словах (``wsgraph.WordGraph``):
        отличаются они только считыванием, а прямой проход по узлам у них
        одинаковый. Вынесено в метод, чтобы две копии не разошлись.
        """
        src_logits = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9)
        src_w = one_hot(src_logits, tau, hard, noise)
        op_w = one_hot(self.op_logits, tau, hard, noise)

        vals = x
        for j in range(self.shape.n_nodes):
            w = src_w[j, :, : vals.shape[1]]
            v0 = (vals * w[0].view(1, -1, 1)).sum(dim=1)
            v1 = (vals * w[1].view(1, -1, 1)).sum(dim=1)
            all_ops = concept_op_values(v0, v1, self.thr[j], self.op_names)
            h = (all_ops * op_w[j].view(1, 1, -1)).sum(dim=-1)
            vals = torch.cat((vals, h.unsqueeze(1)), dim=1)
        return vals

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
        noise: bool = True,
        soft_out: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``x [B, K, width]`` -> ``y [B, n_out]`` и диагностика."""
        vals = self.slot_values(x, tau, hard, noise)

        # Во время обучения выход остаётся мягкой смесью слотов: так градиент
        # получает и «холодный» узел, и сам выбор выхода. Затвердевает он
        # только на оценке — иначе выбор фиксируется на первом же шаге и
        # граф скатывается в вырожденное `out = query`.
        out_w = one_hot(self.out_logits, tau, False if soft_out else hard, noise)
        out_ch = torch.einsum("os,bsd->bod", out_w, vals)
        query = vals[:, self.shape.query_channel, :]
        y = (out_ch * query.unsqueeze(1)).mean(dim=-1)
        y = torch.clamp(y, 0.0, 1.0)

        overflow = (vals.abs() - 1.0).clamp(min=0.0)
        return y, {"range_penalty": overflow.pow(2).mean(), "values": vals}

    # ------------------------------------------------------------------
    def hard_structure(
        self,
        task: str,
        channels: tuple[str, ...],
        n_concepts: int,
        conf_grid: tuple[float, ...],
        meta: dict[str, Any] | None = None,
    ) -> HardConceptGraph:
        """Затвердеть: argmax по всем логитам, пороги — в числа."""
        src = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9).argmax(-1)
        ops = self.op_logits.argmax(-1)
        out = self.out_logits.argmax(-1)
        graph = HardConceptGraph(
            task=task,
            channels=tuple(channels),
            width=self.shape.width,
            ops=[self.op_names[int(o)] for o in ops],
            src=[(int(src[j, 0]), int(src[j, 1])) for j in range(self.shape.n_nodes)],
            out=[int(o) for o in out],
            thr=[float(self.thr[j].detach()) for j in range(self.shape.n_nodes)],
            query_channel=self.shape.query_channel,
            n_concepts=n_concepts,
            conf_grid=tuple(conf_grid),
            meta=dict(meta or {}),
        )
        return graph.pruned()

    def structure_text(self) -> str:
        """Мягкая структура — для лога во время обучения."""
        src = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9).argmax(-1)
        ops = self.op_logits.argmax(-1)
        out = self.out_logits.argmax(-1)
        names = [f"ch{i}" for i in range(self.shape.n_channels)]

        def nm(i: int) -> str:
            return names[i] if i < self.shape.n_channels else f"n{i - self.shape.n_channels}"

        lines = []
        for j in range(self.shape.n_nodes):
            op = self.op_names[int(ops[j])]
            a = nm(int(src[j, 0]))
            if op in CONCEPT_UNARY:
                lines.append(f"n{j} = {op}({a})")
            else:
                lines.append(f"n{j} = {op}({a}, {nm(int(src[j, 1]))})")
        for o in range(self.shape.n_outputs):
            lines.append(f"out{o} = sim({nm(int(out[o]))}, {nm(self.shape.query_channel)})")
        return "\n".join(lines)
