"""Дифференцируемый граф на словах: те же узлы, но считывание другое.

Что изменилось по сравнению с концепт-графом
--------------------------------------------
1. **Ширина.** 512 вместо 16: вектор слова — это 512 компонент ``±1``.
2. **Считывание.** На этапе 5 ответ был числом из ``[0, 1]`` (уверенность в
   выводимости), и выход сравнивался с каналом запроса одним скалярным
   произведением. Здесь ответ — **слово из 500**, поэтому выходной вектор
   сравнивается по косинусу со всем лексиконом и берётся ближайшее:

       ``word = argmax_w  cos(out, W_w)``.

   Скалярного порога тут быть не может: «похоже на 0.87» ничего не значит,
   когда кандидатов пятьсот.
3. **Потеря.** ``1 - cos(out, W_ответ)`` вместо ``MAE`` по уверенности. Это то
   же самое считывание, только применённое к правильному слову: градиент
   тянет выход к нужному направлению и отталкивает от остальных (через
   нормировку).

Что осталось тем же
-------------------
Примитивы (``BIND/BLEND/NEG/GATE/COPY``), поэлементность, отсутствие матриц,
Gumbel-Softmax по логитам структуры, straight-through для ``GATE``. Узлы и
связи выбираются градиентом, а не пишутся руками — иначе весь смысл этапа
пропадает.

Почему выход не зажимается в ``[-1, 1]``
----------------------------------------
На этапе 5 вектор концепта лежал на сфере радиуса 1, и выход обрезался. Здесь
суперпозиция ``F = S⊗r_S + V⊗r_V + O⊗r_O`` — это **сумма** трёх векторов, её
компоненты доходят до ±3, а у двух клауз до ±6. Это нормальное свойство
VSA-связывания: масштаб не важен, важно направление. Поэтому ``range_penalty``
выключен, а косинус нормирует сам.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .csgraph import ConceptGraph, GraphShape, one_hot
from .csexport import CONCEPT_OPS, OP_SETS


@dataclass
class WordShape(GraphShape):
    """Размеры задачи на словах.

    ``query_channel`` унаследован от концепт-графа и здесь не используется:
    вопрос задаётся сразу несколькими каналами (клауза + роль), поэтому
    считывание знает о них из описания задачи, а не из одного индекса.
    """

    query_channel: int = 0
    n_outputs: int = 1


class WordGraph(ConceptGraph):
    """Граф на словах: выход — вектор, а не уверенность."""

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
        noise: bool = True,
        soft_out: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``x [B, K, width]`` -> ``out [B, width]`` и диагностика."""
        vals = self.slot_values(x, tau, hard, noise)
        out_w = one_hot(self.out_logits, tau, False if soft_out else hard, noise)
        out_ch = torch.einsum("os,bsd->bod", out_w, vals)
        out = out_ch[:, 0, :]
        return out, {"values": vals, "out": out_ch}

    # ------------------------------------------------------------------
    def structure_text(self) -> str:
        """Мягкая структура: ``out`` — узел, а не «сходство с каналом»."""
        src = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9).argmax(-1)
        ops = self.op_logits.argmax(-1)
        out = self.out_logits.argmax(-1)

        def nm(i: int) -> str:
            return f"ch{i}" if i < self.shape.n_channels else f"n{i - self.shape.n_channels}"

        lines = []
        for j in range(self.shape.n_nodes):
            op = self.op_names[int(ops[j])]
            a = nm(int(src[j, 0]))
            if op in ("NEG", "COPY"):
                lines.append(f"n{j} = {op}({a})")
            else:
                lines.append(f"n{j} = {op}({a}, {nm(int(src[j, 1]))})")
        lines.append(f"out = {nm(int(out[0]))}   (поиск по лексикону)")
        return "\n".join(lines)

    def hard_structure(
        self,
        task: str,
        channels: tuple[str, ...],
        kind: str,
        n_words: int,
        query_channels: tuple[int, ...],
        dataset: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ):
        """Затвердеть: argmax по логитам, пороги — в числа."""
        from .wsexport import HardWordGraph

        src = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9).argmax(-1)
        ops = self.op_logits.argmax(-1)
        out = self.out_logits.argmax(-1)
        graph = HardWordGraph(
            task=task,
            channels=tuple(channels),
            width=self.shape.width,
            kind=kind,
            n_words=int(n_words),
            query_channels=tuple(query_channels),
            ops=[self.op_names[int(o)] for o in ops],
            src=[(int(src[j, 0]), int(src[j, 1])) for j in range(self.shape.n_nodes)],
            out=[int(o) for o in out],
            thr=[float(self.thr[j].detach()) for j in range(self.shape.n_nodes)],
            dataset=dict(dataset or {}),
            meta=dict(meta or {}),
        )
        return graph.pruned()


def cosine(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Косинус между выходом и вектором слова-ответа: ``[B]``.

    Норма считается как ``sqrt(Σx² + ε)``, а не ``x.norm()``: производная
    ``norm`` в нуле бесконечна, а выход графа в начале обучения вполне может
    оказаться нулевым (``BLEND`` противоположных векторов).
    """
    num = (out * target).sum(dim=-1)
    den = torch.sqrt((out * out).sum(dim=-1) + 1e-6) * torch.sqrt(
        (target * target).sum(dim=-1) + 1e-6
    )
    return num / den


def word_accuracy(out: np.ndarray, lexicon_words: np.ndarray, y: np.ndarray) -> float:
    """Точность поиска по косинусу: ``argmax`` по всем словам лексикона."""
    cos = retrieve(out, lexicon_words)
    return float((cos.argmax(axis=1) == y).mean())


def retrieve(out: np.ndarray, lexicon_words: np.ndarray) -> np.ndarray:
    """Косинус выхода со всеми словами: ``[N, n_words]``.

    Одна и та же формула в Python и в C++: нормировать выход, нормировать
    слова, перемножить. Нормировка нужна потому, что ``|out|`` зависит от числа
    слагаемых в суперпозиции (3 у одной тройки, 6 у двух).
    """
    o = np.asarray(out, dtype=np.float32)
    w = np.asarray(lexicon_words, dtype=np.float32)
    on = np.linalg.norm(o, axis=1, keepdims=True).clip(min=1e-12)
    wn = np.linalg.norm(w, axis=1).clip(min=1e-12)
    return (o / on) @ (w / wn[:, None]).T


__all__ = [
    "CONCEPT_OPS",
    "OP_SETS",
    "WordGraph",
    "WordShape",
    "cosine",
    "retrieve",
    "word_accuracy",
]
