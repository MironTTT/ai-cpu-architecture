"""Differentiable word graph: same nodes, but with vector readout and loss.

The output vector is ranked against the whole lexicon by cosine
(``argmax_w cos(out, W_w)``); training minimizes CE over that ranking.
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
    """Word-task shape; the inherited ``query_channel`` is unused here."""

    query_channel: int = 0
    n_outputs: int = 1


class WordGraph(ConceptGraph):
    """Word graph: the output is a vector, not a confidence."""

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
        noise: bool = True,
        soft_out: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``x [B, K, width]`` -> ``out [B, width]`` plus diagnostics."""
        vals = self.slot_values(x, tau, hard, noise)
        out_w = one_hot(self.out_logits, tau, False if soft_out else hard, noise)
        out_ch = torch.einsum("os,bsd->bod", out_w, vals)
        out = out_ch[:, 0, :]
        return out, {"values": vals, "out": out_ch}

    def structure_text(self) -> str:
        """Soft structure; ``out`` names a node rather than a channel."""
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
        """Freeze: argmax over logits, thresholds as plain floats."""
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
    """Cosine between the output and the answer vector: ``[B]``.

    The norm is ``sqrt(sum(x^2) + eps)``, not ``x.norm()``: the norm derivative
    is infinite at zero and the graph output may be zero early in training.
    """
    num = (out * target).sum(dim=-1)
    den = torch.sqrt((out * out).sum(dim=-1) + 1e-6) * torch.sqrt(
        (target * target).sum(dim=-1) + 1e-6
    )
    return num / den


def word_accuracy(out: np.ndarray, lexicon_words: np.ndarray, y: np.ndarray) -> float:
    """Retrieval accuracy: ``argmax`` cosine over the whole lexicon."""
    cos = retrieve(out, lexicon_words)
    return float((cos.argmax(axis=1) == y).mean())


def retrieve(out: np.ndarray, lexicon_words: np.ndarray) -> np.ndarray:
    """Cosine of the output with all words: ``[N, n_words]``.

    Same formula in Python and C++; normalizing matters because ``|out|`` grows
    with the number of superposition terms (3 per triple, 6 for two clauses).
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
