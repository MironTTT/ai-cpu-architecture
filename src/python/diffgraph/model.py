"""Differentiable graph: nodes, soft operations and structure selection.

A node stores logits over operations and over sources; Gumbel-Softmax samples a
one-hot (straight-through when ``hard=True``). ``HARD_OPS`` stays in {0,1} to match
the integer C++ executor, ``SOFT_OPS`` works on probabilities in [0,1].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Order must match opFromName() in src/cpp/graph_evolve.cpp.
ALL_OPS: tuple[str, ...] = (
    # hard boolean basis
    "AND", "OR", "XOR", "NAND", "ADD", "MUL", "COPY",
    # probabilistic basis
    "SOFT_AND", "SOFT_OR", "SOFT_XOR", "SOFT_NOT", "AVG", "THRESHOLD",
)

#: Default operation set.
OPS: tuple[str, ...] = ALL_OPS

HARD_OPS: tuple[str, ...] = ALL_OPS[:7]
SOFT_OPS: tuple[str, ...] = ALL_OPS[7:]

#: Unary operations: the second source is not read.
UNARY_OPS = frozenset({"COPY", "SOFT_NOT", "THRESHOLD"})

#: Operations that use their own per-node threshold.
THRESHOLD_OPS = frozenset({"THRESHOLD"})

#: Arithmetic ops that can push a value outside [0, 1]; diagnostics only.
ARITH_OPS = frozenset({"ADD", "MUL"})

_THR_IDX = ALL_OPS.index("THRESHOLD")


def op_values(
    a: torch.Tensor,
    b: torch.Tensor,
    thr: torch.Tensor | float = 0.5,
    ste: bool = False,
) -> torch.Tensor:
    """All operations at once: ``a, b`` shape ``[B]`` -> ``[B, 13]``.

    Smooth continuations of the gates (labelled in the ``torch.stack`` below):
    exact on 0/1 inputs, smooth in between, so gradients exist. ``THRESHOLD`` is
    the only discontinuity: forward step, backward ``sigmoid((a-thr)*8)`` when
    ``ste`` is on.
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
    """Gumbel-Softmax when ``noise`` is on, plain argmax otherwise."""
    if noise:
        return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
    idx = logits.argmax(dim=-1, keepdim=True)
    return torch.zeros_like(logits).scatter_(-1, idx, 1.0)


class DifferentiableGraph(nn.Module):
    """Graph with learnable topology.

    ``n_nodes`` is the node budget; nodes unreachable from the outputs are pruned
    after training. ``op_names`` picks the operation basis (default: hard gates,
    ``ALL_OPS`` adds the probabilistic ones).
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

        # Structure logits; small noise breaks symmetry.
        self.op_logits = nn.Parameter(torch.randn(n_nodes, self.n_ops) * 0.3)
        self.src_logits = nn.Parameter(torch.randn(n_nodes, 2, slots) * 0.3)
        self.out_logits = nn.Parameter(torch.randn(n_outputs, slots) * 0.3)

        # Per-node THRESHOLD value, learned like any other parameter.
        self.thr = nn.Parameter(torch.full((n_nodes,), 0.5))

        # Node j sees only task inputs and nodes 0..j-1; that enforces the DAG.
        mask = torch.zeros(n_nodes, slots, dtype=torch.bool)
        for j in range(n_nodes):
            mask[j, : n_inputs + j] = True
        self.register_buffer("src_mask", mask)

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        hard: bool = False,
        noise: bool = True,
        soft_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a batch ``x [B, n_inputs]`` -> ``(y [B, n_outputs], penalty)``.

        ``penalty`` pushes node values into [0, 1] so the graph stays boolean and
        keeps matching the integer C++ executor. ``soft_out`` keeps the output
        layer soft in hard mode: an unconnected node would otherwise get zero
        gradient and could never attach.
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

    @torch.no_grad()
    def discrete_structure(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Frozen structure: (src [N,2], ops [N], outputs [O])."""
        src_logits = self.src_logits.masked_fill(~self.src_mask.unsqueeze(1), -1e9)
        return (
            src_logits.argmax(dim=-1).cpu(),
            self.op_logits.argmax(dim=-1).cpu(),
            self.out_logits.argmax(dim=-1).cpu(),
        )

    @torch.no_grad()
    def discrete_thresholds(self) -> list[float]:
        """Per-node thresholds as float32 -- exactly what is serialized to JSON."""
        return [float(t) for t in self.thr.detach().to(torch.float32).cpu()]

    @torch.no_grad()
    def discrete_outputs(self, x: torch.Tensor) -> torch.Tensor:
        """Output of the hard graph (no noise, no soft mixtures)."""
        y, _ = self.forward(x, tau=1.0, hard=True, noise=False)
        return y

    def structure_summary(self) -> str:
        """Human-readable formula of the discovered graph."""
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
    """Text rendering of a graph, e.g. ``n4 = XOR(in0, in1)``."""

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
