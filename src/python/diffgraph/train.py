"""Topology training: the loop, temperature schedule and candidate selection.

Gumbel-Softmax samples op and sources per node; tau falls on a cosine. Selection
uses the hardened graph's accuracy on the full table, not the loss.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .export import HardGraph
from .model import HARD_OPS, SOFT_OPS, DifferentiableGraph
from .refine import bit_accuracy, refine, refine_soft
from .tasks import Task


@dataclass
class TrainConfig:
    n_nodes: int = 8
    steps: int = 3000
    restarts: int = 8
    lr: float = 0.15
    tau_start: float = 2.0       # high start temperature = exploration
    tau_end: float = 0.1
    hard_start: float = 0.3      # step fraction after which ST mode turns on
    range_weight: float = 0.05   # penalty for values outside [0, 1]
    batch: int = 8               # 0 = full batch; else minibatch (gradient noise)
    soft_out: bool = True        # soft output keeps "cold" nodes trainable
    refine_steps: int = 120      # 0 = no discrete refinement
    eval_every: int = 25
    verbose: bool = True
    #: Operation basis; default is hard-only.
    ops: tuple[str, ...] = HARD_OPS
    #: Refinement walks truth tables and only knows the boolean basis, so it is
    #: skipped for soft graphs.
    refine_soft: bool = False
    #: Rows given to refinement (None = all). A full add8 table makes the
    #: neighbour walk too expensive.
    refine_rows: int | None = None


@dataclass
class Candidate:
    """One trained structure variant."""

    graph: HardGraph
    acc_examples: float = 0.0    # share of rows where ALL output bits are right
    acc_bits: float = 0.0        # share of correct individual bits
    bit_exact: bool = False      # float graph matches the integer C++ path
    loss: float = float("inf")
    seed: int = -1
    step: int = 0
    seconds: float = 0.0
    acc_gradient: float | None = None   # accuracy BEFORE discrete refinement
    boolean: bool = True                # all values stay in {0, 1}

    @property
    def solved(self) -> bool:
        return self.acc_examples >= 1.0 and self.bit_exact

    @property
    def refined(self) -> bool:
        return self.acc_gradient is not None

    def key(self) -> tuple[float, int, int]:
        """Selection criterion: accuracy, then C++ compatibility, then size."""
        return (self.acc_examples, int(self.bit_exact), -self.graph.n_nodes)


@dataclass
class TrainResult:
    task: Task
    best: Candidate
    history: list[Candidate] = field(default_factory=list)
    config: TrainConfig = field(default_factory=TrainConfig)

    def summary(self) -> dict[str, Any]:
        b = self.best
        soft_nodes = sum(1 for op in b.graph.ops if op in SOFT_OPS)
        return {
            "task": self.task.name,
            "accuracy_examples": b.acc_examples,
            "accuracy_bits": b.acc_bits,
            "accuracy_gradient": b.acc_gradient,
            "refined": b.refined,
            "boolean_domain": b.boolean,
            "bit_exact": b.bit_exact,
            "execution": b.graph.execution,
            "soft_nodes": soft_nodes,
            "nodes": b.graph.n_nodes,
            "edges": b.graph.edge_count(),
            "ops": list(b.graph.ops),
            "seed": b.seed,
            "restarts_used": len(self.history),
            "seconds_to_best": round(b.seconds, 3),
        }


def _hard_graph(model: DifferentiableGraph, task: Task) -> HardGraph:
    """Harden and cut unreachable nodes."""
    src, ops, outs = model.discrete_structure()
    graph = HardGraph.from_structure(
        task=task.name,
        n_inputs=task.n_inputs,
        n_outputs=task.n_outputs,
        src=src.tolist(),
        ops=ops.tolist(),
        outputs=outs.tolist(),
        op_names=model.op_names,
        thr=model.discrete_thresholds(),
    )
    return graph.pruned()


def _bit_accuracy(graph: HardGraph, task: Task) -> float:
    """Per-bit accuracy, honoring the execution mode."""
    x, y = task.table()
    if graph.is_soft:
        pred = (graph.simulate_all_float(x) >= 0.5).astype(np.int64)
    else:
        pred = graph.simulate_all(x)
    return float((pred == y).mean())


def _example_accuracy(graph: HardGraph, task: Task) -> float:
    """Share of rows where all output bits are correct."""
    x, y = task.table()
    if graph.is_soft:
        pred = (graph.simulate_all_float(x) >= 0.5).astype(np.int64)
    else:
        pred = graph.simulate_all(x)
    return float((pred == y).all(axis=1).mean())


def evaluate(model: DifferentiableGraph, task: Task) -> Candidate:
    """Discrete accuracy plus a check against the export simulation."""
    x_np, y_np = task.table()
    x = torch.from_numpy(x_np).float()
    y = torch.from_numpy(y_np)

    out = model.discrete_outputs(x)                 # [N, O], float
    graph = _hard_graph(model, task)

    # Same graph, executed with export semantics: integer for hard graphs and
    # float for graphs with probabilistic nodes.
    if graph.is_soft:
        ref_np = graph.simulate_all_float(x_np)
    else:
        ref_np = graph.simulate_all(x_np).astype(np.float32)
    ref = torch.from_numpy(ref_np)

    bit_exact = bool(torch.allclose(out, ref, atol=1e-5))
    pred = (out >= 0.5).int()
    acc_bits = (pred == y).float().mean().item()
    acc_examples = (pred == y).all(dim=1).float().mean().item()

    return Candidate(
        graph=graph,
        acc_examples=acc_examples,
        acc_bits=acc_bits,
        bit_exact=bit_exact,
        boolean=not graph.is_soft,
    )


def train_once(task: Task, cfg: TrainConfig, seed: int) -> tuple[Candidate, Candidate]:
    """One training run. Returns (best of this run, final)."""
    torch.manual_seed(seed)
    model = DifferentiableGraph(task.n_inputs, task.n_outputs, cfg.n_nodes, cfg.ops)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.steps), eta_min=cfg.lr * 0.02
    )

    x_np, y_np = task.table()
    x = torch.from_numpy(x_np).float()
    y = torch.from_numpy(y_np).float()

    best: Candidate | None = None
    last: Candidate | None = None
    t0 = time.perf_counter()

    for step in range(cfg.steps):
        t = step / max(1, cfg.steps - 1)
        tau = cfg.tau_end + 0.5 * (cfg.tau_start - cfg.tau_end) * (1.0 + math.cos(math.pi * t))
        hard = t >= cfg.hard_start

        # Minibatching adds gradient noise: on a full 16-row batch the optimization
        # is deterministic and easily sticks in a local minimum.
        if 0 < cfg.batch < x.shape[0]:
            idx = torch.randint(0, x.shape[0], (cfg.batch,))
            xb, yb = x[idx], y[idx]
        else:
            xb, yb = x, y

        out, penalty = model(xb, tau=tau, hard=hard, noise=True, soft_out=cfg.soft_out)
        loss = F.mse_loss(out, yb) + cfg.range_weight * penalty
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % cfg.eval_every == 0 or step == cfg.steps - 1:
            cand = evaluate(model, task)
            cand.loss = float(loss.detach())
            cand.seed = seed
            cand.step = step
            cand.seconds = time.perf_counter() - t0
            last = cand
            if best is None or cand.key() > best.key():
                best = cand
            if cand.solved:
                return cand, cand

    assert best is not None and last is not None
    return best, last


def train(
    task: Task,
    cfg: TrainConfig | None = None,
    seed0: int = 0,
    log=print,
) -> TrainResult:
    """Train the structure over several restarts and return the best."""
    cfg = cfg or TrainConfig()
    history: list[Candidate] = []
    best: Candidate | None = None

    for r in range(cfg.restarts):
        seed = seed0 + r
        cand, final = train_once(task, cfg, seed)
        history.append(cand)

        if cfg.verbose:
            mark = "✓" if cand.solved else " "
            log(
                f"    restart {r + 1:2d}/{cfg.restarts}  seed={seed:<3d}  "
                f"accuracy={cand.acc_examples * 100:6.2f}%  "
                f"bit-exact={'yes' if cand.bit_exact else 'no '}  "
                f"nodes={cand.graph.n_nodes:2d}  {mark}"
            )

        if best is None or cand.key() > best.key():
            best = cand
        if cand.solved:
            break

    assert best is not None

    # Discrete refinement: the gradient moves node logits independently and cannot
    # make coordinated edits, so a local search over structural edits closes the
    # last few percent. Standard after DARTS-like search; reported separately.
    if not best.solved and cfg.refine_steps > 0:
        before = best.acc_examples
        if best.graph.is_soft:
            rr = refine_soft(
                best.graph,
                task,
                max_steps=cfg.refine_steps,
                seed=seed0,
                max_nodes=cfg.n_nodes + 8,
            )
        else:
            rr = refine(
                best.graph,
                task,
                max_steps=cfg.refine_steps,
                seed=seed0,
                max_rows=cfg.refine_rows,
            )
        # A soft graph outputs a probability; make the threshold an explicit node
        # so the graph yields a bit, not a number the loader must compare to 0.5.
        out_graph = rr.graph.with_output_threshold() if rr.graph.is_soft else rr.graph
        refined_bits = _bit_accuracy(out_graph, task)
        refined_acc = _example_accuracy(out_graph, task)

        if cfg.verbose:
            log(
                f"    structure refinement: {before * 100:.2f}% -> {refined_acc * 100:.2f}%  "
                f"({rr.steps} steps)"
            )
        best = Candidate(
            graph=out_graph,
            acc_examples=refined_acc,
            acc_bits=refined_bits,
            bit_exact=True,          # discrete graph: export semantics are exact
            loss=best.loss,
            seed=best.seed,
            step=best.step,
            seconds=best.seconds,
            acc_gradient=before,
            boolean=rr.boolean,
        )

    return TrainResult(task=task, best=best, history=history, config=cfg)
