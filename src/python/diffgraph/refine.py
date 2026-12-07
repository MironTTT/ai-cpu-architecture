"""Discrete refinement: local search over truth-table bit masks.

The gradient moves node logits independently, so it cannot create a node and wire
it in one step (an unwired node has zero gradient) -- yet a carry chain needs
exactly that. A value is a 16-bit row mask, so one candidate costs a few int ops.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from .export import HardGraph, arity_of
from .model import ALL_OPS, UNARY_OPS
from .tasks import Task

#: Operations allowed in refinement (all keep values in {0, 1}).
BOOLEAN_OPS: tuple[str, ...] = ("AND", "OR", "XOR", "NAND", "COPY")

#: Refinement basis for soft graphs: everything but ``ADD``, the only op that
#: leaves [0, 1] even on [0, 1] inputs; a soft graph must stay probabilistic.
SOFT_SAFE_OPS: tuple[str, ...] = tuple(op for op in ALL_OPS if op != "ADD")

#: How to map arithmetic ops into the boolean basis; identity on 0/1 values.
_ARITH_TO_BOOL = {"ADD": "OR", "MUL": "AND"}


@dataclass
class RefineResult:
    graph: HardGraph
    accuracy: float
    correct: int
    total: int
    steps: int
    start_accuracy: float
    boolean: bool
    skipped: bool = False


class TruthTable:
    """Task converted to row bit masks.

    ``in_vecs[i]`` has bit ``r`` set to input ``i``'s value on row ``r``;
    ``target[o]`` is the same for output ``o``. ``max_rows`` subsamples because a
    full add8 table costs seconds; accuracy is always recomputed on the full table.
    """

    def __init__(self, task: Task, max_rows: int | None = None, seed: int = 0) -> None:
        x, y = task.table()
        if max_rows is not None and len(x) > max_rows:
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(len(x), max_rows, replace=False))
            x, y = x[keep], y[keep]

        self.n_inputs = task.n_inputs
        self.n_outputs = task.n_outputs
        self.n_rows = len(x)
        self.full = (1 << self.n_rows) - 1

        self.in_vecs: list[int] = [
            int.from_bytes(np.packbits(x[:, i]).tobytes(), "little")
            for i in range(task.n_inputs)
        ]
        self.target: list[int] = [
            int.from_bytes(np.packbits(y[:, o]).tobytes(), "little")
            for o in range(task.n_outputs)
        ]

    def masks(self, ops: tuple[str, ...], src: tuple[tuple[int, int], ...]) -> list[int]:
        vals = list(self.in_vecs)
        for j, op in enumerate(ops):
            a, b = src[j]
            va, vb = vals[a], vals[b]
            if op == "AND":
                v = va & vb
            elif op == "OR":
                v = va | vb
            elif op == "XOR":
                v = va ^ vb
            elif op == "NAND":
                v = (~(va & vb)) & self.full
            else:  # COPY
                v = va
            vals.append(v)
        return vals

    def score(
        self,
        ops: tuple[str, ...],
        src: tuple[tuple[int, int], ...],
        outs: tuple[int, ...],
    ) -> int:
        """How many truth-table rows are solved exactly."""
        vals = self.masks(ops, src)
        ok = self.full
        for o, tgt in zip(outs, self.target):
            ok &= ~(vals[o] ^ tgt) & self.full
        return ok.bit_count()


def accuracy(graph: HardGraph, x: np.ndarray, y: np.ndarray) -> float:
    """Share of rows where all output bits are correct."""
    pred = graph.simulate_all(x)
    return float((pred == y).all(axis=1).mean())


def bit_accuracy(graph: HardGraph, x: np.ndarray, y: np.ndarray) -> float:
    """Share of correct individual output bits."""
    pred = graph.simulate_all(x)
    return float((pred == y).mean())


def boolean_domain(graph: HardGraph, x: np.ndarray) -> bool:
    """Whether all graph values stay in {0, 1}."""
    if graph.is_soft:
        return False
    vals = graph.simulate_all_nodes(x)
    return bool(np.all((vals == 0) | (vals == 1)))


def _to_boolean_basis(graph: HardGraph) -> tuple[tuple[str, ...], tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Map the structure into the boolean basis (ADD->OR, MUL->AND)."""
    ops = tuple(_ARITH_TO_BOOL.get(op, op) for op in graph.ops)
    src = tuple((int(a), int(b)) for a, b in graph.src)
    outs = tuple(int(o) for o in graph.outputs)
    return ops, src, outs


def _neighbors(
    ops: tuple[str, ...],
    src: tuple[tuple[int, int], ...],
    outs: tuple[int, ...],
    n_inputs: int,
    max_nodes: int,
):
    """All structures differing by one edit."""
    m = len(ops)
    limit = n_inputs + m

    # 1) change a node's operation
    for j in range(m):
        for op in BOOLEAN_OPS:
            if op != ops[j]:
                yield (ops[:j] + (op,) + ops[j + 1:], src, outs)

    # 2) rewire one input of a node (earlier slots only, keeps the DAG)
    for j in range(m):
        for slot in (0, 1):
            a, b = src[j]
            for v in range(n_inputs + j):
                if v == src[j][slot]:
                    continue
                ns = (v, b) if slot == 0 else (a, v)
                yield (ops, src[:j] + (ns,) + src[j + 1:], outs)

    # 3) change the output
    for o in range(len(outs)):
        for v in range(limit):
            if v != outs[o]:
                yield (ops, src, outs[:o] + (v,) + outs[o + 1:])

    # 4) append a node
    if m < max_nodes:
        for op in BOOLEAN_OPS:
            for a in range(limit):
                for b in range(a, limit):
                    yield (ops + (op,), src + ((a, b),), outs)

    # 5) insert nodes right at the output: out[o] = op1(out[o], op2(a, b))
    if m + 2 <= max_nodes:
        for o in range(len(outs)):
            old = outs[o]
            for op2 in BOOLEAN_OPS:
                for a in range(limit):
                    for b in range(a, limit):
                        for op1 in ("OR", "XOR"):
                            yield (
                                ops + (op2, op1),
                                src + ((a, b), (old, n_inputs + m)),
                                outs[:o] + (n_inputs + m + 1,) + outs[o + 1:],
                            )


def _search(
    tt: TruthTable,
    start: tuple[tuple[str, ...], tuple[tuple[int, int], ...], tuple[int, ...]],
    max_steps: int,
    limit: int,
    seed: int,
    plateau: int,
) -> tuple[tuple, int, int]:
    """One local-search pass. Returns (structure, score, steps)."""
    rng = random.Random(seed)
    ops, src, outs = start
    best = start
    best_correct = tt.score(*start)
    steps = 0
    stale = 0

    for _ in range(max_steps):
        if best_correct >= tt.n_rows:
            break
        steps += 1
        cur_score = tt.score(ops, src, outs)
        improving = None
        improving_score = cur_score
        neutral: list[tuple] = []

        for cand in _neighbors(ops, src, outs, tt.n_inputs, limit):
            s = tt.score(*cand)
            if s > improving_score:
                improving_score, improving = s, cand
            elif s == improving_score and improving is not None and len(cand[0]) < len(improving[0]):
                improving = cand            # same accuracy: prefer the simpler graph
            elif s == cur_score:
                neutral.append(cand)

        if improving is not None:
            ops, src, outs = improving
            if improving_score > best_correct:
                best_correct = improving_score
                best = improving
                stale = 0
        elif neutral:
            # Plateau: prefer steps that grow the graph, otherwise a node that is
            # not wired to anything yet would never appear.
            grown = [c for c in neutral if len(c[0]) > len(ops)]
            ops, src, outs = rng.choice(grown if grown else neutral)
            stale += 1
        else:
            break

        if stale > plateau:
            ops, src, outs = best
            stale = 0

    return best, best_correct, steps


def refine(
    graph: HardGraph,
    task: Task,
    max_steps: int = 120,
    seed: int = 0,
    max_nodes: int | None = None,
    plateau: int = 40,
    restarts: int = 6,
    max_rows: int | None = None,
) -> RefineResult:
    """Local search over discrete structural edits.

    Each step enumerates the whole neighbourhood and takes a strictly better one;
    if nothing improves, a random **neutral** step of equal accuracy is taken --
    without it a new, still unwired node could never appear. Soft graphs come back
    unchanged with ``skipped=True``: the search works on boolean masks.
    """
    if graph.is_soft:
        x, y = task.table()
        pred = (graph.simulate_all_float(x) >= 0.5).astype(np.int32)
        ok = int((pred == y).all(axis=1).sum())
        return RefineResult(
            graph=graph,
            accuracy=ok / len(x),
            correct=ok,
            total=len(x),
            steps=0,
            start_accuracy=ok / len(x),
            boolean=False,
            skipped=True,
        )

    tt = TruthTable(task, max_rows=max_rows, seed=seed)
    start = _to_boolean_basis(graph)
    limit = max_nodes if max_nodes is not None else len(start[0]) + 8

    best, best_correct, total_steps = start, tt.score(*start), 0
    for r in range(restarts):
        cand, correct, steps = _search(tt, start, max_steps, limit, seed + r, plateau)
        total_steps += steps
        if correct > best_correct:
            best, best_correct = cand, correct
        if best_correct >= tt.n_rows:
            break

    b_ops, b_src, b_outs = best
    result = HardGraph(
        task=task.name,
        n_inputs=task.n_inputs,
        n_outputs=task.n_outputs,
        ops=list(b_ops),
        src=[(int(a), int(b)) for a, b in b_src],
        outputs=[int(o) for o in b_outs],
        meta=dict(graph.meta),
    ).pruned()

    x, _ = task.table()
    return RefineResult(
        graph=result,
        accuracy=best_correct / tt.n_rows,
        correct=best_correct,
        total=tt.n_rows,
        steps=total_steps,
        start_accuracy=tt.score(*start) / tt.n_rows,
        boolean=boolean_domain(result, x),
    )


# Refinement for graphs with probabilistic nodes
def _clone(g: HardGraph) -> HardGraph:
    return HardGraph(
        task=g.task,
        n_inputs=g.n_inputs,
        n_outputs=g.n_outputs,
        ops=list(g.ops),
        src=list(g.src),
        outputs=list(g.outputs),
        thr=list(g.thr),
        meta=dict(g.meta),
    )


def _soft_neighbors(g: HardGraph, pool: tuple[str, ...], allow_insert: bool = True):
    """Full neighbourhood of a soft graph.

    Moves: change an operation, rewire, remove a node, insert one at the output.
    Insertion creates and wires in one step -- exactly what the gradient lacks.
    ``allow_insert`` goes off once the task is solved and we only want it smaller.
    """
    n = g.n_nodes
    slots = g.n_inputs + n

    for j in range(n):
        for op in pool:
            if op != g.ops[j]:
                h = _clone(g)
                h.ops[j] = op
                yield h

    for j in range(n):
        node = g.n_inputs + j
        for a in range(node):
            for b in range(node):
                if (a, b) == g.src[j]:
                    continue
                h = _clone(g)
                h.src[j] = (a, b)
                yield h

    for j in range(n):
        yield _remove_node(g, j)

    if not allow_insert:
        return

    for op in pool:
        unary = op in UNARY_OPS
        for a in range(slots):
            for b in range(1 if unary else slots):
                for o in range(g.n_outputs):
                    h = _clone(g)
                    h.ops.append(op)
                    h.src.append((a, b))
                    h.thr.append(0.5)
                    h.outputs[o] = slots
                    yield h


def _remove_node(g: HardGraph, j: int) -> HardGraph:
    """Remove node ``j``, replacing every reference to it with its first input."""
    node = g.n_inputs + j
    repl = g.src[j][0]

    def m(x: int) -> int:
        if x == node:
            return repl
        return x - 1 if x > node else x

    ops = g.ops[:j] + g.ops[j + 1 :]
    src = g.src[:j] + g.src[j + 1 :]
    return HardGraph(
        task=g.task,
        n_inputs=g.n_inputs,
        n_outputs=g.n_outputs,
        ops=ops,
        src=[(m(a), m(b)) for a, b in src],
        outputs=[m(o) for o in g.outputs],
        thr=g.thr[:j] + g.thr[j + 1 :],
        meta=dict(g.meta),
    )


def _simplify(g: HardGraph, score, target: int, rounds: int = 60) -> HardGraph:
    """Drop everything the graph does not need to stay correct.

    Neutral steps accumulate junk: dead nodes, copies of inputs, extra wrappers.
    Each simplification is verified on the full table and rolled back if it breaks
    accuracy.
    """
    for _ in range(rounds):
        changed = False

        for j in range(g.n_nodes):
            h = _remove_node(g, j)
            if score(h) >= target:
                g, changed = h, True
                break
        if changed:
            continue

        # Replace an operation with a copy of one input: cheaper and clearer.
        for j in range(g.n_nodes):
            if g.ops[j] == "COPY":
                continue
            for k in (0, 1):
                if arity_of(g.ops[j]) == 1 and k == 1:
                    continue
                h = _clone(g)
                h.ops[j] = "COPY"
                h.src[j] = (g.src[j][k], 0)
                if score(h) >= target:
                    g, changed = h, True
                    break
            if changed:
                break
        if not changed:
            break

    return g


def refine_soft(
    graph: HardGraph,
    task: Task,
    max_steps: int = 150,
    seed: int = 0,
    plateau: int = 30,
    restarts: int = 4,
    max_nodes: int | None = None,
) -> RefineResult:
    """Discrete refinement for graphs containing probabilistic nodes.

    Values are probabilities, not bit masks, so every candidate is simulated in
    float and costs more -- fine for maj4's 16 rows. A row counts when the 0.5
    comparison agrees, exactly as the C++ side does it.
    """
    x, y = task.table()
    y = y.astype(np.int64)
    pool = SOFT_SAFE_OPS

    def score(g: HardGraph) -> int:
        pred = (g.simulate_all_float(x) >= 0.5).astype(np.int64)
        return int((pred == y).all(axis=1).sum())

    start = graph
    limit = max_nodes if max_nodes is not None else start.n_nodes + 6
    start_correct = score(start)
    total = len(x)

    def key(g: HardGraph) -> tuple[int, int]:
        """Accuracy first, then size: of two correct graphs the smaller wins."""
        c = score(g)
        return (c, -g.n_nodes) if c >= total else (c, 0)

    # Two starts: the graph found by the gradient and a blank slate. The gradient
    # often leaves a single random node; local search then reaches solutions of
    # different sizes, so we keep the smaller one at equal accuracy.
    seeds = [start]
    if start.n_nodes <= 2 and total <= 4096:
        seeds.append(
            HardGraph(
                task=task.name,
                n_inputs=task.n_inputs,
                n_outputs=task.n_outputs,
                ops=["AVG"] * task.n_outputs,
                src=[(0, 1)] * task.n_outputs,
                outputs=[task.n_inputs + i for i in range(task.n_outputs)],
                thr=[0.5] * task.n_outputs,
                meta=dict(graph.meta),
            )
        )

    best, best_key, total_steps = start, key(start), 0
    for seed_graph in seeds:
        for r in range(restarts):
            rng = random.Random(seed + r)
            cur, cur_key = seed_graph, key(seed_graph)
            stale = 0
            for _ in range(max_steps):
                total_steps += 1
                stale += 1
                grown = cur.n_nodes >= limit

                best_h, best_k = None, cur_key
                for h in _soft_neighbors(cur, pool, allow_insert=not grown):
                    k = key(h)
                    if k > best_k:
                        best_h, best_k = h, k
                if best_h is not None:
                    cur, cur_key, stale = best_h, best_k, 0
                    if cur_key > best_key:
                        best, best_key = cur, cur_key
                    continue

                # Local maximum: take a random neutral step to escape.
                if stale > plateau:
                    break
                moves = [
                    h
                    for h in _soft_neighbors(cur, pool, allow_insert=not grown)
                    if key(h) == cur_key
                ]
                if not moves:
                    break
                cur = rng.choice(moves)

            if best_key[0] >= total and best.n_nodes <= 2 * task.n_outputs + 1:
                break

    best = _simplify(best, score, best_key[0])
    result = best.pruned()
    return RefineResult(
        graph=result,
        accuracy=best_key[0] / total,
        correct=best_key[0],
        total=total,
        steps=total_steps,
        start_accuracy=start_correct / total,
        boolean=False,
    )
