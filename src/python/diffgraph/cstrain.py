"""Обучение концепт-графа: рестарты, расписание температуры, добивка.

Пайплайн тот же, что и для битового графа (Gumbel-Softmax + straight-through),
но задача другая, и это меняет две вещи:

1. **Батч балансируется.** Отрицательных строк в таблице большинство, и без
   баланса градиент быстро скатывается к «всегда 0». Половина батча — строки,
   где вывод существует, половина — где нет.
2. **Есть учебная программа (curriculum) для цепочек.** На одном шаге вывода
   достаточно одной связки, и градиент находит её сразу. На двух шагах нужны
   две согласованные связки; если с самого начала мешать глубины, градиент
   застревает в вырожденном оптимуме ``out = query`` (сходство с самим собой
   всегда 1). Поэтому первые ~45% шагов показываются только короткие цепи.

Дискретная добивка остаётся: она нужна не для логики (её градиент решает сам),
а как страховка и как инструмент для абляции «сколько стоит градиент».
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import torch

from .concept import ConceptDataset, ConceptTask
from .csexport import CONCEPT_OPS, OP_SETS, HardConceptGraph
from .csgraph import ConceptGraph, GraphShape


@dataclass
class ConceptTrainConfig:
    n_nodes: int = 6
    steps: int = 1000
    restarts: int = 6
    lr: float = 0.08
    tau_start: float = 2.0
    tau_end: float = 0.1
    hard_start: float = 0.35
    batch_per_class: int = 128
    eval_every: int = 25
    ops: str = "soft"           # "soft" | "bind"
    curriculum: bool = True
    range_weight: float = 0.01
    refine_steps: int = 60
    refine_rows: int = 2048
    seed: int = 0
    verbose: bool = True


@dataclass
class ConceptResult:
    task: ConceptTask
    graph: HardConceptGraph
    score: "Score"
    acc_gradient: float
    mae_gradient: float
    refined: bool
    seconds: float
    config: ConceptTrainConfig
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def solved(self) -> bool:
        return self.score.correct == self.score.n and self.score.mae < 1e-4

    def summary(self) -> dict[str, Any]:
        return {
            "task": self.task.name,
            "width": self.graph.width,
            "channels": list(self.graph.channels),
            "nodes": self.graph.n_nodes,
            "inputs": self.graph.n_channels,
            "accuracy": round(self.score.accuracy, 6),
            "correct": self.score.correct,
            "rows": self.score.n,
            "mae": round(self.score.mae, 8),
            "max_err": round(self.score.max_err, 8),
            "accuracy_gradient": round(self.acc_gradient, 6),
            "mae_gradient": round(self.mae_gradient, 8),
            "refined": self.refined,
            "solved": self.solved,
            "seconds": round(self.seconds, 2),
            "structure": self.graph.text(),
        }


@dataclass
class Score:
    correct: int
    n: int
    mae: float
    max_err: float = 0.0

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    def key(self) -> tuple[int, float]:
        return (self.correct, -self.mae)


def _score(graph: HardConceptGraph, x: np.ndarray, y: np.ndarray) -> Score:
    pred = graph.confidence(x)
    err = np.abs(pred - y)
    got = pred >= 0.5
    want = np.asarray(y) >= 0.5
    return Score(
        correct=int((got == want).sum()),
        n=int(len(y)),
        mae=float(err.mean()),
        max_err=float(err.max()),
    )


def _batch(
    rng: np.random.Generator,
    pos: np.ndarray,
    neg: np.ndarray,
    k: int,
) -> np.ndarray:
    """Поровну положительных и отрицательных строк."""
    pick = []
    if len(pos):
        pick.append(rng.choice(pos, size=min(k, len(pos)), replace=len(pos) < k))
    if len(neg):
        pick.append(rng.choice(neg, size=min(k, len(neg)), replace=len(neg) < k))
    if not pick:
        raise RuntimeError("пустой батч")
    return np.concatenate(pick)


def train_concept(
    task: ConceptTask,
    cfg: ConceptTrainConfig | None = None,
    full: ConceptDataset | None = None,
    train: ConceptDataset | None = None,
) -> ConceptResult:
    """Обучить структуру и вернуть затвердевший граф с оценкой на полной таблице."""
    cfg = cfg or ConceptTrainConfig()
    full = full or task.rows("full")
    train = train or task.rows("train")

    x_full = full.x
    y_full = full.y
    x_train = train.x
    y_train = train.y

    pos = np.nonzero(y_train >= 0.5)[0]
    neg = np.nonzero(y_train < 0.5)[0]
    shallow = train.depth == 1
    pos_sh = np.nonzero((y_train >= 0.5) & shallow)[0]
    neg_sh = np.nonzero((y_train < 0.5) & shallow)[0]

    ops = OP_SETS[cfg.ops]
    shape = GraphShape(
        n_channels=task.n_channels,
        n_nodes=cfg.n_nodes,
        width=task.width,
        query_channel=task.query_channel,
    )
    rng = np.random.default_rng(cfg.seed)
    started = time.perf_counter()

    best: tuple[Score, HardConceptGraph, float, float] | None = None
    history: list[dict[str, Any]] = []

    for restart in range(cfg.restarts):
        model = ConceptGraph(shape, ops=ops, seed=cfg.seed + restart)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        xb_full = torch.from_numpy(x_train)
        yb_full = torch.from_numpy(y_train).view(-1, 1)

        best_local: tuple[Score, HardConceptGraph, float, float] | None = None
        for step in range(cfg.steps):
            t = step / max(1, cfg.steps - 1)
            tau = cfg.tau_end + 0.5 * (cfg.tau_start - cfg.tau_end) * (
                1.0 + math.cos(math.pi * t)
            )
            hard = t >= cfg.hard_start
            phase_shallow = cfg.curriculum and t < 0.45
            p, n = (pos_sh, neg_sh) if phase_shallow else (pos, neg)
            if len(p) == 0 or len(n) == 0:
                p, n = pos, neg
            idx = _batch(rng, p, n, cfg.batch_per_class)

            out, aux = model(
                xb_full[idx], tau=tau, hard=hard, noise=True, soft_out=True
            )
            loss = torch.nn.functional.mse_loss(out, yb_full[idx])
            loss = loss + cfg.range_weight * aux["range_penalty"]
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % cfg.eval_every == 0 or step == cfg.steps - 1:
                cand = model.hard_structure(
                    task=task.name,
                    channels=task.channels,
                    n_concepts=task.n_concepts,
                    conf_grid=task.conf_grid,
                    meta={"seed": cfg.seed, "restart": restart, "step": step},
                )
                sc = _score(cand, x_full, y_full)
                history.append({
                    "restart": restart, "step": step, "accuracy": sc.accuracy,
                    "mae": sc.mae, "nodes": cand.n_nodes,
                })
                if cfg.verbose:
                    print(
                        f"      r{restart} шаг {step:4d}: "
                        f"точность {sc.accuracy * 100:6.2f}%  "
                        f"ошибка {sc.mae:.6f}  узлов {cand.n_nodes}"
                    )
                if best_local is None or sc.key() > best_local[0].key():
                    best_local = (sc, cand, sc.accuracy, sc.mae)
                if best is None or sc.key() > best[0].key():
                    best = (sc, cand, sc.accuracy, sc.mae)
                if sc.correct == sc.n and sc.mae < 1e-5:
                    break

        assert best_local is not None
        if cfg.verbose:
            sc, g, _, _ = best_local
            print(
                f"    рестарт {restart}: {sc.accuracy * 100:.2f}%  "
                f"ошибка {sc.mae:.6f}  узлов {g.n_nodes}"
            )
            print("    " + g.text().replace("\n", "\n    "))
        if best is not None and best[0].correct == best[0].n and best[0].mae < 1e-5:
            break

    assert best is not None
    score, graph, acc_grad, mae_grad = best

    # ---- дискретная добивка --------------------------------------------
    refined = False
    if cfg.refine_steps > 0 and not (score.correct == score.n and score.mae < 1e-5):
        t0 = time.perf_counter()
        graph = refine_concept(graph, full, cfg.refine_steps, cfg.refine_rows, cfg.seed)
        new_score = _score(graph, x_full, y_full)
        refined = True
        if cfg.verbose:
            print(
                f"    добивка: {score.accuracy * 100:.2f}% -> "
                f"{new_score.accuracy * 100:.2f}%  "
                f"({time.perf_counter() - t0:.1f} c)"
            )
        score = new_score

    return ConceptResult(
        task=task,
        graph=graph,
        score=score,
        acc_gradient=acc_grad,
        mae_gradient=mae_grad,
        refined=refined,
        seconds=time.perf_counter() - started,
        config=cfg,
        history=history,
    )


# ---------------------------------------------------------------------------
#  Дискретная добивка
# ---------------------------------------------------------------------------
def _subset(ds: ConceptDataset, rows: int, seed: int) -> ConceptDataset:
    """Стратифицированная подвыборка: половина положительных, половина нет."""
    if rows >= ds.n_rows:
        return ds
    rng = np.random.default_rng(seed)
    pos = np.nonzero(ds.y >= 0.5)[0]
    neg = np.nonzero(ds.y < 0.5)[0]
    k = rows // 2
    pick = np.concatenate((
        rng.choice(pos, size=min(k, len(pos)), replace=False),
        rng.choice(neg, size=min(k, len(neg)), replace=False),
    ))
    pick.sort()
    return ds.subset(pick)


def _neighbors(g: HardConceptGraph) -> Iterable[HardConceptGraph]:
    """Один дискретный шаг: операция, ребро, выход, вставка связки."""
    n_ch = g.n_channels
    n = g.n_nodes

    def clone(**changes: Any) -> HardConceptGraph:
        data = {
            "task": g.task, "channels": g.channels, "width": g.width,
            "ops": list(g.ops), "src": list(g.src), "out": list(g.out),
            "thr": list(g.thr), "query_channel": g.query_channel,
            "n_concepts": g.n_concepts, "conf_grid": g.conf_grid,
            "meta": dict(g.meta),
        }
        data.update(changes)
        return HardConceptGraph(**data)

    # 1. смена операции
    for j in range(n):
        for op in CONCEPT_OPS:
            if op == g.ops[j]:
                continue
            ops = list(g.ops)
            ops[j] = op
            if _valid(g, ops, g.src, g.out):
                yield clone(ops=ops)

    # 2. смена источника
    slots = n_ch + n
    for j in range(n):
        for arg in (0, 1):
            for s in range(n_ch + j):
                if g.src[j][arg] == s:
                    continue
                src = list(g.src)
                pair = list(src[j])
                pair[arg] = s
                src[j] = (pair[0], pair[1])
                yield clone(src=src)

    # 3. смена выходного узла
    for o in range(len(g.out)):
        for s in range(n_ch + n):
            if g.out[o] == s:
                continue
            out = list(g.out)
            out[o] = s
            yield clone(out=out)

    # 4. вставка связки перед выходом: out = BIND(out, x). Именно этот шаг
    #    достраивает цепочку, когда градиент нашёл первую связку.
    for s in range(n_ch + n):
        ops = list(g.ops) + ["BIND"]
        src = list(g.src) + [(g.out[0], s)]
        thr = list(g.thr) + [0.0]
        out = list(g.out)
        out[0] = n_ch + n
        yield clone(ops=ops, src=src, thr=thr, out=out)


def _valid(g: HardConceptGraph, ops: list[str], src: list[tuple[int, int]],
           out: list[int]) -> bool:
    """DAG-инвариант: узел читает только более ранние слоты."""
    n_ch = g.n_channels
    for j, (a, b) in enumerate(src):
        if a >= n_ch + j or b >= n_ch + j:
            return False
    for o in out:
        if o >= n_ch + len(src):
            return False
    return True


def refine_concept(
    graph: HardConceptGraph,
    full: ConceptDataset,
    steps: int,
    rows: int,
    seed: int = 0,
) -> HardConceptGraph:
    """Локальный поиск по дискретным правкам.

    Оценка идёт на подвыборке (быстро), итоговая точность всегда считается на
    полной таблице. Принимается только строгое улучшение; на плато делается
    случайный нейтральный шаг, чтобы не застрять.
    """
    rng = random.Random(seed)
    sample = _subset(full, rows, seed)

    def score(g: HardConceptGraph) -> tuple[int, float]:
        return _score(g, sample.x, sample.y).key()

    cur = graph
    best = graph
    cur_key = score(cur)
    best_key = score(best)
    plateau = 0

    for _ in range(steps):
        moved = False
        for cand in _neighbors(cur):
            k = score(cand)
            if k > cur_key:
                cur, cur_key = cand, k
                if k > best_key:
                    best, best_key = cand, k
                    plateau = 0
                moved = True
                break
        if not moved:
            plateau += 1
            if plateau > 8:
                break
            # Случайный нейтральный шаг: меняем одно ребро.
            n_ch, n = cur.n_channels, cur.n_nodes
            j = rng.randrange(n)
            arg = rng.randrange(2)
            src = list(cur.src)
            pair = list(src[j])
            pair[arg] = rng.randrange(n_ch + j)
            src[j] = (pair[0], pair[1])
            cur = HardConceptGraph(
                task=cur.task, channels=cur.channels, width=cur.width,
                ops=list(cur.ops), src=src, out=list(cur.out), thr=list(cur.thr),
                query_channel=cur.query_channel, n_concepts=cur.n_concepts,
                conf_grid=cur.conf_grid, meta=dict(cur.meta),
            )
            cur_key = score(cur)

    best = best.pruned()
    # Оценка на полной таблице: подвыборка могла обмануть.
    if _score(best, full.x, full.y).key() < _score(graph, full.x, full.y).key():
        return graph
    return best
