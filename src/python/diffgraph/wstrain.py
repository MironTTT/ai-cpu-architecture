"""Обучение графа на словах: та же схема, что на этапе 5, но потеря другая.

Какая потеря используется
-------------------------
Основная — **перекрёстная энтропия по лексикону**::

    ``L = -log softmax_w( cos(out, W_w) / τ )[ответ]``

Это буквально то, что потом измеряется (``argmax`` по косинусу), только
дифференцируемое по всем 500 кандидатам сразу: правильное слово тянется к
выходу, остальные 499 отталкиваются. Вторая, ``loss="cos"``, — наивная
``1 - cos(out, W_ответ)``.

Обе работают: на ``svo1`` обе доходят до 100% за 50 шагов, разница лишь в
скорости (перекрёстная энтропия — вдвое быстрее: 1.0 с против 2.1 с на один
рестарт). Наивная потеря не вырождена, потому что ``out = fact`` даёт
``cos(fact, S) ≈ 0``: слагаемые связаны с **разными** ролями, и произведение
роль-векторов «расцепляет» их со словом. Косинус 0.577 появляется только после
правильного развязывания. Но перекрёстная энтропия всё равно лучше: она
оптимизирует ровно тот критерий, который проверяется в отчёте.

Схема обучения
--------------
Та же, что в ``cstrain``: несколько рестартов, температура Gumbel-Softmax по
косинусу от 2.0 до 0.1, затвердевание после 35% шагов, оценка на подвыборке,
лучший рестарт — по числу верных ответов. Никаких «написанных руками» связей:
если граф нашёл ``BIND``, это видно в структуре, и её можно проверить глазами.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .csexport import CONCEPT_OPS, OP_SETS
from .word import WordDataset, WordTask
from .wsexport import HardWordGraph, WordScore
from .wsgraph import WordGraph, WordShape, cosine


@dataclass
class WordTrainConfig:
    """Гиперпараметры. Значения по умолчанию подобраны под 500 слов."""

    n_nodes: int = 4
    steps: int = 700
    restarts: int = 3
    lr: float = 0.05
    tau_start: float = 2.0
    tau_end: float = 0.1
    hard_start: float = 0.35
    batch: int = 128
    eval_every: int = 50
    eval_rows: int = 1024
    softmax_tau: float = 0.1
    loss: str = "ce"          # "ce" — по лексикону, "cos" — наивная (для абляций)
    ops: str = "soft"         # "soft" — все пять, "bind" — только BIND и NEG
    refine_steps: int = 0
    refine_rows: int = 512
    curriculum: bool = False
    early_stop: bool = True
    stop_nodes: int = 2
    seed: int = 0
    verbose: bool = True


@dataclass
class WordResult:
    """Итог обучения: затвердевший граф и все измерения."""

    task: WordTask
    graph: HardWordGraph
    score: WordScore
    score_train: WordScore
    score_unseen: WordScore
    acc_gradient: float
    loss_final: float
    seconds: float
    config: WordTrainConfig
    history: list[dict[str, Any]] = field(default_factory=list)
    refined: bool = False

    def summary(self) -> str:
        return (
            f"{self.task.name}: узлов {self.graph.n_nodes} (глубина {self.graph.depth}), "
            f"точность {self.score.accuracy * 100:.2f}% на {self.score.n_rows} строках; "
            f"знакомые слова {self.score_train.accuracy * 100:.2f}%, "
            f"незнакомые {self.score_unseen.accuracy * 100:.2f}%; "
            f"cos правильного слова {self.score.mean_cos:.4f}; "
            f"{self.seconds:.1f} c"
        )


def _subset_idx(n: int, rows: int, seed: int) -> np.ndarray:
    if rows >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    pick = rng.choice(n, size=rows, replace=False)
    pick.sort()
    return pick


def _valid_word(g: HardWordGraph, src: list[tuple[int, int]], out: list[int]) -> bool:
    n_ch = g.n_inputs
    for j, (a, b) in enumerate(src):
        if a >= n_ch + j or b >= n_ch + j:
            return False
    return all(o < n_ch + len(src) for o in out)


def _neighbors_word(
    g: HardWordGraph, ops: tuple[str, ...] = CONCEPT_OPS
) -> Iterable[HardWordGraph]:
    """Дискретные правки: операция, ребро, выход, вставка связки.

    ``ops`` — допустимый набор операций. На этапе 7 он бывает шире ``CONCEPT_OPS``
    (``affine`` добавляет ``PLUS``/``MINUS``), и локальный поиск обязан
    пользоваться тем же набором, что и градиент, иначе добивка «не видит»
    правильной операции и портит найденное.
    """
    from dataclasses import replace

    n_ch, n = g.n_inputs, g.n_nodes

    def clone(**changes: Any) -> HardWordGraph:
        data = {
            "task": g.task, "channels": g.channels, "width": g.width,
            "kind": g.kind, "n_words": g.n_words,
            "query_channels": g.query_channels, "ops": list(g.ops),
            "src": list(g.src), "out": list(g.out), "thr": list(g.thr),
            "dataset": dict(g.dataset), "meta": dict(g.meta),
        }
        data.update(changes)
        return replace(g, **data)

    for j in range(n):
        for op in ops:
            if op == g.ops[j]:
                continue
            ops_new = list(g.ops)
            ops_new[j] = op
            if _valid_word(g, g.src, g.out):
                yield clone(ops=ops_new)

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

    for o in range(len(g.out)):
        for s in range(n_ch + n):
            if g.out[o] == s:
                continue
            out = list(g.out)
            out[o] = s
            yield clone(out=out)

    for s in range(n_ch + n):
        for op in ops:
            yield clone(
                ops=list(g.ops) + [op],
                src=list(g.src) + [(g.out[0], s)],
                thr=list(g.thr) + [0.0],
                out=[n_ch + n],
            )


def refine_word(
    graph: HardWordGraph,
    full: WordDataset,
    steps: int,
    rows: int,
    seed: int = 0,
    ops: tuple[str, ...] = CONCEPT_OPS,
    exclude: np.ndarray | None = None,
) -> HardWordGraph:
    """Локальный поиск по дискретным правкам (страховка, если градиент застрял)."""
    rng = random.Random(seed)
    idx = _subset_idx(full.n_rows, rows, seed)
    x_s, y_s = full.x[idx], full.y[idx]
    ex_s = None if exclude is None else exclude[idx]

    def score(g: HardWordGraph) -> tuple[int, float]:
        sc = g.evaluate(x_s, y_s, ex_s)
        return (sc.n_correct, sc.mean_cos)

    cur, best = graph, graph
    cur_key = best_key = score(cur)
    plateau = 0
    for _ in range(steps):
        moved = False
        for cand in _neighbors_word(cur, ops):
            k = score(cand)
            if k > cur_key:
                cur, cur_key = cand, k
                if k > best_key:
                    best, best_key, plateau = cand, k, 0
                moved = True
                break
        if not moved:
            plateau += 1
            if plateau > 6:
                break
            n_ch, n = cur.n_inputs, cur.n_nodes
            j = rng.randrange(n)
            arg = rng.randrange(2)
            src = list(cur.src)
            pair = list(src[j])
            pair[arg] = rng.randrange(n_ch + j)
            src[j] = (pair[0], pair[1])
            from dataclasses import replace

            cur = replace(cur, src=src)
            cur_key = score(cur)
    best = best.pruned()
    if score(best) < score(graph):
        return graph
    return best


def train_word(
    task: WordTask,
    cfg: WordTrainConfig | None = None,
    full: WordDataset | None = None,
    train: WordDataset | None = None,
) -> WordResult:
    """Обучить структуру графа и вернуть затвердевший граф с оценкой."""
    cfg = cfg or WordTrainConfig()
    full = full or task.rows("full")
    train = train or task.rows("train")

    lex = task.lexicon
    words_np = np.ascontiguousarray(lex.words()[: task.n_words], dtype=np.float32)
    words_t = torch.from_numpy(words_np)
    words_norm = words_t / words_t.norm(dim=1, keepdim=True).clamp_min(1e-9)

    ops = OP_SETS[cfg.ops]
    shape = WordShape(
        n_channels=task.n_channels,
        n_nodes=cfg.n_nodes,
        width=task.width,
        query_channel=0,
        n_outputs=1,
    )
    rng = np.random.default_rng(cfg.seed)
    started = time.perf_counter()

    x_full = full.x
    y_full = full.y
    excl_full = getattr(full, "exclude", None)
    x_train = train.x
    y_train = train.y.astype(np.int64)
    excl_train = getattr(train, "exclude", None)

    eval_idx = _subset_idx(train.n_rows, cfg.eval_rows, cfg.seed + 99)
    x_eval = torch.from_numpy(np.ascontiguousarray(x_train[eval_idx]))
    y_eval = torch.from_numpy(y_train[eval_idx])
    excl_eval = None if excl_train is None else excl_train[eval_idx]

    best: tuple[tuple[int, float], HardWordGraph, float, float] | None = None
    history: list[dict[str, Any]] = []

    for restart in range(cfg.restarts):
        # Гумбель-шум в forward берётся из глобального генератора torch, поэтому
        # без этого вызова два запуска одной команды давали разные (эквивалентные,
        # но разные по записи) деревья: BIND(q_role, BIND(q_clause, fact)) или
        # BIND(q_clause, BIND(fact, q_role)). Инициализация уже сеялась, шум — нет.
        torch.manual_seed(cfg.seed + restart)
        model = WordGraph(shape, ops=ops, seed=cfg.seed + restart)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        xb = torch.from_numpy(x_train)
        yb = torch.from_numpy(y_train)

        for step in range(cfg.steps):
            t = step / max(1, cfg.steps - 1)
            tau = cfg.tau_end + 0.5 * (cfg.tau_start - cfg.tau_end) * (
                1.0 + math.cos(math.pi * t)
            )
            hard = t >= cfg.hard_start
            idx = rng.integers(0, train.n_rows, size=cfg.batch)

            out, _ = model(xb[idx], tau=tau, hard=hard, noise=True, soft_out=True)
            if cfg.loss == "ce":
                o = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                logits = (o @ words_norm.T) / cfg.softmax_tau
                loss = F.cross_entropy(logits, yb[idx])
            else:
                loss = (1.0 - cosine(out, words_t[yb[idx]])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % cfg.eval_every == 0 or step == cfg.steps - 1:
                cand = model.hard_structure(
                    task=task.name,
                    channels=task.channels,
                    kind=task.kind,
                    n_words=task.n_words,
                    query_channels=task.query_channels,
                    meta={"seed": cfg.seed, "restart": restart, "step": step},
                )
                sc = _score_eval(cand, x_eval, y_eval, excl_eval)
                history.append({
                    "restart": restart, "step": step,
                    "accuracy": sc[0], "mean_cos": sc[1], "nodes": cand.n_nodes,
                    "loss": float(loss.detach()),
                })
                if cfg.verbose:
                    print(
                        f"      r{restart} шаг {step:4d}: "
                        f"точность {sc[0] * 100:6.2f}%  cos {sc[1]:.4f}  "
                        f"узлов {cand.n_nodes}"
                    )
                # Из двух одинаково точных графов лучше тот, где узлов меньше:
                # лишний узел почти всегда означает, что поиск нашёл решение
                # «в обход» (например, домножил ответ на fact⊙fact).
                key = (sc[0], -cand.n_nodes, sc[1])
                if best is None or key > best[0]:
                    best = (key, cand, sc[0], float(loss.detach()))
                # 100% на подвыборке и граф уже минимален — дальше только
                # подгонка отрывов. Останавливаемся, чтобы не жечь время.
                if cfg.early_stop and sc[0] == 1.0 and cand.n_nodes <= cfg.stop_nodes:
                    break
        if (best is not None and best[0][0] == 1
                and best[1].n_nodes <= cfg.stop_nodes):
            break

    assert best is not None
    _, graph, acc_grad, loss_final = best

    refined = False
    if cfg.refine_steps > 0:
        t0 = time.perf_counter()
        graph = refine_word(
            graph, full, cfg.refine_steps, cfg.refine_rows, cfg.seed, ops,
            excl_full,
        )
        refined = True
        if cfg.verbose:
            print(f"    добивка: ({time.perf_counter() - t0:.1f} c)")

    graph = graph.pruned()
    score = graph.evaluate(x_full, y_full, excl_full)
    seen = full.seen
    score_train = (
        graph.evaluate(x_full[seen], y_full[seen],
                       None if excl_full is None else excl_full[seen])
        if seen.any() else WordScore()
    )
    unseen = ~seen
    score_unseen = (
        graph.evaluate(x_full[unseen], y_full[unseen],
                       None if excl_full is None else excl_full[unseen])
        if unseen.any() else WordScore()
    )

    return WordResult(
        task=task,
        graph=graph,
        score=score,
        score_train=score_train,
        score_unseen=score_unseen,
        acc_gradient=acc_grad,
        loss_final=loss_final,
        seconds=time.perf_counter() - started,
        config=cfg,
        history=history,
        refined=refined,
    )


def _score_eval(
    g: HardWordGraph,
    x: torch.Tensor,
    y: torch.Tensor,
    exclude: np.ndarray | None = None,
) -> tuple[float, float]:
    """Быстрая оценка на подвыборке: точность и средний косинус."""
    sc = g.evaluate(x.numpy(), y.numpy(), exclude)
    return (round(sc.accuracy, 6), round(sc.mean_cos, 6))
