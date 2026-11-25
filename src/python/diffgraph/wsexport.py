"""Экспорт графа на словах в JSON и независимое исполнение на numpy.

Зачем отдельный модуль
----------------------
``csexport.HardConceptGraph`` исполняет граф, у которого ответ — число из
``[0, 1]``. Здесь ответ — слово, поэтому отличаются две вещи: считывание
(поиск по лексикону) и разметка JSON (в ней появляется ``lexicon`` и параметры
генератора таблицы). Всё остальное — те же поля ``nodes/in/outputs``, чтобы
C++ мог разобрать файл тем же кодом.

Проверка независимости
----------------------
``simulate`` — это numpy-реализация ядра, написанная отдельно от C++ и от
torch. Совпадение трёх реализаций (Python-torch, Python-numpy, C++) на одной
таблице и есть доказательство, что граф экспортирован корректно.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .csexport import CONCEPT_UNARY, apply_concept, arity_of
from .lexicon import WORDS, Lexicon, get_lexicon
from .wsgraph import retrieve


@dataclass
class WordScore:
    """Результат поиска по лексикону."""

    n_rows: int = 0
    n_correct: int = 0
    accuracy: float = 0.0
    mean_cos: float = 0.0
    min_margin: float = 0.0
    mean_margin: float = 0.0
    median_margin: float = 0.0

    def summary(self) -> str:
        return (
            f"{self.accuracy * 100:6.2f}%  ({self.n_correct}/{self.n_rows})  "
            f"cos={self.mean_cos:.4f}  margin: min {self.min_margin:+.3f}, "
            f"медиана {self.median_margin:+.3f}"
        )


def score_outputs(
    cos: np.ndarray, y: np.ndarray
) -> WordScore:
    """Посчитать точность и отрывы по матрице косинусов ``[N, n_words]``."""
    n, nw = cos.shape
    pred = cos.argmax(axis=1)
    correct = cos[np.arange(n), y]
    masked = cos.copy()
    masked[np.arange(n), y] = -np.inf
    best_wrong = masked.max(axis=1)
    margin = correct - best_wrong
    return WordScore(
        n_rows=int(n),
        n_correct=int((pred == y).sum()),
        accuracy=float((pred == y).mean()) if n else 0.0,
        mean_cos=float(correct.mean()) if n else 0.0,
        min_margin=float(margin.min()) if n else 0.0,
        mean_margin=float(margin.mean()) if n else 0.0,
        median_margin=float(np.median(margin)) if n else 0.0,
    )


def analyze_word(graph: "HardWordGraph", ds: Any) -> dict[str, Any]:
    """Полный разбор качества: точность, косинус, отрывы, срезы.

    Один прогон по таблице даёт всё: и ответы, и матрицу косинусов. Срезы —
    по ролям вопросов, по глубине (простая/составная строка) и по знакомству
    слов с обучением.
    """
    from .word import ROLE_ORDER

    pred, cos = graph.predict(ds.x, exclude=getattr(ds, "exclude", None))
    n = int(ds.n_rows)
    y = np.asarray(ds.y, dtype=np.int64)
    idx = np.arange(n)
    correct = pred == y
    c_correct = cos[idx, y]
    masked = cos.copy()
    masked[idx, y] = -np.inf
    margin = c_correct - masked.max(axis=1)

    simple = np.asarray(ds.simple, dtype=bool)
    terms = np.where(simple, 1, ds.task.n_clauses)
    theory = float(np.mean(1.0 / np.sqrt(3.0 * terms)))

    seen = np.asarray(ds.seen, dtype=bool)
    out: dict[str, Any] = {
        "rows": n,
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()) if n else 0.0,
        "mean_cos": float(c_correct.mean()) if n else 0.0,
        "cos_theory": theory,
        "min_margin": float(margin.min()) if n else 0.0,
        "mean_margin": float(margin.mean()) if n else 0.0,
        "median_margin": float(np.median(margin)) if n else 0.0,
        "accuracy_seen": float(correct[seen].mean()) if seen.any() else None,
        "accuracy_unseen": float(correct[~seen].mean()) if (~seen).any() else None,
        "rows_seen": int(seen.sum()),
        "rows_unseen": int((~seen).sum()),
        "by_role": {
            name: (float(correct[ds.role == i].mean()) if (ds.role == i).any() else None)
            for i, name in enumerate(ROLE_ORDER)
        },
        "by_depth": {
            "простая": float(correct[simple].mean()) if simple.any() else None,
            "составная": float(correct[~simple].mean()) if (~simple).any() else None,
        },
    }
    return out


@dataclass
class HardWordGraph:
    """Затвердевший граф: операции и связи — целые числа, пороги — числа."""

    task: str
    channels: tuple[str, ...]
    width: int
    kind: str
    n_words: int
    query_channels: tuple[int, ...]
    ops: list[str]
    src: list[tuple[int, int]]
    out: list[int]
    thr: list[float] = field(default_factory=list)
    dataset: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def n_inputs(self) -> int:
        return len(self.channels)

    @property
    def n_nodes(self) -> int:
        return len(self.ops)

    @property
    def lexicon(self) -> Lexicon:
        return get_lexicon(self.kind, self.width)

    # ------------------------------------------------------------------
    def simulate(self, x: np.ndarray) -> np.ndarray:
        """Прогнать таблицу: ``x [N, K, width]`` -> ``out [N, width]``.

        Узлы применяются по всем строкам сразу: значение слота — массив
        ``[N, width]``, а операция поэлементна, поэтому цикл идёт по узлам
        (их 2–4), а не по строкам (их 15 000).
        """
        x = np.asarray(x, dtype=np.float32)
        vals: list[np.ndarray] = [x[:, k, :] for k in range(self.n_inputs)]
        for j, op in enumerate(self.ops):
            a = vals[self.src[j][0]]
            b = None if op in CONCEPT_UNARY else vals[self.src[j][1]]
            th = self.thr[j] if j < len(self.thr) else 0.0
            vals.append(apply_concept(op, a, b, th))
        out = np.zeros((x.shape[0], self.width), dtype=np.float32)
        for w, s in zip(self.out_weights(), self.out):
            out += w * vals[s]
        return out

    def out_weights(self) -> list[float]:
        """В затвердевшем графе выход — один слот (вес 1)."""
        return [1.0] * len(self.out)

    # ------------------------------------------------------------------
    def predict(
        self,
        x: np.ndarray,
        chunk: int = 4096,
        exclude: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(индексы слов, косинусы [N, n_words])``.

        Таблица прогоняется кусками: на 15 000 строках сразу пришлось бы держать
        по вектору ``[N, width]`` на каждый слот, а это сотни мегабайт. Кусок в
        4096 строк даёт пик около 60 МБ и ту же точность.

        ``exclude [N, k]`` — индексы слов, которые нельзя выбирать ответом.
        Нужно ровно для одного: в аналогиях ``A − B + C`` сам ``A`` почти всегда
        ближе всех к ``A − B + C`` (``cos(king, king − man + woman) = 0.86``), и
        без исключения входов задача измеряла бы не аналогию, а тождество. Это
        стандартная практика в литературе по word2vec-аналогиям, и она
        применяется **одинаково** в Python и в C++ (в отчёте видно и число без
        исключения).
        """
        x = np.asarray(x, dtype=np.float32)
        words = self.lexicon.words()[: self.n_words]
        cos_parts: list[np.ndarray] = []
        for i in range(0, x.shape[0], chunk):
            out = self.simulate(x[i : i + chunk])
            cos = retrieve(out, words)
            if exclude is not None:
                ex = np.asarray(exclude)
                block = ex[i : i + chunk]
                rows = np.arange(cos.shape[0])[:, None]
                cos[rows, block] = -2.0
            cos_parts.append(cos)
        cos = np.concatenate(cos_parts, axis=0) if cos_parts else np.zeros((0, self.n_words))
        return cos.argmax(axis=1), cos

    def evaluate(
        self, x: np.ndarray, y: np.ndarray, exclude: np.ndarray | None = None
    ) -> WordScore:
        _, cos = self.predict(x, exclude=exclude)
        return score_outputs(cos, np.asarray(y, dtype=np.int64))

    # ------------------------------------------------------------------
    def text(self) -> str:
        """Структура в читаемом виде."""
        def nm(i: int) -> str:
            return self.channels[i] if i < self.n_inputs else f"n{i - self.n_inputs}"

        lines = []
        for j, op in enumerate(self.ops):
            a = nm(self.src[j][0])
            if op in CONCEPT_UNARY:
                lines.append(f"n{j} = {op}({a})")
            else:
                lines.append(f"n{j} = {op}({a}, {nm(self.src[j][1])})")
        qs = " × ".join(nm(c) for c in self.query_channels)
        lines.append(f"ответ = поиск по лексикону среди {self.n_words} слов")
        lines.append(f"вопрос: {qs}")
        return "\n".join(lines)

    @property
    def depth(self) -> int:
        """Сколько связок в самой длинной цепочке до выхода."""
        depth = [0] * (self.n_inputs + self.n_nodes)
        for j in range(self.n_nodes):
            a, b = self.src[j]
            d = depth[a] + 1
            if self.ops[j] not in CONCEPT_UNARY:
                d = max(d, depth[b] + 1)
            depth[self.n_inputs + j] = d
        return max((depth[s] for s in self.out), default=0)

    # ------------------------------------------------------------------
    def pruned(self) -> "HardWordGraph":
        """Выбросить узлы, от которых ничего не зависит."""
        keep: set[int] = set()
        stack = list(self.out)
        while stack:
            s = stack.pop()
            if s < self.n_inputs or s in keep:
                continue
            keep.add(s)
            a, b = self.src[s - self.n_inputs]
            stack.extend([a, b])
        if len(keep) == self.n_nodes:
            return self

        order = sorted(keep)
        new_id = {old: self.n_inputs + i for i, old in enumerate(order)}
        ops, src, thr = [], [], []
        for old in order:
            j = old - self.n_inputs
            ops.append(self.ops[j])

            def remap(i: int) -> int:
                return i if i < self.n_inputs else new_id[i]

            src.append((remap(self.src[j][0]), remap(self.src[j][1])))
            thr.append(self.thr[j] if j < len(self.thr) else 0.0)
        out = [new_id[s] if s >= self.n_inputs else s for s in self.out]
        return replace(self, ops=ops, src=src, thr=thr, out=out)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        nodes: list[dict[str, Any]] = [{"op": "INPUT"} for _ in range(self.n_inputs)]
        for j, op in enumerate(self.ops):
            node: dict[str, Any] = {"op": op, "in": [self.src[j][0], self.src[j][1]]}
            if op == "GATE":
                node["thr"] = round(float(self.thr[j]), 6) if j < len(self.thr) else 0.0
            nodes.append(node)
        return {
            "format": "diffgraph",
            "version": 1,
            "mode": "word",
            "task": self.task,
            "width": self.width,
            "n_inputs": self.n_inputs,
            "n_outputs": 1,
            "execution": "float",
            "channels": list(self.channels),
            "readout": {
                "query_channels": list(self.query_channels),
                "reduce": "argmax_cos",
                "lexicon": self.kind,
                "n_words": self.n_words,
                "outputs": list(self.out),
            },
            "nodes": nodes,
            "outputs": [self.out[0]],
            "dataset": dict(self.dataset),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HardWordGraph":
        if d.get("mode") != "word":
            raise ValueError("это не граф на словах")
        nodes = d["nodes"]
        ops, src, thr = [], [], []
        for n in nodes:
            op = str(n["op"]).upper()
            if op == "INPUT":
                continue
            ops.append(op)
            a, b = (list(n.get("in", [-1, -1])) + [-1, -1])[:2]
            src.append((int(a), int(b)))
            thr.append(float(n.get("thr", 0.0)))
        rd = d.get("readout", {})
        return cls(
            task=str(d["task"]),
            channels=tuple(str(c) for c in d["channels"]),
            width=int(d["width"]),
            kind=str(rd.get("lexicon", d.get("dataset", {}).get("lexicon", "hash"))),
            n_words=int(rd.get("n_words", d.get("dataset", {}).get("n_words", len(WORDS)))),
            query_channels=tuple(int(c) for c in rd.get("query_channels", [1])),
            ops=ops,
            src=src,
            out=[int(o) for o in d.get("outputs", rd.get("outputs", [len(nodes) - 1]))],
            thr=thr,
            dataset=dict(d.get("dataset", {})),
            meta=dict(d.get("meta", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "HardWordGraph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    # ------------------------------------------------------------------
    def verify_dataset(self) -> tuple[bool, str]:
        """Сверить контрольные суммы с таблицей, сгенерированной заново."""
        from .word import WordTask

        ds = self.dataset
        if not ds:
            return False, "в файле нет описания таблицы"
        if self.kind.startswith("glove"):
            # Этап 7: у задачи свой генератор строк (факты, цепочки, аналогии).
            from .semtask import task_from_dataset

            task = task_from_dataset(ds, self.kind, self.width, self.channels)
        else:
            task = WordTask(
                name=str(ds.get("task", self.task)),
                channels=self.channels,
                n_clauses=int(ds.get("n_clauses", 1)),
                n_triples=int(ds.get("n_triples", 0)),
                n_simple=int(ds.get("n_simple", 0)),
                kind=self.kind,
                width=self.width,
            )
        table = task.rows("full")
        sx, sy = table.checksums()
        ok = (
            abs(sx - float(ds.get("sum_x", sx))) < 1e-2
            and abs(sy - float(ds.get("sum_y", sy))) < 1e-9
        )
        return ok, f"x={sx:.4f} y={sy:.4f}"
