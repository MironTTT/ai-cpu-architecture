"""Stage 7 tasks: real-world facts, transitivity, analogies.

Binding formulas match stage 6; only words and codebook change. Analogy needs
vector meaning; its ceiling is GloVe's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .semantic import SemanticSpace, get_semantic_space
from .word import WordTask


#: Animal food. The first entry is the most typical one.
FOODS: dict[str, tuple[str, ...]] = {
    "dog": ("meat", "bone", "rice"),
    "cat": ("fish", "milk", "meat"),
    "horse": ("hay", "grass", "corn"),
    "cow": ("grass", "hay", "corn"),
    "pig": ("corn", "potato", "rice"),
    "sheep": ("grass", "hay", "corn"),
    "goat": ("grass", "hay", "leaf"),
    "chicken": ("corn", "seed", "insect"),
    "duck": ("corn", "insect", "fish"),
    "goose": ("grass", "corn", "insect"),
    "rabbit": ("carrot", "grass", "leaf"),
    "mouse": ("cheese", "seed", "corn"),
    "rat": ("cheese", "rice", "corn"),
    "fox": ("meat", "chicken", "rabbit"),
    "wolf": ("meat", "deer", "sheep"),
    "bear": ("fish", "honey", "meat"),
    "deer": ("grass", "leaf", "hay"),
    "lion": ("meat", "deer", "zebra"),
    "tiger": ("meat", "deer", "pig"),
    "elephant": ("grass", "leaf", "fruit"),
    "monkey": ("banana", "fruit", "leaf"),
    "snake": ("mouse", "frog", "egg"),
    "frog": ("insect", "worm", "fly"),
    "fish": ("insect", "worm", "plant"),
    "bird": ("seed", "insect", "worm"),
    "whale": ("fish", "shark", "insect"),
    "shark": ("fish", "meat", "turtle"),
    "ant": ("sugar", "seed", "insect"),
    "bee": ("honey", "sugar", "flower"),
    "spider": ("insect", "fly", "worm"),
    "eagle": ("fish", "rabbit", "mouse"),
    "owl": ("mouse", "insect", "rat"),
    "donkey": ("grass", "hay", "corn"),
    "camel": ("grass", "water", "plant"),
    "turtle": ("plant", "insect", "fish"),
    "dolphin": ("fish", "shark", "meat"),
    "butterfly": ("honey", "flower", "nectar"),
    "worm": ("leaf", "soil", "plant"),
    "puppy": ("meat", "milk", "rice"),
    "kitten": ("fish", "milk", "meat"),
}

#: Animal habitat.
HABITAT: dict[str, str] = {
    "dog": "house", "cat": "house", "horse": "stable", "cow": "farm",
    "pig": "farm", "sheep": "farm", "goat": "farm", "chicken": "farm",
    "duck": "lake", "goose": "lake", "rabbit": "field", "mouse": "field",
    "rat": "house", "fox": "forest", "wolf": "forest", "bear": "forest",
    "deer": "forest", "lion": "savanna", "tiger": "forest",
    "elephant": "forest", "monkey": "forest", "snake": "desert",
    "frog": "lake", "fish": "water", "bird": "tree", "whale": "ocean",
    "shark": "ocean", "ant": "soil", "bee": "hive", "spider": "web",
    "eagle": "mountain", "owl": "tree", "donkey": "farm", "camel": "desert",
    "turtle": "water", "dolphin": "ocean", "butterfly": "garden",
    "worm": "soil", "puppy": "house", "kitten": "house",
}

#: Profession -> workplace.
WORKPLACE: dict[str, str] = {
    "doctor": "hospital", "teacher": "school", "chef": "kitchen",
    "farmer": "farm", "pilot": "plane", "driver": "car", "nurse": "hospital",
    "lawyer": "court", "judge": "court", "priest": "church",
    "waiter": "restaurant", "actor": "theater", "painter": "studio",
    "baker": "bakery", "student": "university", "guard": "prison",
    "worker": "factory", "boss": "office", "soldier": "army",
    "scientist": "laboratory",
}

#: City -> country.
CAPITAL: tuple[tuple[str, str], ...] = (
    ("paris", "france"), ("berlin", "germany"), ("madrid", "spain"),
    ("rome", "italy"), ("moscow", "russia"), ("tokyo", "japan"),
    ("beijing", "china"), ("london", "england"), ("cairo", "egypt"),
    ("athens", "greece"), ("lisbon", "portugal"), ("vienna", "austria"),
    ("warsaw", "poland"), ("oslo", "norway"), ("stockholm", "sweden"),
    ("helsinki", "finland"), ("copenhagen", "denmark"),
    ("brussels", "belgium"), ("bern", "switzerland"),
    ("budapest", "hungary"), ("dublin", "ireland"), ("ottawa", "canada"),
    ("canberra", "australia"), ("seoul", "korea"), ("bangkok", "thailand"),
    ("tehran", "iran"), ("baghdad", "iraq"), ("havana", "cuba"),
    ("delhi", "india"), ("amsterdam", "netherlands"), ("ankara", "turkey"),
    ("brasilia", "brazil"),
)

#: Object -> material.
MATERIAL: tuple[tuple[str, str], ...] = (
    ("table", "wood"), ("house", "wood"), ("knife", "steel"), ("coin", "gold"),
    ("window", "glass"), ("shirt", "cloth"), ("dress", "silk"),
    ("sweater", "wool"), ("bottle", "glass"), ("cup", "clay"),
    ("brick", "clay"), ("wheel", "rubber"), ("bag", "leather"),
    ("book", "paper"), ("roof", "stone"), ("bridge", "steel"),
    ("car", "metal"), ("spoon", "silver"), ("ring", "gold"),
    ("floor", "wood"), ("throne", "gold"), ("crown", "gold"),
)


def fact_table() -> tuple[tuple[str, str, str], ...]:
    """All facts in fixed order as ``(subject, verb, object)``.

    Order numbers the rows and affects distractor assignment, so it must match
    C++.
    """
    out: list[tuple[str, str, str]] = []
    for animal in FOODS:
        for food in FOODS[animal]:
            out.append((animal, "eat", food))
        if animal in HABITAT:
            out.append((animal, "live", HABITAT[animal]))
    for profession, place in WORKPLACE.items():
        out.append((profession, "work", place))
    for city, country in CAPITAL:
        out.append((city, "in", country))
    for thing, stuff in MATERIAL:
        out.append((thing, "make", stuff))
    return tuple(out)


#: Animals ordered by size: the transitivity axis. It defines the task; the
#: graph receives ordered pairs and must infer.
SIZE_ORDER: tuple[str, ...] = (
    "mouse", "rat", "rabbit", "cat", "fox", "dog", "sheep", "pig", "deer",
    "wolf", "cow", "horse", "bear", "lion", "tiger", "elephant", "whale",
)

#: Analogies: ``(A, B, C, D)`` with ``A - B + C = D``.
ANALOGY_ROYAL: tuple[tuple[str, str, str, str], ...] = (
    ("king", "man", "woman", "queen"),
    ("prince", "boy", "girl", "princess"),
    ("actor", "man", "woman", "actress"),
    ("waiter", "man", "woman", "waitress"),
    ("father", "man", "woman", "mother"),
    ("son", "man", "woman", "daughter"),
    ("brother", "man", "woman", "sister"),
    ("husband", "man", "woman", "wife"),
    ("uncle", "man", "woman", "aunt"),
    ("nephew", "man", "woman", "niece"),
    ("grandfather", "man", "woman", "grandmother"),
    ("god", "man", "woman", "goddess"),
    ("hero", "man", "woman", "heroine"),
    ("emperor", "man", "woman", "empress"),
    ("duke", "man", "woman", "duchess"),
    ("policeman", "man", "woman", "policewoman"),
    ("monk", "man", "woman", "nun"),
    ("landlord", "man", "woman", "landlady"),
    ("gentleman", "man", "woman", "lady"),
    ("sir", "man", "woman", "madam"),
    ("brother", "boy", "girl", "sister"),
    ("king", "boy", "girl", "queen"),
)

ANALOGY_CAPITAL: tuple[tuple[str, str, str, str], ...] = (
    ("paris", "france", "italy", "rome"),
    ("berlin", "germany", "france", "paris"),
    ("madrid", "spain", "italy", "rome"),
    ("moscow", "russia", "france", "paris"),
    ("tokyo", "japan", "china", "beijing"),
    ("beijing", "china", "japan", "tokyo"),
    ("london", "england", "france", "paris"),
    ("cairo", "egypt", "italy", "rome"),
    ("athens", "greece", "italy", "rome"),
    ("lisbon", "portugal", "spain", "madrid"),
    ("vienna", "austria", "germany", "berlin"),
    ("warsaw", "poland", "germany", "berlin"),
    ("oslo", "norway", "sweden", "stockholm"),
    ("stockholm", "sweden", "norway", "oslo"),
    ("helsinki", "finland", "sweden", "stockholm"),
    ("copenhagen", "denmark", "sweden", "stockholm"),
    ("brussels", "belgium", "france", "paris"),
    ("bern", "switzerland", "austria", "vienna"),
    ("budapest", "hungary", "austria", "vienna"),
    ("prague", "czech", "germany", "berlin"),
    ("dublin", "ireland", "england", "london"),
    ("ottawa", "canada", "france", "paris"),
    ("canberra", "australia", "canada", "ottawa"),
    ("seoul", "korea", "japan", "tokyo"),
    ("bangkok", "thailand", "japan", "tokyo"),
    ("tehran", "iran", "iraq", "baghdad"),
    ("baghdad", "iraq", "iran", "tehran"),
    ("havana", "cuba", "spain", "madrid"),
    ("delhi", "india", "china", "beijing"),
    ("amsterdam", "netherlands", "belgium", "brussels"),
    ("ankara", "turkey", "greece", "athens"),
    # The earlier tuple ("brasilia", "brazil", "argentina", "mexico") was wrong
    # data: Mexico is not Argentina's capital, and the right answer ("buenos
    # aires") is two GloVe tokens, so the pair was replaced, not the answer.
    ("brasilia", "brazil", "portugal", "lisbon"),
)


@dataclass
class SemanticDataset:
    """Stage 7 table: ``WordDataset`` shape, different annotations.

    Training reads ``x``, ``y``, ``seen``, ``n_rows``, ``subset`` as in
    ``WordDataset``; ``exclude`` lists words that cannot be the answer.
    """

    task: Any
    x: np.ndarray
    y: np.ndarray
    triples: np.ndarray
    role: np.ndarray
    clause: np.ndarray
    simple: np.ndarray
    seen: np.ndarray
    distractor: np.ndarray
    exclude: np.ndarray | None = None

    @property
    def n_rows(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.x.shape[1])

    @property
    def width(self) -> int:
        return int(self.x.shape[2])

    def flat(self) -> np.ndarray:
        return self.x.reshape(self.n_rows, -1)

    def checksums(self) -> tuple[float, float]:
        return (
            float(self.x.sum(dtype=np.float64)),
            float(self.y.sum(dtype=np.float64)),
        )

    def subset(self, mask: np.ndarray) -> "SemanticDataset":
        mask = np.asarray(mask, dtype=bool)
        return SemanticDataset(
            task=self.task, x=self.x[mask], y=self.y[mask],
            triples=self.triples[mask], role=self.role[mask],
            clause=self.clause[mask], simple=self.simple[mask],
            seen=self.seen[mask], distractor=self.distractor[mask],
            exclude=None if self.exclude is None else self.exclude[mask],
        )

    def describe(self, i: int) -> str:
        return self.task.describe_row(i)

    def triple_text(self, i: int) -> str:
        return self.task.row_text(i)


def _word_ids(space: SemanticSpace, words: Iterable[str]) -> list[int]:
    out = []
    missing = []
    for w in words:
        try:
            out.append(space.word_id(w))
        except ValueError:
            missing.append(w)
    if missing:
        raise ValueError(f"слов нет в семантическом лексиконе: {sorted(set(missing))}")
    return out


def _distractor(seed: int, n_words: int, bad: Iterable[int]) -> int:
    """Distractor: a real word that is neither answer nor fact participant.

    Matches C++ bit for bit: ``(seed*7 + 13) % n_words``, skipping occupied
    words. No RNG, or the table cannot be rebuilt and checksummed.
    """
    bad_set = set(int(b) for b in bad)
    d = (int(seed) * 7 + 13) % n_words
    while d in bad_set:
        d = (d + 1) % n_words
    return d


@dataclass(frozen=True)
class FactTask(WordTask):
    """One fact per row: ``F = S.r_s + V.r_v + O.r_o``.

    Three questions per fact (who / does what / what), all via ``BIND(F, r)``.
    """

    facts: tuple[tuple[int, int, int], ...] = ()
    vocab_size: int = 2000

    @property
    def n_words(self) -> int:
        return self.vocab_size

    @property
    def lexicon(self):  # type: ignore[override]
        return get_semantic_space(self.kind, self.width)

    @property
    def query_channels(self) -> tuple[int, ...]:
        return (0, 1)

    @property
    def n_rows(self) -> int:
        n = len(self.facts)
        if self.n_clauses == 1:
            return 3 * n
        # Two clauses: pairs (t, t + n/2), 6 questions per pair.
        return 6 * n

    @property
    def depth(self) -> int:
        return 1 if self.n_clauses == 1 else 2

    def _pair(self, t: int) -> tuple[int, int, int]:
        """Partner clause: the fact half a list away.

        The offset makes pairs mix fact families (animal food vs. capitals), so
        the second clause is a real distractor.
        """
        j = (int(t) + len(self.facts) // 2) % len(self.facts)
        if j == int(t):
            j = (j + 1) % len(self.facts)
        return self.facts[j]

    def _plan(self):
        n = len(self.facts)
        rows_per = 3 * (1 if self.n_clauses == 1 else 2) * n
        triples = np.zeros((rows_per, 2, 3), dtype=np.int16)
        role = np.zeros(rows_per, dtype=np.int8)
        clause = np.zeros(rows_per, dtype=np.int8)
        simple = np.ones(rows_per, dtype=bool)
        i = 0
        for t in range(n):
            a = self.facts[t]
            if self.n_clauses == 1:
                for r in range(3):
                    triples[i, 0] = a
                    role[i] = r
                    i += 1
            else:
                b = self._pair(t)
                for cl, tr in ((0, a), (1, b)):
                    for r in range(3):
                        triples[i, 0] = a
                        triples[i, 1] = b
                        role[i] = r
                        clause[i] = cl
                        simple[i] = False
                        i += 1
        return triples, role, clause, simple

    def _build(self) -> SemanticDataset:
        lex = self.lexicon
        mat = lex.matrix
        triples, role, clause, simple = self._plan()
        n = triples.shape[0]
        w = self.width
        r_s, r_v, r_o = lex.role("subj"), lex.role("verb"), lex.role("obj")

        def part(tr: np.ndarray) -> np.ndarray:
            return (
                mat[1 + tr[:, 0]] * r_s
                + mat[1 + tr[:, 1]] * r_v
                + mat[1 + tr[:, 2]] * r_o
            )

        part_a = part(triples[:, 0])
        if self.n_clauses == 1:
            fact = part_a
        else:
            part_b = part(triples[:, 1])
            fact = np.where(
                simple[:, None],
                part_a,
                part_a * lex.role("clause_a") + part_b * lex.role("clause_b"),
            )
        x = np.zeros((n, self.n_channels, w), dtype=np.float32)
        x[:, 0, :] = fact
        role_vecs = np.stack([r_s, r_v, r_o], axis=0)
        if self.n_clauses == 1:
            x[:, 1, :] = role_vecs[role]
            x[:, 2, :] = lex.neutral()
        else:
            cl_vecs = np.stack([lex.role("clause_a"), lex.role("clause_b")], axis=0)
            x[:, 1, :] = np.where(
                simple[:, None], lex.neutral()[None, :], cl_vecs[clause]
            )
            x[:, 2, :] = role_vecs[role]
            x[:, 3, :] = lex.neutral()
        x[:, self.n_channels - 1, :] = np.stack(
            [mat[1 + _distractor(t, self.n_words, triples[t].ravel())]
             for t in range(n)]
        )

        answer = triples[np.arange(n), clause, role].astype(np.int64)
        return SemanticDataset(
            task=self, x=x, y=answer, triples=triples, role=role,
            clause=clause, simple=simple, seen=np.ones(n, dtype=bool),
            distractor=np.zeros(n, dtype=np.int16), exclude=None,
        )

    def row_text(self, i: int) -> str:
        """The fact row ``i`` refers to (for printing examples)."""
        if self.n_clauses == 1:
            t, r = divmod(int(i), 3)
            tr = self.facts[t]
        else:
            t, rest = divmod(int(i), 6)
            pl, r = divmod(rest, 3)
            tr = self.facts[t] if pl == 0 else self._pair(t)
        lex = self.lexicon
        return " ".join(lex.word(int(x)) for x in tr)

    def describe_row(self, i: int) -> str:
        """Human-readable row: fact, question, answer."""
        role = int(i) % 3
        lex = self.lexicon
        ask = ("кто", "что делает", "что")[role]
        return (
            f"{self.row_text(i):34s} вопрос: {ask:10s} "
            f"-> {lex.word(int(self.answer_of(i)))}"
        )

    def answer_of(self, i: int) -> int:
        """Answer index for row ``i`` without building the whole table."""
        if self.n_clauses == 1:
            t, r = divmod(int(i), 3)
            return self.facts[t][r]
        t, rest = divmod(int(i), 6)
        pl, r = divmod(rest, 3)
        tr = self.facts[t] if pl == 0 else self._pair(t)
        return tr[r]


@dataclass(frozen=True)
class FactTask1(FactTask):
    """One fact per row."""

    name: str = "facts1"
    channels: tuple[str, ...] = ("fact", "query", "neutral", "distractor")
    n_clauses: int = 1

    # type: ignore[override]


@dataclass(frozen=True)
class FactTask2(FactTask):
    """Two facts in superposition."""

    name: str = "facts2"
    channels: tuple[str, ...] = (
        "fact", "query_clause", "query_role", "neutral", "distractor",
    )
    n_clauses: int = 2


@dataclass(frozen=True)
class ChainTask(WordTask):
    """Comparison chain: "A > B, B > C" -> who is the middle one.

    Channels ``fact``, ``f1``, ``f2``, ``gt``, ``lt``, ``neutral``,
    ``distractor``; answer ``B``. Not strict transitivity: ``B`` sits in
    ``clause_a`` bound to ``lt``, so one clause already holds the answer.
    """

    chains: tuple[tuple[int, int, int], ...] = ()
    vocab_size: int = 2000

    name: str = "chain"
    channels: tuple[str, ...] = (
        "fact", "f1", "f2", "gt", "lt", "neutral", "distractor",
    )
    n_clauses: int = 1

    @property
    def n_words(self) -> int:
        return self.vocab_size

    @property
    def lexicon(self):  # type: ignore[override]
        return get_semantic_space(self.kind, self.width)

    @property
    def query_channels(self) -> tuple[int, ...]:
        return (0, 1, 2, 3, 4)

    @property
    def n_rows(self) -> int:
        return len(self.chains)

    @property
    def depth(self) -> int:
        return 3

    def _build(self) -> SemanticDataset:
        lex = self.lexicon
        mat = lex.matrix
        n = len(self.chains)
        w = self.width
        r_gt, r_lt = lex.role("gt"), lex.role("lt")
        r_f1, r_f2 = lex.role("clause_a"), lex.role("clause_b")
        a = np.asarray([c[0] for c in self.chains])
        b = np.asarray([c[1] for c in self.chains])
        c = np.asarray([c[2] for c in self.chains])
        part1 = mat[1 + a] * r_gt + mat[1 + b] * r_lt
        part2 = mat[1 + b] * r_gt + mat[1 + c] * r_lt
        x = np.zeros((n, self.n_channels, w), dtype=np.float32)
        x[:, 0, :] = part1 * r_f1 + part2 * r_f2
        x[:, 1, :] = r_f1
        x[:, 2, :] = r_f2
        x[:, 3, :] = r_gt
        x[:, 4, :] = r_lt
        x[:, 5, :] = lex.neutral()
        x[:, 6, :] = np.stack(
            [mat[1 + _distractor(t, self.n_words, (a[t], b[t], c[t]))]
             for t in range(n)]
        )
        return SemanticDataset(
            task=self, x=x, y=b.astype(np.int64),
            triples=np.stack([a, b, c], axis=1).astype(np.int16).reshape(n, 1, 3),
            role=np.zeros(n, dtype=np.int8), clause=np.zeros(n, dtype=np.int8),
            simple=np.ones(n, dtype=bool), seen=np.ones(n, dtype=bool),
            distractor=np.zeros(n, dtype=np.int16), exclude=None,
        )

    def row_text(self, i: int) -> str:
        a, b, c = (self.lexicon.word(int(j)) for j in self.chains[i])
        return f"{a} > {b} > {c}   средний: ?"

    def describe_row(self, i: int) -> str:
        return f"{self.row_text(i):44s} -> {self.lexicon.word(int(self.chains[i][1]))}"


@dataclass(frozen=True)
class AnalogyTask(WordTask):
    """``A - B + C = D``: the only task where meaning is mandatory.

    Channels ``a``, ``b``, ``c``, ``distractor``. Inputs are excluded from the
    candidates, otherwise ``A`` wins (``cos(king, king - man + woman) = 0.86``).
    """

    tuples: tuple[tuple[int, int, int, int], ...] = ()
    vocab_size: int = 2000

    name: str = "analogy"
    channels: tuple[str, ...] = ("a", "b", "c", "distractor")
    n_clauses: int = 1

    @property
    def n_words(self) -> int:
        return self.vocab_size

    @property
    def lexicon(self):  # type: ignore[override]
        return get_semantic_space(self.kind, self.width)

    @property
    def query_channels(self) -> tuple[int, ...]:
        return (0, 1, 2)

    @property
    def n_rows(self) -> int:
        return len(self.tuples)

    @property
    def depth(self) -> int:
        return 2

    def _build(self) -> SemanticDataset:
        lex = self.lexicon
        mat = lex.matrix
        n = len(self.tuples)
        arr = np.asarray(self.tuples, dtype=np.int64)
        x = np.zeros((n, self.n_channels, self.width), dtype=np.float32)
        for k in range(3):
            x[:, k, :] = mat[1 + arr[:, k]]
        x[:, 3, :] = np.stack(
            [mat[1 + _distractor(t, self.n_words, arr[t, :3])] for t in range(n)]
        )
        return SemanticDataset(
            task=self, x=x, y=arr[:, 3].astype(np.int64),
            triples=arr[:, :3].reshape(n, 1, 3).astype(np.int16),
            role=np.zeros(n, dtype=np.int8), clause=np.zeros(n, dtype=np.int8),
            simple=np.ones(n, dtype=bool), seen=np.ones(n, dtype=bool),
            distractor=np.zeros(n, dtype=np.int16),
            exclude=arr[:, :3].astype(np.int64),
        )

    def row_text(self, i: int) -> str:
        a, b, c, d = (self.lexicon.word(int(j)) for j in self.tuples[i])
        return f"{a} - {b} + {c} = ?"

    def describe_row(self, i: int) -> str:
        a, b, c, d = (self.lexicon.word(int(j)) for j in self.tuples[i])
        return f"{a} - {b} + {c} = {d}"


#: Stage 7 task names.
TASKS: tuple[str, ...] = ("facts1", "facts2", "chain", "analogy")


def get_semantic_task(
    name: str,
    kind: str = "glove100-dense",
    width: int = 512,
) -> WordTask:
    """Build a task by name: facts / transitivity / analogies."""
    space = get_semantic_space(kind, width)
    if name == "facts1" or name == "facts2":
        raw = fact_table()
        ids = tuple(tuple(_word_ids(space, f)) for f in raw)
        cls = FactTask1 if name == "facts1" else FactTask2
        return cls(facts=ids, vocab_size=space.n_words, kind=kind, width=width)
    if name == "chain":
        ids = _word_ids(space, SIZE_ORDER)
        chains = tuple(
            (ids[i], ids[j], ids[k])
            for i in range(len(ids))
            for j in range(i + 1, len(ids))
            for k in range(j + 1, len(ids))
        )
        return ChainTask(chains=chains, vocab_size=space.n_words,
                         kind=kind, width=width)
    if name == "analogy":
        raw = ANALOGY_ROYAL + ANALOGY_CAPITAL
        ids = tuple(tuple(_word_ids(space, t)) for t in raw)
        return AnalogyTask(tuples=ids, vocab_size=space.n_words,
                           kind=kind, width=width)
    raise ValueError(f"неизвестная задача этапа 7: {name!r}; есть {TASKS}")


def task_from_dataset(
    ds: dict[str, Any], kind: str, width: int, channels: tuple[str, ...]
) -> WordTask:
    """Rebuild a task from a table JSON (used by ``verify_dataset``).

    C++ regenerates rows from formulas; this lets the Python check recompute a
    table from scratch.
    """
    space = get_semantic_space(kind, width)
    name = str(ds.get("task", ""))
    if name.startswith("facts"):
        facts = tuple(tuple(int(x) for x in f) for f in ds["facts"])
        cls = FactTask1 if name == "facts1" else FactTask2
        return cls(facts=facts, vocab_size=space.n_words, kind=kind, width=width)
    if name == "chain":
        chains = tuple(tuple(int(x) for x in c) for c in ds["chains"])
        return ChainTask(chains=chains, vocab_size=space.n_words, kind=kind,
                         width=width)
    if name == "analogy":
        tuples = tuple(tuple(int(x) for x in t) for t in ds["tuples"])
        return AnalogyTask(tuples=tuples, vocab_size=space.n_words, kind=kind,
                           width=width)
    raise ValueError(f"неизвестная задача в файле: {name!r}")


__all__ = [
    "ANALOGY_CAPITAL",
    "ANALOGY_ROYAL",
    "CAPITAL",
    "ChainTask",
    "FactTask",
    "FactTask1",
    "FactTask2",
    "AnalogyTask",
    "FOODS",
    "HABITAT",
    "MATERIAL",
    "SIZE_ORDER",
    "SemanticDataset",
    "TASKS",
    "WORKPLACE",
    "fact_table",
    "get_semantic_task",
    "task_from_dataset",
]
