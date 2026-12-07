"""Word task: SVO triples bound by role, with questions as role vectors.

``F = S*r_subj + V*r_verb + O*r_obj``; answering is ``BIND(F, r_q)``, one bind
for a single triple or two for a clause+role question. Answers span 500 words.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lexicon import (
    DEFAULT_WIDTH,
    N_NOUNS,
    N_VERBS,
    N_WORDS,
    ROLES,
    WORDS,
    Lexicon,
    get_lexicon,
)

#: Triples per table; multiplied by the number of questions per triple (3 or 6).
DEFAULT_TRIPLES = 5000

#: Distinct triples the table rows are drawn from.
TOTAL_TRIPLES = N_NOUNS * N_VERBS * N_NOUNS

#: Stride over triples; coprime with ``TOTAL_TRIPLES``, so rows never repeat.
#: The value matters: it shifts V by 7 and S by 3 per row, both coprime with
#: their moduli, so 5000 rows still cover all 100 verbs and 400 nouns (stride
#: 1000003 would hit only 38 verbs).
TRIPLE_STRIDE = 682_803

#: Second stride for the second clause; shifts V by 13 and S by 7, so the two
#: clauses never share a subject or a verb.
TRIPLE_STRIDE_B = 1_165_207

#: Every ``HELD_OUT_EVERY``-th word is excluded from training.
HELD_OUT_EVERY = 10

ROLE_ORDER: tuple[str, ...] = ("subj", "verb", "obj")


def triple(t: int, stride: int = TRIPLE_STRIDE) -> tuple[int, int, int]:
    """Triple number ``t`` as word indices ``(S, V, O)``."""
    k = (int(t) * int(stride)) % TOTAL_TRIPLES
    s = k % N_NOUNS
    v = (k // N_NOUNS) % N_VERBS
    o = (k // (N_NOUNS * N_VERBS)) % N_NOUNS
    return s, N_NOUNS + v, o


def is_seen_word(idx: int) -> bool:
    """Whether a word appears in training (every 10th is held out).

    Nouns and verbs count separately, else no verb would be held out.
    """
    i = int(idx)
    if i < N_NOUNS:
        return i % HELD_OUT_EVERY != HELD_OUT_EVERY - 1
    return (i - N_NOUNS) % HELD_OUT_EVERY != HELD_OUT_EVERY - 1


@dataclass(frozen=True)
class WordTask:
    """Channels, depth and table generator parameters.

    ``rows("train")`` keeps rows whose words were all seen, ``"unseen"`` the rest.
    """

    name: str
    channels: tuple[str, ...]
    n_clauses: int
    n_triples: int = DEFAULT_TRIPLES
    n_simple: int = 0
    kind: str = "hash"
    width: int = DEFAULT_WIDTH

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_words(self) -> int:
        """Lexicon size: the number of candidates a lookup ranks."""
        return N_WORDS

    @property
    def n_rows(self) -> int:
        # Simple rows ask 3 questions per triple, compound rows 6.
        simple = min(self.n_simple, self.n_triples)
        compound = self.n_triples - simple
        return simple * 3 + compound * 3 * self.n_clauses

    @property
    def depth(self) -> int:
        return 2 if self.n_clauses == 2 and self.n_triples > self.n_simple else 1

    @property
    def lexicon(self) -> Lexicon:
        return get_lexicon(self.kind, self.width)

    @property
    def query_channels(self) -> tuple[int, ...]:
        """Channels carrying the question, in application order."""
        if self.n_clauses == 1:
            return (1,)
        return (1, 2)

    @property
    def neutral_channel(self) -> int:
        return 3 if self.n_clauses == 2 else 2

    @property
    def distractor_channel(self) -> int:
        return 4 if self.n_clauses == 2 else 3

    def rows(self, split: str = "full") -> "WordDataset":
        """Build the table (cached on the task instance)."""
        cache: dict[str, WordDataset] = self.__dict__.get("_cache") or {}
        if "full" not in cache:
            cache["full"] = self._build()
            object.__setattr__(self, "_cache", cache)
        full = cache["full"]
        if split == "full":
            return full
        if split == "train":
            return full.subset(full.seen)
        if split == "unseen":
            return full.subset(~full.seen)
        raise ValueError(f"неизвестный сплит: {split!r}")

    def _plan(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Row plan: triples ``[n,2,3]``, role ``[n]``, clause ``[n]``, simple ``[n]``.

        Kept as a Python loop on purpose: it mirrors the C++ streaming generator
        line for line, and vectorizing saves only milliseconds.
        """
        tri: list[list[list[int]]] = []
        roles: list[int] = []
        clauses: list[int] = []
        simple_flags: list[bool] = []
        simple = min(self.n_simple, self.n_triples)

        for t in range(self.n_triples):
            if t < simple:
                a = triple(t, TRIPLE_STRIDE)
                for r in range(3):
                    tri.append([list(a), list(a)])
                    roles.append(r)
                    clauses.append(0)
                    simple_flags.append(True)
            else:
                a = triple(t, TRIPLE_STRIDE)
                b = a if self.n_clauses == 1 else triple(t, TRIPLE_STRIDE_B)
                if b == a:
                    # Two clauses collided (once in the whole enumeration): shift the
                    # object of the second clause. Deterministic; C++ repeats it.
                    b = (b[0], b[1], (b[2] + 1) % N_NOUNS)
                for cl in (0, 1):
                    if self.n_clauses == 1 and cl == 1:
                        continue
                    for r in range(3):
                        # Both clauses are always present: the second is a decoy fact
                        # the graph must suppress before answering.
                        tri.append([list(a), list(b)])
                        roles.append(r)
                        clauses.append(cl)
                        simple_flags.append(False)

        n = len(tri)
        return (
            np.asarray(tri, dtype=np.int16).reshape(n, 2, 3),
            np.asarray(roles, dtype=np.int8),
            np.asarray(clauses, dtype=np.int8),
            np.asarray(simple_flags, dtype=bool),
        )

    def _build(self) -> "WordDataset":
        lex = self.lexicon
        mat = lex.matrix()
        triples, role, clause, simple = self._plan()
        n = triples.shape[0]
        w = self.width

        x = np.zeros((n, self.n_channels, w), dtype=np.float32)

        r_subj, r_verb, r_obj = (
            lex.role("subj"), lex.role("verb"), lex.role("obj")
        )

        def clause_part(cl: int) -> np.ndarray:
            s_vec = mat[1 + triples[:, cl, 0]]
            v_vec = mat[1 + triples[:, cl, 1]]
            o_vec = mat[1 + triples[:, cl, 2]]
            return s_vec * r_subj + v_vec * r_verb + o_vec * r_obj

        part_a = clause_part(0)
        if self.n_clauses == 1:
            fact = part_a
        else:
            part_b = clause_part(1)
            bound_a = part_a * lex.role("clause_a")
            bound_b = part_b * lex.role("clause_b")
            fact = np.where(simple[:, None], part_a, bound_a + bound_b)
        x[:, 0, :] = fact

        role_vecs = np.stack([r_subj, r_verb, r_obj], axis=0)
        if self.n_clauses == 1:
            x[:, 1, :] = role_vecs[role]
        else:
            cl_vecs = np.stack([lex.role("clause_a"), lex.role("clause_b")], axis=0)
            # Simple row: the clause is neutral, so BIND(fact, 1) = fact.
            x[:, 1, :] = np.where(
                simple[:, None], lex.neutral()[None, :], cl_vecs[clause]
            )
            x[:, 2, :] = role_vecs[role]

        x[:, self.neutral_channel, :] = lex.neutral()

        # Distractor channel: a real word that is never the answer.
        dist = np.empty(n, dtype=np.int16)
        for i in range(n):
            d = (int(triples[i, 0, 0]) * 7 + 13 + int(role[i])) % self.n_words
            bad = {int(triples[i, cl, q]) for cl in range(self.n_clauses) for q in range(3)}
            while d in bad:
                d = (d + 1) % self.n_words
            dist[i] = d
        x[:, self.distractor_channel, :] = mat[1 + dist]

        # answer and "all words seen" flag
        answer = triples[np.arange(n), clause, role].astype(np.int16)
        seen = np.ones(n, dtype=bool)
        for cl in range(self.n_clauses):
            for q in range(3):
                seen &= np.asarray([is_seen_word(int(t)) for t in triples[:, cl, q]])

        return WordDataset(
            task=self, x=x, y=answer, triples=triples, role=role,
            clause=clause, distractor=dist, seen=seen, simple=simple,
        )


@dataclass
class WordDataset:
    """Table: ``x [N, K, width]``, ``y [N]`` = answer word index."""

    task: WordTask
    x: np.ndarray
    y: np.ndarray
    triples: np.ndarray
    role: np.ndarray
    clause: np.ndarray
    distractor: np.ndarray
    seen: np.ndarray
    simple: np.ndarray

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
        """Component sums of the table and answer indices -- checked against C++."""
        return (
            float(self.x.sum(dtype=np.float64)),
            float(self.y.sum(dtype=np.float64)),
        )

    def describe(self, i: int) -> str:
        rl = ROLE_ORDER[int(self.role[i])]
        ask = {"subj": "кто", "verb": "что делает", "obj": "что"}[rl]
        lex = self.task.lexicon
        return (
            f"{self.triple_text(i):52s} вопрос: {ask:10s} "
            f"-> {lex.word(int(self.y[i])):10s} "
            f"(клауза {int(self.clause[i])}{', простая' if self.simple[i] else ''})"
        )

    def triple_text(self, i: int) -> str:
        clauses = 1 if self.simple[i] else int(self.task.n_clauses)
        lex = self.task.lexicon
        return " + ".join(
            f"{lex.word(int(self.triples[i, cl, 0]))} "
            f"{lex.word(int(self.triples[i, cl, 1]))} "
            f"{lex.word(int(self.triples[i, cl, 2]))}"
            for cl in range(clauses)
        )

    def subset(self, mask: np.ndarray) -> "WordDataset":
        mask = np.asarray(mask, dtype=bool)
        return WordDataset(
            task=self.task, x=self.x[mask], y=self.y[mask],
            triples=self.triples[mask], role=self.role[mask],
            clause=self.clause[mask], distractor=self.distractor[mask],
            seen=self.seen[mask], simple=self.simple[mask],
        )


#: Stage 6 tasks; names match C++ (``buildWordRows``).
WORD_TASKS: dict[str, WordTask] = {
    "svo1": WordTask(
        name="svo1",
        channels=("fact", "query", "neutral", "distractor"),
        n_clauses=1,
        n_triples=DEFAULT_TRIPLES,
        n_simple=DEFAULT_TRIPLES,
    ),
    "svo2": WordTask(
        name="svo2",
        channels=("fact", "query_clause", "query_role", "neutral", "distractor"),
        n_clauses=2,
        n_triples=2000,
        n_simple=0,
    ),
    "svo12": WordTask(
        name="svo12",
        channels=("fact", "query_clause", "query_role", "neutral", "distractor"),
        n_clauses=2,
        n_triples=4000,
        n_simple=2000,
    ),
}


def get_word_task(name: str) -> WordTask:
    try:
        return WORD_TASKS[name]
    except KeyError:
        raise SystemExit(
            f"Неизвестная задача на словах: {name!r}. "
            f"Доступны: {', '.join(sorted(WORD_TASKS))}"
        ) from None


def readout_word(query_channel: np.ndarray, lexicon: Lexicon) -> np.ndarray:
    """Cosine of the query with every lexicon word: ``[N, n_words]``.

    The answer is one of 500 words, so the output is a vector, not a scalar.
    """
    q = np.asarray(query_channel, dtype=np.float32)
    words = lexicon.words().astype(np.float32)
    qn = np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    wn = np.linalg.norm(words, axis=-1).clip(min=1e-12)
    return (q / qn) @ (words / wn[:, None]).T
