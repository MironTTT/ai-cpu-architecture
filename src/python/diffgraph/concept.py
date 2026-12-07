"""Concept space: Hadamard codebook, binding algebra and synthetic logic tasks.

Rows are exactly orthogonal and bind by index xor, so confidence multiplies
linearly and the answer stays a value in [0, 1] (decision threshold 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

#: Default concept width; the Hadamard codebook needs a power of two.
DEFAULT_WIDTH = 16

DEFAULT_CONCEPTS = DEFAULT_WIDTH - 1

#: Confidence grid; the smallest product (0.75*0.75 = 0.5625) still clears 0.5.
DEFAULT_CONF = (1.0, 0.9, 0.75)

#: Distractor confidence: high, so the graph must ignore the channel by design.
DISTRACTOR_CONF = 0.8


def _parity_table(width: int) -> np.ndarray:
    """``parity[i] = popcount(i) & 1`` for ``i < width``; the Hadamard sign bit."""
    return np.asarray([bin(i).count("1") & 1 for i in range(width)], dtype=np.int8)


@dataclass(frozen=True)
class Codebook:
    """Concept codebook: Hadamard rows and the operations on them.

    ``row(c)`` is the vector of concept ``c`` (``0`` is neutral, all ones).
    """

    width: int = DEFAULT_WIDTH

    def __post_init__(self) -> None:
        if self.width < 2 or self.width & (self.width - 1):
            raise ValueError(f"ширина должна быть степенью двойки, получено {self.width}")
        # Matrix is built once: rows are requested tens of thousands of times.
        par = _parity_table(self.width)
        idx = np.arange(self.width, dtype=np.int64)
        mat = (1.0 - 2.0 * par[idx[:, None] & idx[None, :]]).astype(np.float32)
        object.__setattr__(self, "_mat", mat)

    def row(self, c: int) -> np.ndarray:
        """Concept vector ``c``: ``[width]`` of +1/-1."""
        return self._mat[int(c)]

    def matrix(self) -> np.ndarray:
        return self._mat

    def bind(self, a: int, b: int) -> int:
        return int(a) ^ int(b)

    def channel(self, c: int, conf: float = 1.0, sign: float = 1.0) -> np.ndarray:
        """Concept vector with confidence and sign: ``conf*sign*h_c``."""
        return (np.float32(conf * sign) * self.row(c)).astype(np.float32)


# Tasks
# Channel order is part of the input format: C++ replays it.


@dataclass(frozen=True)
class ConceptTask:
    """A logic task; ``query_channel`` is the channel the readout compares against."""

    name: str
    channels: tuple[str, ...]
    query_channel: int
    description: str
    width: int = DEFAULT_WIDTH
    n_concepts: int = DEFAULT_CONCEPTS
    conf_grid: tuple[float, ...] = DEFAULT_CONF
    depth: int = 1
    #: Continuations per (A, B) pair; part of the dataset spec C++ must match.
    continuations: int = 1

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_inputs(self) -> int:
        return self.n_channels * self.width

    def codebook(self) -> Codebook:
        return Codebook(self.width)

    # Row enumeration
    def rows(self, split: str = "full") -> "ConceptDataset":
        """Build the task table; ``"train"`` holds out every fifth ``(A, B)`` pair."""
        cb = self.codebook()
        xs: list[np.ndarray] = []
        ys: list[float] = []
        kinds: list[int] = []
        depths: list[int] = []

        def keep(a: int, b: int) -> bool:
            if split == "full":
                return True
            # Deterministic split over (A, B): every fifth pair is held out.
            return ((a - 1) * self.n_concepts + (b - 1)) % 5 != 0

        for a, b, c, depth, kind, x, y in self._enumerate(cb):
            if not keep(a, b):
                continue
            xs.append(x)
            ys.append(y)
            kinds.append(kind)
            depths.append(depth)

        return ConceptDataset(
            task=self,
            x=np.stack(xs).astype(np.float32),
            y=np.asarray(ys, dtype=np.float32),
            kind=np.asarray(kinds, dtype=np.int8),
            depth=np.asarray(depths, dtype=np.int8),
        )

    def _enumerate(
        self, cb: Codebook
    ) -> Iterator[tuple[int, int, int, int, int, np.ndarray, float]]:
        raise NotImplementedError


KIND_MP = 0
KIND_MT = 1
KIND_NEG_QUERY = 2
KIND_NEG_RULE = 3
KIND_NAMES = ("mp", "mt", "neg_query", "neg_rule")


@dataclass(frozen=True)
class LogicOne(ConceptTask):
    """One inference step: Modus Ponens and Modus Tollens.

    ``identity`` and ``distractor`` are decoys the graph must ignore.
    """

    name: str = "logic1"
    channels: tuple[str, ...] = ("fact", "rule", "query", "identity", "distractor")
    query_channel: int = 2
    description: str = (
        "один шаг дедукции: Modus Ponens и Modus Tollens с уверенностями; "
        "вход — векторы концептов, выход — уверенность вывода"
    )

    def _enumerate(self, cb: Codebook):
        n = self.n_concepts
        wd = DISTRACTOR_CONF
        for a in range(1, n + 1):
            for b in range(1, n + 1):
                if a == b:
                    continue
                ab = cb.bind(a, b)
                d = 1 + ((a * 7 + b * 3) % n)
                neg_q_mp = (b % n) + 1      # never equal to b
                neg_q_mt = (a % n) + 1      # never equal to a
                for wf in self.conf_grid:
                    for wr in self.conf_grid:
                        rule = cb.channel(ab, wr)
                        ident = cb.channel(0)
                        dist = cb.channel(d, wd)
                        # positives: MP and MT
                        yield (
                            a, b, b, 1, KIND_MP,
                            np.stack((
                                cb.channel(a, wf), rule, cb.channel(b), ident, dist,
                            )),
                            wf * wr,
                        )
                        yield (
                            a, b, a, 1, KIND_MT,
                            np.stack((
                                cb.channel(b, wf, -1.0), rule,
                                cb.channel(a, 1.0, -1.0), ident, dist,
                            )),
                            wf * wr,
                        )
                        # negatives: conclusion does not follow
                        yield (
                            a, b, neg_q_mp, 1, KIND_NEG_QUERY,
                            np.stack((
                                cb.channel(a, wf), rule,
                                cb.channel(neg_q_mp), ident, dist,
                            )),
                            0.0,
                        )
                        yield (
                            a, b, neg_q_mt, 1, KIND_NEG_QUERY,
                            np.stack((
                                cb.channel(b, wf, -1.0), rule,
                                cb.channel(neg_q_mt, 1.0, -1.0), ident, dist,
                            )),
                            0.0,
                        )


@dataclass(frozen=True)
class LogicTwo(ConceptTask):
    """Two inference steps: A -> B -> C.

    A one-hop chain uses ``rule2 = identity``; ``neg_rule`` corrupts ``rule2``.
    """

    name: str = "logic2"
    channels: tuple[str, ...] = (
        "fact", "rule1", "rule2", "query", "identity", "distractor",
    )
    query_channel: int = 3
    description: str = (
        "два шага дедукции: цепочка A → B → C; короткая цепь кодируется "
        "нейтральным концептом во втором правиле"
    )
    depth: int = 2
    #: Three confidences would give 0.75^3 = 0.42 < 0.5, so the chain grid is
    #: shorter: the smallest product is 0.9^3 = 0.729.
    conf_grid: tuple[float, ...] = (1.0, 0.9)
    #: Continuations ``C`` enumerated per ``(A, B)`` pair.
    continuations: int = 2

    def _enumerate(self, cb: Codebook):
        n = self.n_concepts
        wd = DISTRACTOR_CONF
        ident = cb.channel(0)
        for a in range(1, n + 1):
            for b in range(1, n + 1):
                if a == b:
                    continue
                ab = cb.bind(a, b)
                # depth 1: second rule is the neutral concept
                dist1 = cb.channel(1 + ((a * 5 + b * 4) % n), wd)
                bad1 = 1 + ((a ^ b ^ 5) % n)
                for wf in self.conf_grid:
                    for w1 in self.conf_grid:
                        r1 = cb.channel(ab, w1)
                        yield (
                            a, b, b, 1, KIND_MP,
                            np.stack((
                                cb.channel(a, wf), r1, ident,
                                cb.channel(b), ident, dist1,
                            )),
                            wf * w1,
                        )
                        yield (
                            a, b, a, 1, KIND_MT,
                            np.stack((
                                cb.channel(b, wf, -1.0), r1, ident,
                                cb.channel(a, 1.0, -1.0), ident, dist1,
                            )),
                            wf * w1,
                        )
                        yield (
                            a, b, (b % n) + 1, 1, KIND_NEG_QUERY,
                            np.stack((
                                cb.channel(a, wf), r1, ident,
                                cb.channel((b % n) + 1), ident, dist1,
                            )),
                            0.0,
                        )
                        yield (
                            a, b, b, 1, KIND_NEG_RULE,
                            np.stack((
                                cb.channel(a, wf), r1, cb.channel(bad1, w1),
                                cb.channel(b), ident, dist1,
                            )),
                            0.0,
                        )

                # depth 2: A -> B -> C
                valid_c = [c for c in range(1, n + 1) if c not in (a, b)]
                for c in valid_c[: self.continuations]:
                    bc = cb.bind(b, c)
                    dist = cb.channel(1 + ((a * 5 + b * 3 + c) % n), wd)
                    bad = 1 + ((b ^ c ^ 5) % n)     # corrupted second rule
                    for wf in self.conf_grid:
                        for w1 in self.conf_grid:
                            for w2 in self.conf_grid:
                                r1 = cb.channel(ab, w1)
                                r2 = cb.channel(bc, w2)
                                yield (
                                    a, b, c, 2, KIND_MP,
                                    np.stack((
                                        cb.channel(a, wf), r1, r2,
                                        cb.channel(c), ident, dist,
                                    )),
                                    wf * w1 * w2,
                                )
                                yield (
                                    a, b, c, 2, KIND_MT,
                                    np.stack((
                                        cb.channel(c, wf, -1.0), r1, r2,
                                        cb.channel(a, 1.0, -1.0), ident, dist,
                                    )),
                                    wf * w1 * w2,
                                )
                                yield (
                                    a, b, c, 2, KIND_NEG_QUERY,
                                    np.stack((
                                        cb.channel(a, wf), r1, r2,
                                        cb.channel((c % n) + 1), ident, dist,
                                    )),
                                    0.0,
                                )
                                yield (
                                    a, b, c, 2, KIND_NEG_RULE,
                                    np.stack((
                                        cb.channel(a, wf), r1, cb.channel(bad, w2),
                                        cb.channel(c), ident, dist,
                                    )),
                                    0.0,
                                )


@dataclass
class ConceptDataset:
    """Table: ``x [N, K, width]``, ``y [N]`` = inference confidence."""

    task: ConceptTask
    x: np.ndarray
    y: np.ndarray
    kind: np.ndarray
    depth: np.ndarray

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
        """``[N, K*width]``: exactly what the graph and C++ consume."""
        return self.x.reshape(self.n_rows, -1)

    def decision(self) -> np.ndarray:
        return (self.y >= 0.5).astype(np.int8)

    def checksums(self) -> tuple[float, float]:
        """Component sums; C++ prints the same numbers for the table it builds."""
        return (
            float(self.x.sum(dtype=np.float64)),
            float(self.y.sum(dtype=np.float64)),
        )

    def describe(self, i: int) -> str:
        k = int(self.kind[i])
        return (
            f"{KIND_NAMES[k]:9s} depth={int(self.depth[i])} "
            f"y={self.y[i]:.3f} decision={int(self.y[i] >= 0.5)}"
        )

    def subset(self, mask: np.ndarray) -> "ConceptDataset":
        return ConceptDataset(
            task=self.task, x=self.x[mask], y=self.y[mask],
            kind=self.kind[mask], depth=self.depth[mask],
        )


#: Task registry; names match C++ (``buildConceptTable``).
CONCEPT_TASKS: dict[str, ConceptTask] = {
    "logic1": LogicOne(),
    "logic2": LogicTwo(),
}


def get_concept_task(name: str) -> ConceptTask:
    try:
        return CONCEPT_TASKS[name]
    except KeyError:
        raise SystemExit(
            f"Неизвестная концепт-задача: {name!r}. "
            f"Доступны: {', '.join(sorted(CONCEPT_TASKS))}"
        ) from None


# Readout
def readout(channel_values: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Associative readout: ``clamp(mean(out * query), 0, 1)``.

    Negative similarity means "does not follow" and is clipped to zero.
    """
    sim = (channel_values * query).mean(axis=-1)
    return np.clip(sim, 0.0, 1.0)
