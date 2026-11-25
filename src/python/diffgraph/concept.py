"""Концепт-пространство: кодбук, алгебра связывания и синтетическая логика.

Здесь заканчивается битовый домен. Вход задачи — не отдельные биты, а
**векторы концептов**: по одному вектору на канал (посылку, правило, запрос).
Узел графа получает два вектора и возвращает вектор, поэтому одна и та же
структура работает с любым содержанием.

Почему кодбук Адамара
---------------------
Нужны векторы, у которых «свой» концепт отличается от «чужого» измеримо, а не
статистически. Матрица Адамара порядка ``d`` (``d`` — степень двойки) состоит из
строк ``±1``, и её строки **точно ортогональны**: ``<h_i, h_j> = d·[i = j]``.
Более того, для сильвестрова порядка

    h_i ⊙ h_j = h_{i xor j}          (1)

то есть множество строк замкнуто относительно поэлементного произведения —
связывания. Отсюда два следствия, на которых держится вся задача:

* ``h_0`` (все единицы) — **нейтральный элемент**: связывание с ним ничего не
  меняет, поэтому «правила нет» можно подать как ``h_0``;
* отрицание концепта — это ``-h_i``, и оно остаётся ортогональным всем остальным.

Индекс концепта — это ``i ∈ 1..d-1``; ``0`` зарезервирован за нейтральным.
Вектор концепта ``i`` с уверенностью ``w`` — это ``w · h_i``; значения остаются
в ``[-1, 1]``.

Что означает «решить логическую задачу»
---------------------------------------
Возьмём Modus Ponens: есть посылка «A» с уверенностью ``w_f`` и правило
«A → B» с уверенностью ``w_r``. В концепт-пространстве правило — это
направление ``h_A ⊙ h_B = h_{A xor B}``. Связывание посылки с правилом даёт

    (w_f · h_A) ⊙ (w_r · h_{A xor B}) = w_f · w_r · h_B                (2)

то есть концепт ``B`` с уверенностью ``w_f · w_r``. Сходство с запросом ``h_B``
— это среднее поэлементного произведения, и по (1) оно равно ровно ``w_f·w_r``.
Modus Tollens — тот же расчёт с отрицаниями: посылка ``-w_f·h_B``, запрос
``-h_A``, и результат снова ``w_f·w_r``. Никакого отдельного правила для
толленса не нужно: отрицание — это направление, а не флаг.

Поэтому «уверенность» здесь не украшение: она проносится через связывание
линейно, и ответ — число из ``[0, 1]``, а не бит. Решение — порог 0.5.

Датасет детерминирован
----------------------
В таблице нет генератора случайных чисел: концепты — строки Адамара, порядок
перебора фиксирован, сетка уверенностей задана. Один и тот же код на Python и
на C++ строит **побайтово одну и ту же** таблицу, поэтому проверка в C++ не
зависит от Python. Это важнее, чем кажется: «100%» должно означать 100% на
независимо построенных данных.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

#: Ширина вектора концепта по умолчанию. Степень двойки — требование Адамара.
DEFAULT_WIDTH = 16

#: Сколько концептов в кодбуке: все ненулевые строки Адамара.
DEFAULT_CONCEPTS = DEFAULT_WIDTH - 1

#: Сетка уверенностей. Произведение двух значений из неё не меньше 0.5625,
#: поэтому «есть вывод» и «уверенность ≥ 0.5» — одно и то же.
DEFAULT_CONF = (1.0, 0.9, 0.75)

#: Уверенность постороннего (отвлекающего) канала: он всегда «почти уверен»,
#: чтобы граф не мог отличить его по величине и обязан был игнорировать.
DISTRACTOR_CONF = 0.8


def _parity_table(width: int) -> np.ndarray:
    """``parity[i] = popcount(i) & 1`` для ``i < width``.

    Чётность числа единичных бит — это же и есть знак элемента Адамара:
    ``H[i, j] = (-1)^popcount(i & j)``. Для ``width = 16`` достаточно таблицы
    на 16 значений, потому что ``i & j < 16``.
    """
    return np.asarray([bin(i).count("1") & 1 for i in range(width)], dtype=np.int8)


@dataclass(frozen=True)
class Codebook:
    """Кодбук концептов: строки Адамара и операции над ними.

    ``row(c)`` — вектор концепта ``c`` (``c = 0`` — нейтральный, все единицы).
    ``bind(a, b) = a ^ b`` — потому что произведение строк Адамара складывает
    их индексы по модулю два.
    """

    width: int = DEFAULT_WIDTH

    def __post_init__(self) -> None:
        if self.width < 2 or self.width & (self.width - 1):
            raise ValueError(f"ширина должна быть степенью двойки, получено {self.width}")
        # Матрица строится один раз: 16×16 — это 256 чисел, но строки
        # запрашиваются десятки тысяч раз при генерации таблицы.
        par = _parity_table(self.width)
        idx = np.arange(self.width, dtype=np.int64)
        mat = (1.0 - 2.0 * par[idx[:, None] & idx[None, :]]).astype(np.float32)
        object.__setattr__(self, "_mat", mat)

    def row(self, c: int) -> np.ndarray:
        """Вектор концепта ``c``: ``[width]`` из ``±1``."""
        return self._mat[int(c)]

    def matrix(self) -> np.ndarray:
        """Все строки: ``[width, width]``, ``m[c] = row(c)``."""
        return self._mat

    def bind(self, a: int, b: int) -> int:
        """Индекс связанного концепта: ``a xor b`` (см. формулу (1))."""
        return int(a) ^ int(b)

    def channel(self, c: int, conf: float = 1.0, sign: float = 1.0) -> np.ndarray:
        """Вектор концепта с уверенностью и знаком: ``conf·sign·h_c``."""
        return (np.float32(conf * sign) * self.row(c)).astype(np.float32)


# ---------------------------------------------------------------------------
#  Задачи
# ---------------------------------------------------------------------------
# Каналы перечислены в том порядке, в котором они лежат во входном векторе.
# Порядок — часть формата: его повторяет C++.


@dataclass(frozen=True)
class ConceptTask:
    """Логическая задача в концепт-пространстве.

    ``channels`` — имена каналов; ``query_channel`` — канал, который читает
    ассоциативное считывание (с ним сравнивается выход графа).
    """

    name: str
    channels: tuple[str, ...]
    query_channel: int
    description: str
    width: int = DEFAULT_WIDTH
    n_concepts: int = DEFAULT_CONCEPTS
    conf_grid: tuple[float, ...] = DEFAULT_CONF
    depth: int = 1
    #: Сколько продолжений перебирать на пару (A, B). Часть спецификации
    #: датасета, а не «настройка обучения»: C++ обязан построить ту же таблицу.
    continuations: int = 1

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_inputs(self) -> int:
        """Сколько скалярных входов у графа: каналы × ширина."""
        return self.n_channels * self.width

    def codebook(self) -> Codebook:
        return Codebook(self.width)

    # ------------------------------------------------------------------
    #  Перебор строк
    # ------------------------------------------------------------------
    def rows(self, split: str = "full") -> "ConceptDataset":
        """Таблица задачи.

        ``split="full"`` — весь перебор (на нём проверяется граф);
        ``split="train"`` — 80% пар ``(A, B)``: проверяется обобщение на
        невиданные связки концептов, а не запоминание таблицы.
        """
        cb = self.codebook()
        xs: list[np.ndarray] = []
        ys: list[float] = []
        kinds: list[int] = []
        depths: list[int] = []

        def keep(a: int, b: int) -> bool:
            if split == "full":
                return True
            # Детерминированное разбиение по паре (A, B): 4 из 5 пар идут в
            # обучение, каждая пятая — контрольная.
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
    """Один шаг вывода: Modus Ponens и Modus Tollens.

    Каналы: ``fact`` (посылка), ``rule`` (A → B), ``query`` (что проверяем),
    ``identity`` (нейтральный концепт) и ``distractor`` (посторонний концепт).
    Последние два — приманки: граф обязан их игнорировать, иначе сходство с
    запросом обнулится.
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
                neg_q_mp = (b % n) + 1      # заведомо не b
                neg_q_mt = (a % n) + 1      # заведомо не a
                for wf in self.conf_grid:
                    for wr in self.conf_grid:
                        rule = cb.channel(ab, wr)
                        ident = cb.channel(0)
                        dist = cb.channel(d, wd)
                        # --- положительные: MP и MT -------------------------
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
                        # --- отрицательные: вывод не следует ----------------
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
    """Два шага вывода: A → B → C.

    Каналы: ``fact``, ``rule1`` (A → B), ``rule2`` (B → C), ``query``,
    ``identity``, ``distractor``. Цепочка из одного правила подаётся как
    ``rule2 = identity``: связывание с нейтральным концептом — тождество,
    поэтому одна и та же структура обслуживает обе глубины.

    Отрицательный пример ``neg_rule`` подменяет второе правило: тогда выведенный
    концепт не совпадает с запросом, и это проверяет, что граф действительно
    использует ``rule2``, а не игнорирует его.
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
    #: Три уверенности в произведении дают 0.75³ = 0.42 < 0.5, то есть строка
    #: «вывод есть» перестала бы быть утверждаемой. Поэтому для цепочки сетка
    #: короче: минимальное произведение 0.9³ = 0.729.
    conf_grid: tuple[float, ...] = (1.0, 0.9)
    #: Сколько продолжений ``C`` перебирать для каждой пары ``(A, B)``.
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
                # --- глубина 1: второе правило — нейтральный концепт ------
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

                # --- глубина 2: A -> B -> C -------------------------------
                valid_c = [c for c in range(1, n + 1) if c not in (a, b)]
                for c in valid_c[: self.continuations]:
                    bc = cb.bind(b, c)
                    dist = cb.channel(1 + ((a * 5 + b * 3 + c) % n), wd)
                    bad = 1 + ((b ^ c ^ 5) % n)     # «испорченное» второе правило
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
    """Таблица: ``x [N, K, width]``, ``y [N]`` — уверенность вывода."""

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
        """``[N, K*width]`` — ровно то, что подаётся графу и C++."""
        return self.x.reshape(self.n_rows, -1)

    def decision(self) -> np.ndarray:
        return (self.y >= 0.5).astype(np.int8)

    def checksums(self) -> tuple[float, float]:
        """Суммы всех компонент таблицы.

        C++ печатает такие же числа, построив таблицу сам. Совпадение сумм —
        дешёвая, но действенная проверка: две независимые реализации выдали
        одну и ту же таблицу, а не «похожую».
        """
        return (
            float(self.x.sum(dtype=np.float64)),
            float(self.y.sum(dtype=np.float64)),
        )

    def describe(self, i: int) -> str:
        """Человекочитаемая строка — для отчётов и демо."""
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


#: Реестр задач. Имена совпадают с именами в C++ (см. buildConceptTable).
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


# ---------------------------------------------------------------------------
#  Считывание
# ---------------------------------------------------------------------------
def readout(channel_values: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Ассоциативное считывание: ``clamp(mean(out ⊙ query), 0, 1)``.

    ``channel_values`` — ``[..., width]``, ``query`` — ``[..., width]``.
    Скалярное произведение, делённое на ширину, по (1) равно уверенности, с
    которой выведенный концепт совпадает с запросом. Отрицательные значения
    (запрос противоположен выводу) отсекаются: это «нет», а не «минус есть».
    """
    sim = (channel_values * query).mean(axis=-1)
    return np.clip(sim, 0.0, 1.0)
