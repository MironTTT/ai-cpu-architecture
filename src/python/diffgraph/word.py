"""Задача на реальных словах: субъект-действие-объект и вопрос к тройке.

Что моделируется
----------------
Тройка ``(S, V, O)`` — «собака ест мясо» — кодируется в VSA-суперпозицию
роль-заполнитель::

    F = S ⊗ r_subj + V ⊗ r_verb + O ⊗ r_obj                     (1)

где ``⊗`` — поэлементное произведение (BIND), а ``r_*`` — векторы ролей.
Вопрос — это вектор роли: «кто?» = ``r_subj``, «что делает?» = ``r_verb``,
«что?» = ``r_obj``. Ответ получается **развязыванием**::

    F ⊗ r_subj = S + (шум от V и O)                             (2)

Шум от остальных слагаемых ортогонален ``S``: он связан с другими ролями,
поэтому его скалярное произведение с любым словом лексикона близко к нулю.
Граф должен найти именно (2), то есть один ``BIND``.

Почему не «Собака ⊗ Ест = Мясо»
-------------------------------
Потому что произведение двух случайных ``±1``-векторов — снова случайный
вектор, и он не равен вектору никакого слова. Равенство ``h_S ⊗ h_V = h_O``
выполняется только в группе Адамара (``h_a ⊙ h_b = h_{a xor b}``), где
«словарь» — это вся группа, а семантика — сложение индексов по модулю два. На
настоящих эмбеддингах такого равенства нет и быть не может. Поэтому «связать
субъект с действием» в VSA означает «положить их в одну суперпозицию под
разными ролями», а не «перемножить и получить третье слово».

Три задачи
----------
``svo1`` — одна тройка, один вопрос, 4 канала. Нужна одна связка:
``BIND(fact, query)``. Глубина 1.

``svo2`` — две тройки в одной суперпозиции, каждая под своей ролью клаузы,
вопрос составной: «в первой клаузе — кто?». Роль клаузы и роль вопроса лежат
в **разных каналах**, поэтому нужны две связки:
``BIND(BIND(fact, query_clause), query_role)``. Глубина 2.

``svo12`` — то же, что ``svo2``, но часть строк — простые вопросы, у которых
канал клаузы нейтрален (``BIND(fact, neutral) = fact``). Это не поблажка, а
модель реальной речи: простые и составные вопросы идут вперемешку, и именно
простая половина даёт градиенту первую опору. Прямое следствие: один и тот же
граф ``BIND(BIND(fact, q_clause), q_role)`` решает и простые, и составные
строки, потому что нейтральный элемент — единица связывания.

Нейтральный канал — это все единицы, а не ноль: ``BIND(x, 1) = x``. Поэтому
«нет клаузы» и «клауза номер ноль» — разные вещи, и граф обязан различать их
только через данные, а не через особый случай в коде.

Что здесь честно проверить
--------------------------
1. Слова, которых **не было в обучении** (10% существительных и 10% глаголов),
   остаются в контрольной таблице. Если граф выучил операцию, а не таблицу, он
   ответит и по незнакомым словам: связывание не зависит от содержания.
2. Ответ ищется по **всем 500 словам**, а не по трём кандидатам: случайное
   угадывание даёт 0.2%.
3. Теоретический потолок косинуса. Связывание не меняет норму, поэтому
   ``cos(F ⊗ r, S) = 1/√k``, где ``k`` — число слагаемых в суперпозиции: 0.577
   для одной тройки и 0.408 для двух. Это не ошибка обучения, а свойство
   суперпозиции; проверяется в отчёте.

Детерминизм
-----------
Ни одного ``random``: тройки перебираются умножением индекса на шаг, взаимно
простой с числом троек, приманка и отвлекающее слово — арифметика от индексов.
Один и тот же код на Python и C++ строит одну и ту же таблицу, поэтому проверка
в C++ не зависит от Python (см. контрольные суммы).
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

#: Сколько троек в таблице. Умножается на число вопросов (3 или 6).
DEFAULT_TRIPLES = 5000

#: Общее число различных троек, из которого выбираются строки таблицы.
TOTAL_TRIPLES = N_NOUNS * N_VERBS * N_NOUNS

#: Шаг перебора троек. Взаимно прост с ``TOTAL_TRIPLES = 2^10 · 5^6`` — значит,
#: перебор не имеет повторов, пока ``t < TOTAL_TRIPLES``.
#:
#: Число выбрано не «какое попало»: тройка раскладывается по смешанному
#: основанию как ``k = O·40000 + V·400 + S``, поэтому шаг по модулю 40000 задаёт
#: движение по ``(S, V)``, а старшая часть — по ``O``. Шаг ``682803 ≡ 2803
#: (40000)`` сдвигает ``V`` на 7, а ``S`` на 3 за строку; оба числа взаимно
#: просты со своими модулями, поэтому даже 5000 строк покрывают **все** 100
#: глаголов и все 400 существительных. С шагом 1000003 (≡ 3) глагол за строку
#: почти не менялся бы, и в таблицу попали бы 38 глаголов из 100.
TRIPLE_STRIDE = 682_803

#: Второй шаг — для второй клаузы. Сдвигает ``V`` на 13, ``S`` на 7, поэтому
#: клаузы независимы: у них не совпадают ни субъект, ни глагол.
TRIPLE_STRIDE_B = 1_165_207

#: Каждое ``HELD_OUT_EVERY``-е слово не участвует в обучении.
HELD_OUT_EVERY = 10

#: Имена вопросов в порядке строк внутри тройки.
ROLE_ORDER: tuple[str, ...] = ("subj", "verb", "obj")


def triple(t: int, stride: int = TRIPLE_STRIDE) -> tuple[int, int, int]:
    """Тройка номер ``t``: индексы слов ``(S, V, O)`` в ``0..N_WORDS-1``.

    Перебор — умножение на шаг, взаимно простой с числом троек: ``t`` пробегает
    все 16 миллионов троек без повторов, но по «кривой», а не подряд. Кривая
    нужна, чтобы 5000 строк покрывали весь лексикон: см. пояснение к
    ``TRIPLE_STRIDE``.
    """
    k = (int(t) * int(stride)) % TOTAL_TRIPLES
    s = k % N_NOUNS
    v = (k // N_NOUNS) % N_VERBS
    o = (k // (N_NOUNS * N_VERBS)) % N_NOUNS
    return s, N_NOUNS + v, o


def is_seen_word(idx: int) -> bool:
    """Встречается ли слово в обучении. Каждое 10-е — нет.

    Существительные и глаголы считаются отдельно, иначе «каждое 10-е» дало бы
    50 отложенных существительных и 0 глаголов.
    """
    i = int(idx)
    if i < N_NOUNS:
        return i % HELD_OUT_EVERY != HELD_OUT_EVERY - 1
    return (i - N_NOUNS) % HELD_OUT_EVERY != HELD_OUT_EVERY - 1


@dataclass(frozen=True)
class WordTask:
    """Задача: каналы, глубина и параметры генератора таблицы.

    ``rows("full")`` возвращает всю таблицу, ``rows("train")`` — только строки,
    все слова которых встречались в обучении, ``rows("unseen")`` — остальные.
    """

    name: str
    channels: tuple[str, ...]
    n_clauses: int
    n_triples: int = DEFAULT_TRIPLES
    n_simple: int = 0
    kind: str = "hash"
    width: int = DEFAULT_WIDTH

    # ------------------------------------------------------------------
    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_words(self) -> int:
        """Сколько слов в лексиконе: столько кандидатов у поиска."""
        return N_WORDS

    @property
    def n_rows(self) -> int:
        # Простые строки — 3 вопроса на тройку, составные — 6.
        simple = min(self.n_simple, self.n_triples)
        compound = self.n_triples - simple
        return simple * 3 + compound * 3 * self.n_clauses

    @property
    def depth(self) -> int:
        """Сколько связок нужно, чтобы ответить на самый сложный вопрос."""
        return 2 if self.n_clauses == 2 and self.n_triples > self.n_simple else 1

    @property
    def lexicon(self) -> Lexicon:
        return get_lexicon(self.kind, self.width)

    @property
    def query_channels(self) -> tuple[int, ...]:
        """Каналы, несущие вопрос (в порядке применения)."""
        if self.n_clauses == 1:
            return (1,)
        return (1, 2)

    @property
    def neutral_channel(self) -> int:
        return 3 if self.n_clauses == 2 else 2

    @property
    def distractor_channel(self) -> int:
        return 4 if self.n_clauses == 2 else 3

    # ------------------------------------------------------------------
    def rows(self, split: str = "full") -> "WordDataset":
        """Построить таблицу (кэшируется на экземпляре задачи)."""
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

    # ------------------------------------------------------------------
    def _plan(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """План строк: тройки ``[n,2,3]``, роль ``[n]``, клауза ``[n]``, простая ``[n]``.

        Цикл на Python по тройкам (их тысячи) выбран намеренно: он один в один
        повторяет то, что делает C++ при потоковой генерации, и его видно
        глазами. Векторизовать здесь нечего — сама генерация занимает десятки
        миллисекунд, а отладка дублированной формулы дороже.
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
                    # Две клаузы совпали (бывает ровно один раз на весь перебор):
                    # тогда вопрос «в какой клаузе?» теряет смысл. Сдвигаем
                    # объект второй клаузы — правило детерминированное, его
                    # повторяет C++.
                    b = (b[0], b[1], (b[2] + 1) % N_NOUNS)
                for cl in (0, 1):
                    if self.n_clauses == 1 and cl == 1:
                        continue
                    for r in range(3):
                        # Обе клаузы всегда лежат в строке: вторая — не мусор, а
                        # полноценный отвлекающий факт, который граф обязан
                        # подавить, прежде чем ответить. Раньше здесь стояло
                        # `list(a) if cl == 0 else list(b)`, и для вопроса по
                        # второй клаузе первая подменялась ею же — задача
                        # становилась заметно легче, чем задумано.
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
            # Простая строка: клауза нейтральна, BIND(fact, 1) = fact.
            x[:, 1, :] = np.where(
                simple[:, None], lex.neutral()[None, :], cl_vecs[clause]
            )
            x[:, 2, :] = role_vecs[role]

        x[:, self.neutral_channel, :] = lex.neutral()

        # Отвлекающий канал: настоящее слово, но заведомо не ответ.
        dist = np.empty(n, dtype=np.int16)
        for i in range(n):
            d = (int(triples[i, 0, 0]) * 7 + 13 + int(role[i])) % self.n_words
            bad = {int(triples[i, cl, q]) for cl in range(self.n_clauses) for q in range(3)}
            while d in bad:
                d = (d + 1) % self.n_words
            dist[i] = d
        x[:, self.distractor_channel, :] = mat[1 + dist]

        # ---- ответ и признак «все слова знакомы» --------------------------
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
    """Таблица: ``x [N, K, width]``, ``y [N]`` — индекс слова-ответа."""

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
        """Суммы компонент таблицы и индексов ответов — сверка с C++."""
        return (
            float(self.x.sum(dtype=np.float64)),
            float(self.y.sum(dtype=np.float64)),
        )

    def describe(self, i: int) -> str:
        """Человекочитаемая строка: тройка, вопрос, ответ."""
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


#: Задачи этапа 6. Имена совпадают с C++ (см. ``buildWordRows``).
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
    """Косинусы вектора со всеми словами лексикона: ``[N, n_words]``.

    В отличие от этапа 5, выход — не число из ``[0, 1]``, а **вектор**, который
    сравнивается со всем лексиконом. Скалярного сходства тут недостаточно:
    ответ — одно из 500 слов, а не «да/нет».
    """
    q = np.asarray(query_channel, dtype=np.float32)
    words = lexicon.words().astype(np.float32)
    qn = np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    wn = np.linalg.norm(words, axis=-1).clip(min=1e-12)
    return (q / qn) @ (words / wn[:, None]).T
