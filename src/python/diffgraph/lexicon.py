"""Лексикон: реальные слова и псевдо-эмбеддинги, приведённые к виду VSA.

Зачем этот модуль
-----------------
Этап 5 доказал, что градиент находит структуру связывания на **15 синтетических
концептах** ширины 16. Здесь тот же механизм переносится на **500 настоящих
английских слов** и вектор ширины 512. Меняется только кодбук, а структура
графа, операции и считывание остаются прежними.

Два кодбука
-----------
* ``hadamard`` — строки матрицы Адамара порядка 512. Они **точно** ортогональны
  (``<h_i, h_j> = 512·[i = j]``), то есть это идеальный VSA-случай: слова не
  мешают друг другу вообще. Годится как нижняя граница сложности.
* ``hash`` — псевдослучайные ``±1``-векторы, полученные целочисленным хешем от
  пары (слово, компонента). Они только **почти** ортогональны: косинус
  случайной пары распределён вокруг нуля с шириной ``1/√512 ≈ 0.044``. Это
  честная модель реальных эмбеддингов: у Word2Vec и GloVe векторы тоже не
  ортогональны, а лишь слабо коррелированы.

Почему хеш, а не ``numpy.random``
---------------------------------
Потому что таблицу должен уметь построить **и C++**, побитово так же. Любой
ГПСЧ пришлось бы воспроизводить в двух языках; целочисленный хеш
(``popcount(mix32(...))``) воспроизводится тривиально и не зависит от версии
библиотеки. Ровно по той же причине на этапе 5 не было ни одного ``random``.

Почему не настоящий Word2Vec прямо здесь
----------------------------------------
Потому что тогда результат перестал бы быть воспроизводимым без скачивания
модели на гигабайт. Но адаптер есть: :func:`from_embeddings` берёт любую
матрицу ``[слов, размерность]`` (Word2Vec, GloVe, fastText), проецирует её
детерминированной ``±1``-матрицей и бинаризует знак. Это стандартный приём
перевода эмбеддингов в VSA; см. §5 документа.

Раскладка индексов
------------------
   0            нейтральный элемент (все единицы): BIND с ним ничего не меняет
   1..500       слова: 400 существительных, затем 100 глаголов
   501..506     роли: subject, verb, object, clause_a, clause_b, decoy

Всего 507 векторов при ширине 512 — ровно столько, сколько помещается в
кодбук без повторов.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Ширина вектора. Степень двойки: этого требует матрица Адамара.
DEFAULT_WIDTH = 512

#: Существительные: 400 слов. Порядок фиксирован — от него зависят индексы.
NOUNS: tuple[str, ...] = (
    # животные
    "dog", "cat", "horse", "cow", "pig", "sheep", "goat", "chicken", "duck", "goose",
    "rabbit", "mouse", "rat", "fox", "wolf", "bear", "deer", "lion", "tiger", "elephant",
    "monkey", "snake", "frog", "fish", "bird", "whale", "shark", "ant", "bee", "spider",
    "eagle", "owl", "donkey", "camel", "turtle", "dolphin", "butterfly", "worm",
    "puppy", "kitten",
    # еда
    "bread", "butter", "cheese", "milk", "meat", "egg", "rice", "soup", "salad", "fruit",
    "apple", "banana", "orange", "grape", "lemon", "potato", "tomato", "carrot",
    "onion", "pepper",
    "sugar", "salt", "honey", "cake", "cookie", "pie", "chocolate", "coffee", "tea",
    "juice",
    "water", "wine", "beer", "corn", "beans", "nuts", "berry", "mushroom", "garlic",
    "ginger",
    # кухня
    "plate", "bowl", "cup", "glass", "spoon", "fork", "knife", "bottle", "pot", "pan",
    "oven", "stove", "fridge", "table", "chair", "towel", "soap", "brush", "basket",
    "box",
    # дом
    "house", "room", "door", "window", "wall", "floor", "roof", "garden", "yard",
    "fence",
    "bed", "pillow", "blanket", "lamp", "candle", "mirror", "shelf", "drawer",
    "closet", "curtain",
    # город
    "street", "road", "bridge", "park", "shop", "market", "bank", "school", "church",
    "hospital",
    "station", "airport", "harbor", "tower", "castle", "museum", "theater", "library",
    "office", "factory",
    "restaurant", "hotel", "cafe", "stadium", "prison", "farm", "garage", "tunnel",
    "square", "corner",
    # транспорт
    "car", "bus", "train", "plane", "ship", "boat", "bicycle", "motorcycle", "taxi",
    "truck",
    "wheel", "ticket", "luggage", "map", "compass", "passport", "suitcase", "island",
    "valley", "hill",
    # природа
    "river", "lake", "sea", "ocean", "mountain", "forest", "desert", "field", "meadow",
    "beach",
    "sky", "cloud", "rain", "snow", "wind", "storm", "thunder", "lightning", "fog",
    "ice",
    "fire", "stone", "sand", "rock", "soil", "mud", "dust", "leaf", "branch", "root",
    "tree", "flower", "grass", "seed", "bush", "moss", "vine", "thorn", "petal", "bark",
    # тело
    "hand", "foot", "head", "eye", "ear", "nose", "mouth", "tooth", "tongue", "lip",
    "arm", "leg", "finger", "knee", "shoulder", "back", "chest", "neck", "skin", "hair",
    "heart", "brain", "blood", "bone", "muscle", "stomach", "lung", "liver", "kidney",
    "throat",
    # одежда
    "shirt", "dress", "coat", "jacket", "hat", "cap", "shoe", "boot", "sock",
    "glove",
    "scarf", "belt", "tie", "button", "pocket", "collar", "sleeve", "cloth", "silk",
    "wool",
    # инструменты
    "hammer", "nail", "screw", "saw", "axe", "drill", "rope", "chain", "hook",
    "needle",
    "shovel", "ladder", "bucket", "broom", "mop", "sponge", "wire", "tape", "glue",
    "torch",
    # материалы
    "wood", "metal", "steel", "iron", "gold", "silver", "copper", "clay", "rubber",
    "plastic",
    # бумаги
    "book", "page", "letter", "word", "name", "number", "picture", "photo", "card",
    "note",
    "pen", "pencil", "ink", "envelope", "stamp", "label", "sign", "title", "list",
    "diary",
    # музыка
    "song", "music", "drum", "guitar", "piano", "violin", "flute", "horn", "bell",
    "whistle",
    # спорт
    "ball", "game", "team", "player", "goal", "race", "match", "score", "prize",
    "medal",
    "coach", "referee", "fan", "net", "racket", "bat", "helmet", "track", "trophy",
    "arena",
    # работа
    "job", "money", "price", "cost", "profit", "trade", "salary", "contract",
    "company", "chef",
    "boss", "worker", "farmer", "doctor", "nurse", "teacher", "student", "lawyer",
    "driver", "guard",
    # абстрактное
    "love", "fear", "hope", "dream", "idea", "story", "truth", "lie", "secret", "joke",
    "peace", "war", "law", "rule", "right", "wrong", "power", "choice", "chance",
    "danger",
    "time", "year", "day", "night", "morning", "evening", "week", "month", "season",
    "hour",
    "light", "dark", "color", "shape", "size", "weight", "length", "depth", "width",
    "height",
)

#: Глаголы: 100 слов. Множества не пересекаются — проверяется в :func:`validate`.
VERBS: tuple[str, ...] = (
    "eat", "drink", "taste", "smell", "touch", "see", "hear", "watch", "look", "find",
    "take", "give", "hold", "carry", "drop", "make", "build", "break", "fix", "cut",
    "open", "close", "push", "pull", "throw", "catch", "buy", "sell", "send", "receive",
    "read", "write", "draw", "paint", "count", "measure", "weigh", "fill", "empty",
    "pour",
    "walk", "run", "jump", "swim", "fly", "drive", "ride", "sit", "stand", "sleep",
    "think", "know", "learn", "teach", "play", "sing", "dance", "laugh", "cry", "smile",
    "shout", "whisper", "speak", "say", "tell", "ask", "answer", "help", "hurt", "kill",
    "feed", "grow", "plant", "wash", "clean", "lift", "lower", "turn", "spin", "shake",
    "wait", "wake", "rest", "travel", "visit", "leave", "arrive", "return", "follow",
    "lead",
    "cover", "hide", "show", "search", "lose", "win", "beat", "fight", "defend",
    "attack",
)

#: Слова лексикона: сначала существительные, потом глаголы.
WORDS: tuple[str, ...] = NOUNS + VERBS

#: Сколько существительных и глаголов: от этого зависят индексы слов.
N_NOUNS = len(NOUNS)
N_VERBS = len(VERBS)

#: Сколько слов. Сюда же привязаны индексы в раскладке.
N_WORDS = len(WORDS)

#: Индекс нейтрального элемента (все единицы). Связывание с ним — тождество.
NEUTRAL_ID = 0

#: Индексы ролей. Начинаются сразу за словами.
ROLE_SUBJ = N_WORDS + 1
ROLE_VERB = N_WORDS + 2
ROLE_OBJ = N_WORDS + 3
ROLE_CLAUSE_A = N_WORDS + 4
ROLE_CLAUSE_B = N_WORDS + 5
ROLE_DECOY = N_WORDS + 6

#: Имя роли -> её индекс в кодбуке.
ROLES: dict[str, int] = {
    "subj": ROLE_SUBJ,
    "verb": ROLE_VERB,
    "obj": ROLE_OBJ,
    "clause_a": ROLE_CLAUSE_A,
    "clause_b": ROLE_CLAUSE_B,
    "decoy": ROLE_DECOY,
}

#: Сколько всего векторов нужно построить (слова + роли + нейтральный).
N_VECTORS = ROLE_DECOY + 1

#: Доступные кодбуки.
KINDS: tuple[str, ...] = ("hash", "hadamard")


# ---------------------------------------------------------------------------
#  Целочисленные примитивы: одно и то же в Python и в C++
# ---------------------------------------------------------------------------
#: Таблица числа единичных бит для 16-битных половин — строится один раз.
_POP16 = np.asarray([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def _popcount(x: np.ndarray) -> np.ndarray:
    """Число единичных бит 32-битного слова, через таблицу на 65536 входов."""
    lo = _POP16[x & 0xFFFF]
    hi = _POP16[(x >> 16) & 0xFFFF]
    return (lo + hi).astype(np.uint8)


def hashed_sign(idx: np.ndarray, j: np.ndarray, salt: int = 0) -> np.ndarray:
    """Знак компоненты ``j`` вектора ``idx``: ``(-1)^popcount(idx·A + j·B + salt)``.

    Коэффициенты ``A = 0x9E3779B1`` и ``B = 0x85EBCA77`` — нечётные константы
    (золотое сечение), поэтому разные ``(idx, j)`` дают разные 32-битные слова, а
    чётность их единичных бит выглядит как честная монетка. Перемешивания
    (murmur-финализатора) здесь нет намеренно: лишние пять операций на компоненту
    не улучшают ортогональность — измеренная ``rms`` косинуса **0.0441** совпала с
    теорией ``1/√512 = 0.0442`` уже без него.

    Аргументы — массивы любой формы, результат той же формы: ``±1`` как float32.
    Формула обязана совпадать с ``hashedSign`` в C++ побитово: сложение идёт с
    маской 32 бита, то есть с переполнением, как в ``uint32_t``.
    """
    x = (idx.astype(np.uint64) * np.uint64(0x9E3779B1)
         + j.astype(np.uint64) * np.uint64(0x85EBCA77)
         + np.uint64(salt)) & np.uint64(0xFFFFFFFF)
    parity = _popcount(x) & np.uint8(1)
    return np.where(parity == 0, np.float32(1.0), np.float32(-1.0))


def hadamard_row(idx: int, width: int) -> np.ndarray:
    """Строка Адамара: ``h_i[j] = (-1)^popcount(i & j)``, точно ортогональны."""
    j = np.arange(width, dtype=np.int64)
    parity = _popcount(np.uint64(idx) & j.astype(np.uint64)) & np.uint8(1)
    return np.where(parity == 0, np.float32(1.0), np.float32(-1.0))


@dataclass(frozen=True)
class Lexicon:
    """Кодбук: слова + роли, по одному ``±1``-вектору ширины ``width``.

    ``vector(i)`` работает для любого индекса из раскладки: ``0`` — нейтральный,
    ``1..N_WORDS`` — слова, дальше роли. Кэш матрицы строится один раз в
    ``__post_init__``: 507×512 — это 260 тысяч чисел, их нельзя пересчитывать
    на каждой строке таблицы.
    """

    kind: str = "hash"
    width: int = DEFAULT_WIDTH

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"неизвестный кодбук: {self.kind!r}; есть {KINDS}")
        if self.width < 4 or (self.width & (self.width - 1)):
            raise ValueError(f"ширина должна быть степенью двойки, получено {self.width}")
        if N_VECTORS > self.width:
            raise ValueError(
                f"в кодбук не помещаются {N_VECTORS} векторов при ширине {self.width}"
            )
        object.__setattr__(self, "_mat", self._build())

    def _build(self) -> np.ndarray:
        """Матрица ``[N_VECTORS, width]``: строка 0 — нейтральный элемент."""
        mat = np.empty((N_VECTORS, self.width), dtype=np.float32)
        mat[NEUTRAL_ID] = 1.0            # нейтральный: h_0 во всех кодбуках
        ids = np.arange(1, N_VECTORS, dtype=np.int64)
        if self.kind == "hadamard":
            for i in ids:
                mat[int(i)] = hadamard_row(int(i), self.width)
        else:
            j = np.arange(self.width, dtype=np.int64)
            sign = hashed_sign(ids[:, None], j[None, :])
            mat[1:] = sign.astype(np.float32)
        return mat

    # ------------------------------------------------------------------
    def vector(self, idx: int) -> np.ndarray:
        """Вектор вектора ``idx``: ``[width]`` из ``±1``."""
        return self._mat[int(idx)]

    def matrix(self) -> np.ndarray:
        """Все векторы: ``[N_VECTORS, width]``."""
        return self._mat

    def words(self) -> np.ndarray:
        """Только векторы слов: ``[N_WORDS, width]`` — то, по чему идёт поиск."""
        return self._mat[1 : N_WORDS + 1]

    def word(self, i: int) -> str:
        """Слово по индексу ``0..N_WORDS-1``."""
        return WORDS[int(i)]

    def word_id(self, w: str) -> int:
        """Индекс слова (``0..N_WORDS-1``); для ролей не применяется."""
        return _WORD_INDEX[w]

    def role(self, name: str) -> np.ndarray:
        """Вектор роли: ``r_subj``, ``r_verb``, ``r_obj``, ``r_clause_a``…"""
        return self._mat[ROLES[name]]

    def neutral(self) -> np.ndarray:
        return self._mat[NEUTRAL_ID]

    # ------------------------------------------------------------------
    def gram_stats(self) -> dict[str, float]:
        """Насколько кодбук ортогонален — то, что называют «свойством VSA».

        Считается по **словам** (``500×500``): вне диагонали идеал — ноль.
        """
        m = self.words().astype(np.float64)
        cos = (m @ m.T) / float(self.width)
        n = cos.shape[0]
        off = cos[~np.eye(n, dtype=bool)]
        return {
            "max_abs_cos": float(np.abs(off).max()),
            "rms_cos": float(np.sqrt((off ** 2).mean())),
            "mean_abs_cos": float(np.abs(off).mean()),
            "theory_rms": float(1.0 / np.sqrt(self.width)),
        }

    def describe(self) -> str:
        s = self.gram_stats()
        return (
            f"кодбук={self.kind} ширина={self.width} слов={N_WORDS} ролей={len(ROLES)}; "
            f"|cos| вне диагонали: макс {s['max_abs_cos']:.3f}, "
            f"среднеквадратично {s['rms_cos']:.4f} "
            f"(у случайных ±1 ожидается ~{s['theory_rms']:.4f})"
        )


#: Индекс слова по его написанию — заполняется ниже, после проверки лексикона.
_WORD_INDEX: dict[str, int] = {w: i for i, w in enumerate(WORDS)}


def validate() -> None:
    """Проверить лексикон: размеры, повторы, пересечение множеств.

    Дешёвая проверка, но она ловит самую обидную ошибку: если одно и то же
    слово попало и в существительные, и в глаголы, в лексиконе появляются два
    одинаковых слова — и «точность по 500 словам» становится неправдой.
    """
    if len(NOUNS) != 400:
        raise ValueError(f"существительных должно быть 400, а не {len(NOUNS)}")
    if len(VERBS) != 100:
        raise ValueError(f"глаголов должно быть 100, а не {len(VERBS)}")
    if len(set(NOUNS)) != len(NOUNS):
        dup = sorted({w for w in NOUNS if NOUNS.count(w) > 1})
        raise ValueError(f"повторы среди существительных: {dup}")
    if len(set(VERBS)) != len(VERBS):
        dup = sorted({w for w in VERBS if VERBS.count(w) > 1})
        raise ValueError(f"повторы среди глаголов: {dup}")
    both = sorted(set(NOUNS) & set(VERBS))
    if both:
        raise ValueError(f"слова одновременно существительные и глаголы: {both}")
    for w in WORDS:
        if not w.isalpha() or not w.islower():
            raise ValueError(f"слово должно быть строчными буквами: {w!r}")
    if N_VECTORS > DEFAULT_WIDTH:
        raise ValueError("векторы не помещаются в кодбук ширины по умолчанию")


def from_embeddings(
    matrix: np.ndarray,
    words: tuple[str, ...],
    width: int = DEFAULT_WIDTH,
    salt: int = 0x51ED2701,
) -> tuple[np.ndarray, dict[str, float]]:
    """Свести настоящие эмбеддинги к ``±1``-векторам VSA.

    Приём стандартный: центрировать, спроецировать детерминированной
    ``±1``-матрицей на ``width`` измерений (почти сохраняет попарные косинусы —
    лемма Джонсона–Линденштраусса), затем взять знак. Обратно к float-векторам
    это уже не сводится, но VSA и не требует: нужны лишь различимость и
    устойчивое сходство.

    Возвращает ``(векторы [n, width], отчёт)``. Отчёт содержит, насколько
    сохранились попарные косинусы и сколько пар слов склеились после знака.
    """
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("ожидалась матрица [слов, размерность]")
    if x.shape[0] != len(words):
        raise ValueError("число строк матрицы не совпало с числом слов")
    x = x - x.mean(axis=0, keepdims=True)

    d = x.shape[1]
    j = np.arange(d, dtype=np.int64)
    proj = hashed_sign(np.arange(width, dtype=np.int64)[:, None], j[None, :], salt)
    proj = proj.astype(np.float64) / np.sqrt(d)          # [width, d]
    reduced = x @ proj.T                                  # [n, width]

    bipolar = np.where(reduced >= 0.0, 1.0, -1.0).astype(np.float32)
    # Ноль после знака — это тоже выбор; фиксируем его в +1, чтобы не зависеть
    # от того, как numpy сравнивает -0.0.

    # Сколько косинусов сохранилось: корреляция исходных и бинарных.
    def _cos(m: np.ndarray) -> np.ndarray:
        m = m.astype(np.float64)
        m = m / np.linalg.norm(m, axis=1, keepdims=True)
        return m @ m.T

    c0 = _cos(x)
    c1 = _cos(bipolar)
    iu = np.triu_indices(c0.shape[0], k=1)
    corr = float(np.corrcoef(c0[iu], c1[iu])[0, 1])
    dup_pairs = int((np.abs(c1[iu]) > 0.999).sum())
    report = {
        "cosine_retention": round(corr, 4),
        "collapsed_pairs": float(dup_pairs),
        "rms_error": round(float(np.sqrt(((c0[iu] - c1[iu]) ** 2).mean())), 4),
    }
    return bipolar, report


def get_lexicon(kind: str = "hash", width: int = DEFAULT_WIDTH):
    """Кодбук по имени.

    Этап 6 — ``hash``/``hadamard`` (случайные ``±1``). Этап 7 — ``glove100-dense``,
    ``glove100-bipolar`` и т. п.: те же 512 компонент, но векторы выведены из
    настоящих эмбеддингов. Поэтому весь остальной код (граф, обучение, экспорт
    в C++) не знает, откуда взялся кодбук, — он просто спрашивает ``words()``
    и ``role()``.
    """
    if kind.startswith("glove"):
        from .semantic import get_semantic_space

        return get_semantic_space(kind, width)
    return Lexicon(kind=kind, width=width)


if __name__ == "__main__":       # pragma: no cover — ручная проверка
    validate()
    for kind in KINDS:
        lex = get_lexicon(kind)
        print(lex.describe())
    lex = get_lexicon("hash")
    print("слова:", ", ".join(lex.word(i) for i in range(8)), "…")
    print("роли:", {name: int(i) for name, i in ROLES.items()})
