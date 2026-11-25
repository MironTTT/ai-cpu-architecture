"""Семантическое концепт-пространство: GloVe -> VSA (этап 7).

Задача этапа
------------
На этапе 6 кодбук был случайным: слово — это ``±1``-вектор, у которого «собака»
и «волк» не более похожи, чем «собака» и «стол». Алгебра работала, но смысла в
ней не было. Здесь векторы берутся из настоящих эмбеддингов (GloVe), то есть
соседство слов определяется корпусом, а не генератором случайных чисел.

Из чего состоит переход
-----------------------
1. **Загрузка.** ``glove-wiki-gigaword-{50,100,300}`` — те же файлы, что отдаёт
   ``gensim.downloader.load("glove-wiki-gigaword-100")`` (это и есть
   word2vec-текст из релиза gensim-data). Скачиваются один раз в ``data/glove``,
   разбираются в ``.npy`` и кэшируются.
2. **Словарь.** 2000 слов: сначала 500 слов этапа 6 (их индексы обязаны
   совпасть, иначе перестанут работать таблицы и C++), затем курируемый
   семантический набор (родство, столицы, животные, еда, жилища, профессии,
   материалы), затем — частотное заполнение из GloVe с фильтром морфологии.
3. **Проекция под VSA.** 300 (или 100) компонент GloVe — это не VSA-вектор:
   компоненты коррелируют, а ширина мала. Поэтому:

   * центрируем (убираем общий для всех слов сдвиг — он не несёт смысла);
   * выбрасываем несколько главных компонент (они кодируют частоту и «часть
     речи», а не смысл; на аналогиях это даёт заметный прирост);
   * проецируем матрицей Адамара-стиля ``±1/√width`` — это projection
     Джонсона-Линденштраусса: попарные расстояния сохраняются с точностью
     ``O(1/√width)``, а сами векторы становятся «как случайные» (некоррелированные
     компоненты) и полноразмерными;
   * нормируем на единицу.

   Получается кодбук, у которого **и** геометрия настоящая (косинус близок к
   косинусу GloVe), **и** формат VSA-совместимый.

4. **Квантование (по желанию).** ``bipolar`` — знак каждой компоненты. Это
   возвращает точную ±1-алгебру (``BIND`` становится инволюцией: ``(a⊙b)⊙b = a``
   ровно), но теряет часть геометрии. Что именно теряется — измеряется
   (``retention``) и записывается в отчёт, а не замалчивается.

Почему ширина 512, а не 300
---------------------------
Ширина VSA-вектора — это не размерность эмбеддинга. Проекция Джонсона-
Линденштраусса переводит 300 компонент в 512: потерь геометрии почти нет
(``corr(cos) ≈ 0.976`` при 100d и 512), зато появляется место для ролей и
суперпозиции, а ``1/√512`` — тот же масштаб шума, что и на этапе 6. Поэтому
сравнение этапов 6 и 7 идёт «при прочих равных»: те же 512 компонент.
"""

from __future__ import annotations

import gzip
import json
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .lexicon import WORDS, hashed_sign

# ---------------------------------------------------------------------------
#  Где лежат данные
# ---------------------------------------------------------------------------
#: Корень проекта: считается от файла, а не от текущего каталога, иначе
#: ``python -m diffgraph.sem_cli`` из другого каталога писал бы кодбук рядом
#: с собой, а C++ его бы не нашёл.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: Каталог с исходными файлами GloVe (в git не попадает: 66–376 МБ).
DATA_DIR = PROJECT_ROOT / "data" / "glove"

#: Каталог с готовыми кодбуками (это уже артефакт: его читает C++).
SPACE_DIR = PROJECT_ROOT / "results" / "semantic"

#: Те же файлы, которые скачивает ``gensim.downloader``: релиз gensim-data.
GLOVE_URLS: dict[int, str] = {
    d: ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
        f"glove-wiki-gigaword-{d}/glove-wiki-gigaword-{d}.gz")
    for d in (50, 100, 300)
}

#: Размерность эмбеддинга по умолчанию. 300 — лучшее качество аналогий;
#: 100 быстрее и на 200 МБ легче, разница в отчёте показана.
DEFAULT_DIM = 100

#: Сколько слов в семантическом лексиконе.
DEFAULT_VOCAB = 2000

#: Сколько главных компонент выбрасывать.
#:
#: Оставлено нулём по измерению, а не по традиции. Вычитание первых компонент
#: (частота, часть речи) — стандартный трюк word2vec, и он действительно
#: применялся в первой версии (drop_pcs=3). Замер на всех четырёх задачах:
#: ``drop 0`` -> corr 0.957, NN@1 80.5%, аналогии 88.9%;
#: ``drop 3`` -> corr 0.716, NN@1 70.8%, аналогии 90.7%.
#: То есть выигрыш в аналогиях — один тупл из 54 (шум), а геометрия GloVe
#: теряется по-настоящему. Проще и честнее не вычитать ничего; параметр
#: оставлен для абляции (``--drop-pcs``).
DEFAULT_DROP_PCS = 0

#: Соль проекции: фиксирована, чтобы и Python, и C++ (через файл) видели одно.
DEFAULT_SALT = 0x51ED2701

#: Варианты кодбука.
QUANTIZE: tuple[str, ...] = ("dense", "bipolar")

#: Абляции для проверки «а смысл вообще нужен?».
#:
#: ``none`` — настоящие GloVe-векторы;
#: ``shuf`` — те же векторы, но приписанные другим словам (рвётся только связь
#: «слово ↔ вектор», статистика кодбука та же);
#: ``rand`` — случайные ``±1`` вместо GloVe (то есть ровно кодбук этапа 6, но на
#: 2000 слов).
#:
#: Если граф решает задачу при ``shuf``/``rand`` так же, как при ``none``, значит
#: он не пользовался смыслом. Это и есть контрольный опыт: он должен провалиться
#: на аналогиях.
VARIANTS: tuple[str, ...] = ("none", "shuf", "rand")

#: Роли этапа 7. Первые шесть совпадают с этапом 6 (индексы и смысл), дальше
#: добавлены две оси для задачи о транзитивности (``gt`` — «больше», ``lt`` —
#: «меньше»).
ROLES_SEM: tuple[str, ...] = (
    "subj", "verb", "obj", "clause_a", "clause_b", "decoy", "gt", "lt",
)

#: Индекс роли в матрице кодбука.
ROLE_INDEX_SEM: dict[str, int] = {name: i for i, name in enumerate(ROLES_SEM)}


# ---------------------------------------------------------------------------
#  Курируемый словарь
# ---------------------------------------------------------------------------
#: Слова, которые нужны задачам этапа 7. Порядок важен только для
#: воспроизводимости: сначала идут 500 слов этапа 6, потом этот список.
#:
#: Почему не «просто топ-2000 GloVe»: у задач есть конкретные факты («собака
#: ест мясо», «столица Франции — Париж»), и все их слова обязаны быть в
#: лексиконе. Частотное заполнение добавляет остальное, но смысловой каркас
#: задаётся здесь — это часть постановки задачи, а не подгонка под ответ.
ROYAL: tuple[str, ...] = (
    "man", "woman", "king", "queen", "boy", "girl", "prince", "princess",
    "actor", "actress", "waiter", "waitress", "father", "mother", "son",
    "daughter", "brother", "sister", "husband", "wife", "uncle", "aunt",
    "nephew", "niece", "grandfather", "grandmother", "god", "goddess", "hero",
    "heroine", "emperor", "empress", "duke", "duchess", "policeman",
    "policewoman", "monk", "nun", "sir", "madam", "landlord", "landlady",
    "male", "female", "gentleman", "lady",
)

CAPITALS: tuple[str, ...] = (
    "paris", "france", "italy", "rome", "berlin", "germany", "spain", "madrid",
    "russia", "moscow", "japan", "tokyo", "china", "beijing", "england",
    "london", "egypt", "cairo", "greece", "athens", "portugal", "lisbon",
    "austria", "vienna", "poland", "warsaw", "norway", "oslo", "sweden",
    "stockholm", "finland", "helsinki", "denmark", "copenhagen", "belgium",
    "brussels", "switzerland", "bern", "hungary", "budapest", "ireland",
    "dublin", "canada", "ottawa", "australia", "canberra", "korea", "seoul",
    "thailand", "bangkok", "iran", "tehran", "iraq", "baghdad", "cuba",
    "havana", "india", "delhi", "netherlands", "amsterdam", "czech", "prague",
    "turkey", "ankara", "brazil", "brasilia", "mexico", "argentina",
)

NUMBERS: tuple[str, ...] = (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "eighth", "ninth", "tenth",
)

ANIMALS: tuple[str, ...] = (
    "dog", "cat", "horse", "cow", "pig", "sheep", "goat", "chicken", "duck",
    "goose", "rabbit", "mouse", "rat", "fox", "wolf", "bear", "deer", "lion",
    "tiger", "elephant", "monkey", "snake", "frog", "fish", "bird", "whale",
    "shark", "ant", "bee", "spider", "eagle", "owl", "donkey", "camel",
    "turtle", "dolphin", "butterfly", "worm", "puppy", "kitten",
)

#: Слова фактов: еда, жилища, места работы, материалы, свойства.
SEMANTIC_EXTRA: tuple[str, ...] = (
    # еда животных и людей
    "meat", "bone", "rice", "milk", "hay", "grass", "corn", "potato", "leaf",
    "seed", "insect", "carrot", "cheese", "honey", "zebra", "fruit", "banana",
    "egg", "fly", "plant", "sugar", "flower", "nectar", "bread", "water",
    # жилища и ландшафт
    "house", "stable", "farm", "lake", "field", "forest", "savanna", "desert",
    "tree", "ocean", "soil", "hive", "web", "mountain", "garden", "nest",
    "den", "cage", "barn", "zoo", "sky", "sun", "moon", "star", "sea", "river",
    # места работы
    "hospital", "school", "kitchen", "plane", "car", "court", "church",
    "restaurant", "theater", "studio", "bakery", "university", "prison",
    "factory", "office", "army", "laboratory", "library", "shop", "bank",
    # материалы
    "wood", "steel", "gold", "glass", "cloth", "silk", "wool", "clay",
    "rubber", "leather", "paper", "stone", "metal", "silver", "iron", "brick",
    "cotton", "plastic",
    # глаголы и служебные слова фактов
    "eat", "live", "work", "make", "wear", "drive", "grow", "fly", "in", "of",
    "near", "under", "on", "with", "from",
    # предметы, у которых есть материал
    "table", "knife", "coin", "window", "shirt", "dress", "sweater", "bottle",
    "cup", "wheel", "bag", "book", "roof", "bridge", "spoon", "ring", "floor",
    "throne", "crown", "palace", "priest", "scientist", "guard", "worker",
    "boss", "student", "painter", "baker", "farmer", "pilot", "driver",
    "nurse", "lawyer", "judge", "chef", "teacher", "doctor", "soldier",
)

#: Полный курируемый список; дубликаты убираются при сборке словаря.
CURATED: tuple[str, ...] = (
    ROYAL + CAPITALS + NUMBERS + ANIMALS + SEMANTIC_EXTRA
)

#: Суффиксы, по которым отсекаются морфологические варианты уже взятых слов:
#: «dogs», «walking», «walked», «quickly», «faster», «fastest». Без этого
#: частотное заполнение набивает лексикон формами одних и тех же слов, и поиск
#: становится легче, чем должен быть.
_MORPH_SUFFIXES: tuple[tuple[str, int], ...] = (
    ("s", 1), ("es", 2), ("ing", 3), ("ed", 2), ("ly", 2), ("er", 2), ("est", 3),
)


# ---------------------------------------------------------------------------
#  Загрузка GloVe
# ---------------------------------------------------------------------------
def glove_paths(dim: int) -> tuple[Path, Path, Path]:
    """``(gz, npy, words)`` для размерности ``dim``."""
    base = DATA_DIR / f"glove-wiki-gigaword-{dim}"
    return base.with_suffix(".gz"), DATA_DIR / f"glove{dim}.npy", DATA_DIR / f"words{dim}.txt"


def download_glove(dim: int, verbose: bool = True) -> Path:
    """Скачать архив GloVe, если его нет. Возвращает путь к ``.gz``."""
    gz, _, _ = glove_paths(dim)
    if gz.exists() and gz.stat().st_size > 1_000_000:
        return gz
    gz.parent.mkdir(parents=True, exist_ok=True)
    url = GLOVE_URLS[dim]
    if verbose:
        print(f"  качаю {url}")
    t0 = time.perf_counter()
    urllib.request.urlretrieve(url, gz)
    if verbose:
        print(f"  готово: {gz.stat().st_size / 1e6:.0f} МБ за "
              f"{time.perf_counter() - t0:.0f} c")
    return gz


def read_glove_gz(path: str | Path, dim: int) -> tuple[list[str], np.ndarray]:
    """Разобрать word2vec-текст GloVe: первая строка — ``N D``, дальше слова.

    Файл читается кусками по 8192 строки: ``np.fromstring`` на всём тексте сразу
    потребовал бы гигабайт на строку, а построчный разбор 400 тысяч строк — это
    минуты. Кусок — компромисс: разбор идёт на C, память ограничена.
    """
    path = Path(path)
    words: list[str] = []
    chunks: list[np.ndarray] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        header = f.readline().split()
        n_declared, d_declared = int(header[0]), int(header[1])
        if d_declared != dim:
            raise ValueError(f"в файле {d_declared} компонент, ожидалось {dim}")
        buf: list[str] = []
        for line in f:
            sp = line.find(" ")
            if sp < 0:
                continue
            words.append(line[:sp])
            buf.append(line[sp + 1:])
            if len(buf) >= 8192:
                chunks.append(np.fromstring("".join(buf), dtype=np.float32, sep=" "))
                buf.clear()
        if buf:
            chunks.append(np.fromstring("".join(buf), dtype=np.float32, sep=" "))
    mat = np.concatenate(chunks)
    if mat.size != n_declared * dim:
        raise ValueError(
            f"разобрано {mat.size // dim} строк, в заголовке {n_declared}"
        )
    return words, mat.reshape(n_declared, dim)


def load_glove(
    dim: int = DEFAULT_DIM,
    download: bool = True,
    verbose: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Словарь и матрица GloVe размерности ``dim`` (кэш в ``data/glove``)."""
    gz, npy, words_path = glove_paths(dim)
    if npy.exists() and words_path.exists():
        mat = np.load(npy)
        words = words_path.read_text(encoding="utf-8").split("\n")
        return words, mat
    if not gz.exists():
        if not download:
            raise FileNotFoundError(
                f"нет {gz}; запустите с --download или скачайте {GLOVE_URLS[dim]}"
            )
        download_glove(dim, verbose=verbose)
    t0 = time.perf_counter()
    words, mat = read_glove_gz(gz, dim)
    np.save(npy, mat)
    words_path.write_text("\n".join(words), encoding="utf-8")
    if verbose:
        print(f"  разобрано {len(words)} слов × {dim} за "
              f"{time.perf_counter() - t0:.0f} c")
    return words, mat


# ---------------------------------------------------------------------------
#  Словарь семантического пространства
# ---------------------------------------------------------------------------
def _is_morph_variant(word: str, known: set[str]) -> bool:
    """Морфологический вариант уже взятого слова? («dogs», «walked», «faster»)."""
    for suffix, cut in _MORPH_SUFFIXES:
        if word.endswith(suffix):
            stem = word[:-cut]
            if stem and (stem in known or stem + "e" in known):
                return True
    return (word + "s") in known or (word + "e") in known


def build_vocabulary(
    dim: int = DEFAULT_DIM,
    n_words: int = DEFAULT_VOCAB,
    verbose: bool = False,
) -> tuple[str, ...]:
    """Собрать словарь: 500 слов этапа 6, курируемый набор, частотное заполнение.

    Инвариант, на который опирается весь проект: ``vocab[:500] == WORDS``.
    Индексы слов этапа 6 не должны сдвинуться — иначе таблица этапа 6 и C++
    перестанут соответствовать друг другу.
    """
    glove_words, _ = load_glove(dim, verbose=verbose)
    index = {w: i for i, w in enumerate(glove_words)}
    missing_core = [w for w in WORDS if w not in index]
    if missing_core:
        raise ValueError(f"в GloVe-{dim} нет слов этапа 6: {missing_core}")

    out: list[str] = []
    known: set[str] = set()

    def add(word: str) -> None:
        if word in known or len(out) >= n_words:
            return
        if word not in index:
            raise ValueError(f"курируемого слова {word!r} нет в GloVe-{dim}")
        out.append(word)
        known.add(word)

    for w in WORDS:
        add(w)
    missing_curated: list[str] = []
    for w in CURATED:
        if w in known:
            continue
        if w not in index:
            missing_curated.append(w)
            continue
        add(w)
    if missing_curated:
        raise ValueError(
            f"курируемых слов нет в GloVe-{dim}: {sorted(set(missing_curated))}"
        )

    for w in glove_words:                      # частотный порядок файла
        if len(out) >= n_words:
            break
        if len(w) < 3 or not w.isalpha() or not w.islower():
            continue
        if w in known or _is_morph_variant(w, known):
            continue
        add(w)

    if len(out) != n_words:
        raise ValueError(f"словарь получился на {len(out)} слов, нужно {n_words}")
    if tuple(out[: len(WORDS)]) != WORDS:
        raise AssertionError("индексы слов этапа 6 сдвинулись")
    return tuple(out)


# ---------------------------------------------------------------------------
#  Проекция под VSA
# ---------------------------------------------------------------------------
def project_matrix(width: int, dim: int, salt: int = DEFAULT_SALT) -> np.ndarray:
    """Матрица проекции ``[dim, width]`` из ``±1/√width``.

    Это поворот на случайные знаки (аналог матрицы Адамара со случайной
    перестановкой), а не плотная случайная матрица: умножить на знак — значит
    сложить/вычесть, никакой арифметики с плавающей точкой в ядре. Масштаб
    ``1/√width`` делает проекцию почти изометрией.
    """
    j = np.arange(width, dtype=np.int64)
    k = np.arange(dim, dtype=np.int64)
    signs = hashed_sign(k[:, None], j[None, :], salt).astype(np.float32)
    return signs / np.float32(np.sqrt(width))


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Нормировать строки на единицу (нулевые строки остаются нулевыми)."""
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, np.float32(1e-12))


def shuffle_perm(n: int, salt: int = DEFAULT_SALT) -> np.ndarray:
    """Детерминированная перестановка ``0..n-1`` — для абляции ``shuf``.

    Линейная: ``perm[i] = (a·i + b) mod n``, где ``a`` нечётно и не делится на
    простые множители ``n`` (для 2000 это «не делится на 5»). Обратима,
    равномерна, без случайных чисел — значит, воспроизводима и не зависит от
    версии numpy.
    """
    a = 2 * int(salt % max(1, n // 2)) + 1
    while math.gcd(a, n) != 1:
        a += 2
    b = int((salt >> 8) % n)
    return (a * np.arange(n, dtype=np.int64) + b) % n


def center_and_drop_pcs(x: np.ndarray, drop_pcs: int = 0) -> np.ndarray:
    """Убрать среднее и несколько главных компонент.

    Среднее GloVe — это общее направление «частого слова»: если его не убрать,
    все косинусы смещены вверх. Главные компоненты (1-3) кодируют частоту и
    часть речи; для аналогий их вычитание помогает, для «сырой» геометрии —
    почти нет. Оставлено параметром, чтобы это можно было измерить, а не
    утверждать.
    """
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    if drop_pcs <= 0:
        return x
    # Экономный SVD: нужны только правые сингулярные векторы старших компонент.
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    basis = vt[:drop_pcs]
    return x - (x @ basis.T) @ basis


@dataclass(frozen=True, eq=False)
class SemanticSpace:
    """Кодбук этапа 7: семантические векторы слов + роли.

    Раскладка ровно как у ``Lexicon`` этапа 6, поэтому весь остальной код
    (граф, обучение, экспорт) не знает, откуда взялись векторы:

    * строка ``0`` — нейтральный элемент;
    * ``1..n_words`` — слова;
    * дальше — роли в порядке ``ROLES_SEM``.
    """

    dim: int
    width: int
    quantize: str
    n_words: int
    drop_pcs: int
    salt: int
    vocab: tuple[str, ...]
    matrix: np.ndarray          # [n_words + 1 + n_roles, width], float32
    retention: dict[str, float]
    variant: str = "none"       # "none" | "shuf" | "rand" — абляции

    # ------------------------------------------------------------------
    @property
    def kind(self) -> str:
        """Строка-идентификатор кодбука: попадает в JSON графа."""
        base = f"glove{self.dim}-{self.quantize}"
        return base if self.variant == "none" else f"{base}-{self.variant}"

    @property
    def n_roles(self) -> int:
        return len(ROLES_SEM)

    def role_names(self) -> tuple[str, ...]:
        """Имена ролей в том порядке, в каком они лежат в матрице."""
        return ROLES_SEM

    @property
    def n_vectors(self) -> int:
        return self.n_words + 1 + self.n_roles

    # ------------------------------------------------------------------
    def vector(self, idx: int) -> np.ndarray:
        return self.matrix[int(idx)]

    def neutral(self) -> np.ndarray:
        return self.matrix[0]

    def words(self) -> np.ndarray:
        """Векторы слов ``[n_words, width]`` — по ним идёт поиск ответа."""
        return self.matrix[1:self.n_words + 1]

    def word(self, i: int) -> str:
        return self.vocab[int(i)]

    def word_id(self, w: str) -> int:
        return self.vocab.index(w)

    def role(self, name: str) -> np.ndarray:
        return self.matrix[self.n_words + 1 + ROLE_INDEX_SEM[name]]

    # ------------------------------------------------------------------
    def cosine(self, a: int | str, b: int | str) -> float:
        i = self.word_id(a) if isinstance(a, str) else int(a)
        j = self.word_id(b) if isinstance(b, str) else int(b)
        va, vb = self.matrix[1 + i], self.matrix[1 + j]
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        return float(va @ vb) / max(na * nb, 1e-12)

    def neighbours(self, word: str | int, k: int = 8) -> list[tuple[str, float]]:
        """Ближайшие слова по косинусу — проверка, что смысл на месте.

        Косинус, а не скалярное произведение: строки кодбука имеют длину
        √width (масштаб этапа 6), поэтому сырое произведение отличалось бы от
        косинуса в 512 раз — число верное, но читать его невозможно.
        """
        i = self.word_id(word) if isinstance(word, str) else int(word)
        w = self.words()
        norm = np.linalg.norm(w, axis=1).astype(np.float64)
        cos = (w.astype(np.float64) @ w[i].astype(np.float64)) / np.maximum(
            norm * norm[i], 1e-12
        )
        cos[i] = -2.0
        order = np.argsort(-cos)[:k]
        return [(self.vocab[int(j)], float(cos[j])) for j in order]

    def describe(self) -> str:
        r = self.retention
        tail = ""
        if self.variant == "shuf":
            tail = " [абляция: векторы перемешаны между словами]"
        elif self.variant == "rand":
            tail = " [абляция: случайные ±1 вместо GloVe]"
        return (
            f"GloVe-{self.dim} -> {self.quantize} → {self.width} компонент, "
            f"слов {self.n_words}, ролей {self.n_roles}; "
            f"сохранение геометрии: corr(cos)={r.get('corr', 0):.4f}, "
            f"NN@1={100 * r.get('nn', 0):.1f}%{tail}"
        )

    # ------------------------------------------------------------------
    def save(self, path: str | Path | None = None) -> tuple[Path, Path]:
        """Сохранить кодбук: сырые ``float32`` + JSON-описание рядом.

        Бинарный файл — это то, что читает C++: 2000×512 чисел. JSON рядом
        хранит слова, параметры проекции и контрольные суммы, чтобы кодбук
        нельзя было «незаметно» подменить.
        """
        if path is None:
            path = SPACE_DIR / f"{self.kind}-w{self.width}.f32"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = np.ascontiguousarray(self.matrix, dtype=np.float32)
        path.write_bytes(data.tobytes())
        meta = {
            "format": "diffgraph-vsa",
            "version": 1,
            "kind": self.kind,
            "dim": self.dim,
            "width": self.width,
            "quantize": self.quantize,
            "variant": self.variant,
            "n_words": self.n_words,
            "drop_pcs": self.drop_pcs,
            "salt": self.salt,
            "n_roles": self.n_roles,
            "roles": list(ROLES_SEM),
            "bytes": int(data.nbytes),
            "checksum_x": float(np.sum(data, dtype=np.float64)),
            "checksum_abs": float(np.sum(np.abs(data), dtype=np.float64)),
            "retention": dict(self.retention),
            "words": list(self.vocab),
        }
        meta_path = path.with_suffix(".json")
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return path, meta_path

    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        dim: int = DEFAULT_DIM,
        width: int = 512,
        quantize: str = "dense",
        n_words: int = DEFAULT_VOCAB,
        drop_pcs: int = DEFAULT_DROP_PCS,
        salt: int = DEFAULT_SALT,
        variant: str = "none",
        verbose: bool = False,
    ) -> "SemanticSpace":
        """Построить кодбук с нуля из GloVe (медленно: SVD + 400k строк)."""
        if quantize not in QUANTIZE:
            raise ValueError(f"неизвестное квантование: {quantize!r}")
        if variant not in VARIANTS:
            raise ValueError(f"неизвестная абляция: {variant!r}")
        if width < 4 or (width & (width - 1)):
            raise ValueError(f"ширина должна быть степенью двойки, получено {width}")
        vocab = build_vocabulary(dim=dim, n_words=n_words, verbose=verbose)
        glove_words, glove_mat = load_glove(dim, verbose=verbose)
        index = {w: i for i, w in enumerate(glove_words)}
        raw = glove_mat[[index[w] for w in vocab]]
        raw_cos = _cosine_matrix(center_and_drop_pcs(raw, 0))

        x = center_and_drop_pcs(raw, drop_pcs)
        pre_cos = _cosine_matrix(x)
        proj = x @ project_matrix(width, dim, salt)
        if quantize == "bipolar":
            # Знак — это уже готовый ±1-вектор: длина у всех одна, поэтому
            # нормировка на √width возвращает и косинус, и точную обратимость.
            vecs = np.where(proj >= 0.0, np.float32(1.0), np.float32(-1.0))
        else:
            vecs = proj
        vecs = unit_rows(vecs)
        if variant == "shuf":
            # Абляция «смысл не нужен»: те же самые векторы, но приписанные
            # другим словам. Кодбук остаётся ровно таким же по статистике
            # (попарные косинусы те же), и только связь «слово ↔ вектор»
            # рвётся. Если граф решает задачу и так — он не пользовался смыслом.
            vecs = vecs[shuffle_perm(n_words, salt)]
        elif variant == "rand":
            # Абляция «этап 6»: случайные ±1 вместо GloVe. Та же ширина, та же
            # нормировка, никакой семантики.
            jj = np.arange(width, dtype=np.int64)
            vecs = hashed_sign(
                np.arange(n_words, dtype=np.int64)[:, None], jj[None, :],
                salt ^ 0x5BD1E995,
            ).astype(np.float32) / np.float32(np.sqrt(width))

        # ---- масштаб ----------------------------------------------------
        # Слова нормированы на единицу — это удобно для косинуса, но плохо для
        # смешивания каналов: ``BIND`` двух единичных векторов даёт вектор
        # длины 1/√width (поэлементное произведение «сжимает»), а роли и
        # нейтральный элемент остаются длины 1. Тогда факт (сумма трёх
        # связываний) оказывается в 13 раз короче любого канала, мягкая смесь
        # каналов в начале обучения — это почти чистый шум роли, и потеря
        # намертво встаёт в ``log(2000)`` с нулевым градиентом.
        #
        # Поэтому приводим кодбук к тому же масштабу, что на этапе 6: слова и
        # роли длины √width, нейтральный — ровно единицы. Для ``bipolar`` это
        # буквально кодбук этапа 6 (компоненты ±1), для ``dense`` — те же
        # направления, умноженные на √width. Косинусы и точность от этого не
        # меняются (все операции однородны), а обусловленность — меняется.
        scale = np.float32(np.sqrt(width))
        mat = np.zeros((n_words + 1 + len(ROLES_SEM), width), dtype=np.float32)
        mat[0] = 1.0                                  # BIND(x, 1) = x
        mat[1:n_words + 1] = vecs * scale
        role_salt = 0x2F1B3C5D
        j = np.arange(width, dtype=np.int64)
        for name, which in ROLE_INDEX_SEM.items():
            signs = hashed_sign(np.int64(which) + 1, j, role_salt)
            mat[n_words + 1 + which] = signs.astype(np.float32)
        space = cls(
            dim=dim, width=width, quantize=quantize, n_words=n_words,
            drop_pcs=drop_pcs, salt=salt, vocab=vocab, matrix=mat,
            retention={}, variant=variant,
        )
        retention = retention_report(space, raw_cos, jl_cos=pre_cos)
        return cls(
            dim=dim, width=width, quantize=quantize, n_words=n_words,
            drop_pcs=drop_pcs, salt=salt, vocab=vocab, matrix=mat,
            retention=retention, variant=variant,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SemanticSpace":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        mat = np.frombuffer(path.read_bytes(), dtype=np.float32)
        width = int(meta["width"])
        mat = mat.reshape(-1, width).copy()
        return cls(
            dim=int(meta["dim"]), width=width, quantize=str(meta["quantize"]),
            n_words=int(meta["n_words"]), drop_pcs=int(meta["drop_pcs"]),
            salt=int(meta["salt"]), vocab=tuple(meta["words"]), matrix=mat,
            retention=dict(meta.get("retention", {})),
            variant=str(meta.get("variant", "none")),
        )


# ---------------------------------------------------------------------------
#  Метрики сохранения смысла
# ---------------------------------------------------------------------------
def _cosine_matrix(x: np.ndarray) -> np.ndarray:
    u = unit_rows(x)
    return u @ u.T


def retention_report(
    space: SemanticSpace,
    raw_cos: np.ndarray,
    sample: int = 400,
    jl_cos: np.ndarray | None = None,
) -> dict[str, float]:
    """Насколько проекция сохранила геометрию GloVe — числом, а не на слово.

    * ``corr`` — корреляция попарных косинусов «до/после» по случайной выборке
      пар (полная матрица 2000² считается, но корреляция по 400² парам
      достаточна и быстро пересчитывается);
    * ``nn`` — доля слов, у которых ближайший сосед остался тем же;
    * ``corr_jl``/``nn_jl`` — то же, но эталоном служит геометрия **после**
      центрирования и вычитания главных компонент. Это честное разделение
      двух шагов: вычитание PCs геометрию меняет намеренно (и сильно), а
      проекция Джонсона-Линденштраусса обязана её сохранить. Одно число на
      оба шага скрывало бы, какой из них что сделал.
    """
    n = space.n_words
    proj_cos = _cosine_matrix(space.words())
    rng = np.random.default_rng(12345)
    m = min(sample, n)
    pick = rng.choice(n, size=m, replace=False)
    sub_raw = raw_cos[np.ix_(pick, pick)]
    sub_proj = proj_cos[np.ix_(pick, pick)]
    iu = np.triu_indices(m, 1)
    corr = float(np.corrcoef(sub_raw[iu], sub_proj[iu])[0, 1]) if m > 2 else 0.0

    raw_nn = raw_cos.copy()
    np.fill_diagonal(raw_nn, -2.0)
    proj_nn = proj_cos.copy()
    np.fill_diagonal(proj_nn, -2.0)
    nn = float((raw_nn.argmax(axis=1) == proj_nn.argmax(axis=1)).mean())

    # Средний косинус у ближайшего соседа: сразу видно, «плотное» ли пространство.
    top = np.sort(proj_nn, axis=1)[:, -1]
    out = {
        "corr": corr,
        "nn": nn,
        "mean_top_cos": float(top.mean()),
        "mean_cos": float(sub_proj[iu].mean()),
    }

    if jl_cos is not None:
        sub_jl = jl_cos[np.ix_(pick, pick)]
        out["corr_jl"] = (
            float(np.corrcoef(sub_jl[iu], sub_proj[iu])[0, 1]) if m > 2 else 0.0
        )
        jl_nn = jl_cos.copy()
        np.fill_diagonal(jl_nn, -2.0)
        out["nn_jl"] = float((jl_nn.argmax(axis=1) == proj_nn.argmax(axis=1)).mean())
    return out


# ---------------------------------------------------------------------------
#  Кэш кодбуков
# ---------------------------------------------------------------------------
_SPACE_CACHE: dict[tuple[str, int], SemanticSpace] = {}


def space_path(kind: str, width: int) -> Path:
    return SPACE_DIR / f"{kind}-w{width}.f32"


def get_semantic_space(kind: str = "glove100-dense", width: int = 512) -> SemanticSpace:
    """Кодбук по строке-идентификатору (``glove100-dense``), с кэшем на диск и в память.

    Кэш в памяти обязателен: кодбук — это 4 МБ, а ``task.lexicon`` запрашивается
    на каждой строке таблицы.
    """
    key = (kind, width)
    if key in _SPACE_CACHE:
        return _SPACE_CACHE[key]
    path = space_path(kind, width)
    if not path.exists():
        if not kind.startswith("glove"):
            raise ValueError(f"неизвестный кодбук: {kind!r}")
        parts = kind[len("glove"):].split("-")
        dim_text = parts[0]
        quantize = parts[1] if len(parts) > 1 and parts[1] else "dense"
        variant = parts[2] if len(parts) > 2 and parts[2] else "none"
        space = SemanticSpace.build(
            dim=int(dim_text), width=width, quantize=quantize, variant=variant
        )
        space.save(path)
    else:
        space = SemanticSpace.load(path)
        # Файл мог быть собран с другими умолчаниями (число выброшенных
        # компонент, соль) — тогда его надо пересобрать, иначе молча получим
        # геометрию не того этапа. Проверяем ровно то, что влияет на проекцию.
        if (space.drop_pcs, space.salt) != (DEFAULT_DROP_PCS, DEFAULT_SALT):
            space = SemanticSpace.build(
                dim=space.dim, width=width, quantize=space.quantize,
                n_words=space.n_words, drop_pcs=DEFAULT_DROP_PCS,
                salt=DEFAULT_SALT, variant=space.variant,
            )
            space.save(path)
    _SPACE_CACHE[key] = space
    return space


def clear_cache() -> None:
    _SPACE_CACHE.clear()


__all__ = [
    "ANIMALS",
    "CAPITALS",
    "CURATED",
    "DEFAULT_DIM",
    "DEFAULT_DROP_PCS",
    "DEFAULT_SALT",
    "DEFAULT_VOCAB",
    "GLOVE_URLS",
    "NUMBERS",
    "QUANTIZE",
    "ROLES_SEM",
    "ROYAL",
    "SEMANTIC_EXTRA",
    "SPACE_DIR",
    "SemanticSpace",
    "VARIANTS",
    "build_vocabulary",
    "center_and_drop_pcs",
    "download_glove",
    "get_semantic_space",
    "load_glove",
    "project_matrix",
    "read_glove_gz",
    "retention_report",
    "shuffle_perm",
    "space_path",
    "unit_rows",
]
