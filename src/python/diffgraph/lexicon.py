"""Lexicon: 500 English words and VSA pseudo-embeddings, plus role vectors.

Layout: 0 neutral, 1..500 words (400 nouns, 100 verbs), 501..506 roles.
Codebooks are ``hash`` (almost orthogonal) or ``hadamard`` (exact).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Vector width; the Hadamard codebook requires a power of two.
DEFAULT_WIDTH = 512

#: 400 nouns in topical groups: animals, food, kitchen, home, city, transport,
#: nature, body, clothing, tools, materials, paper, music, sport, work, abstract.
NOUNS: tuple[str, ...] = (
    "dog", "cat", "horse", "cow", "pig", "sheep", "goat", "chicken", "duck", "goose",
    "rabbit", "mouse", "rat", "fox", "wolf", "bear", "deer", "lion", "tiger", "elephant",
    "monkey", "snake", "frog", "fish", "bird", "whale", "shark", "ant", "bee", "spider",
    "eagle", "owl", "donkey", "camel", "turtle", "dolphin", "butterfly", "worm",
    "puppy", "kitten",
    "bread", "butter", "cheese", "milk", "meat", "egg", "rice", "soup", "salad", "fruit",
    "apple", "banana", "orange", "grape", "lemon", "potato", "tomato", "carrot",
    "onion", "pepper",
    "sugar", "salt", "honey", "cake", "cookie", "pie", "chocolate", "coffee", "tea",
    "juice",
    "water", "wine", "beer", "corn", "beans", "nuts", "berry", "mushroom", "garlic",
    "ginger",
    "plate", "bowl", "cup", "glass", "spoon", "fork", "knife", "bottle", "pot", "pan",
    "oven", "stove", "fridge", "table", "chair", "towel", "soap", "brush", "basket",
    "box",
    "house", "room", "door", "window", "wall", "floor", "roof", "garden", "yard",
    "fence",
    "bed", "pillow", "blanket", "lamp", "candle", "mirror", "shelf", "drawer",
    "closet", "curtain",
    "street", "road", "bridge", "park", "shop", "market", "bank", "school", "church",
    "hospital",
    "station", "airport", "harbor", "tower", "castle", "museum", "theater", "library",
    "office", "factory",
    "restaurant", "hotel", "cafe", "stadium", "prison", "farm", "garage", "tunnel",
    "square", "corner",
    "car", "bus", "train", "plane", "ship", "boat", "bicycle", "motorcycle", "taxi",
    "truck",
    "wheel", "ticket", "luggage", "map", "compass", "passport", "suitcase", "island",
    "valley", "hill",
    "river", "lake", "sea", "ocean", "mountain", "forest", "desert", "field", "meadow",
    "beach",
    "sky", "cloud", "rain", "snow", "wind", "storm", "thunder", "lightning", "fog",
    "ice",
    "fire", "stone", "sand", "rock", "soil", "mud", "dust", "leaf", "branch", "root",
    "tree", "flower", "grass", "seed", "bush", "moss", "vine", "thorn", "petal", "bark",
    "hand", "foot", "head", "eye", "ear", "nose", "mouth", "tooth", "tongue", "lip",
    "arm", "leg", "finger", "knee", "shoulder", "back", "chest", "neck", "skin", "hair",
    "heart", "brain", "blood", "bone", "muscle", "stomach", "lung", "liver", "kidney",
    "throat",
    "shirt", "dress", "coat", "jacket", "hat", "cap", "shoe", "boot", "sock",
    "glove",
    "scarf", "belt", "tie", "button", "pocket", "collar", "sleeve", "cloth", "silk",
    "wool",
    "hammer", "nail", "screw", "saw", "axe", "drill", "rope", "chain", "hook",
    "needle",
    "shovel", "ladder", "bucket", "broom", "mop", "sponge", "wire", "tape", "glue",
    "torch",
    "wood", "metal", "steel", "iron", "gold", "silver", "copper", "clay", "rubber",
    "plastic",
    "book", "page", "letter", "word", "name", "number", "picture", "photo", "card",
    "note",
    "pen", "pencil", "ink", "envelope", "stamp", "label", "sign", "title", "list",
    "diary",
    "song", "music", "drum", "guitar", "piano", "violin", "flute", "horn", "bell",
    "whistle",
    "ball", "game", "team", "player", "goal", "race", "match", "score", "prize",
    "medal",
    "coach", "referee", "fan", "net", "racket", "bat", "helmet", "track", "trophy",
    "arena",
    "job", "money", "price", "cost", "profit", "trade", "salary", "contract",
    "company", "chef",
    "boss", "worker", "farmer", "doctor", "nurse", "teacher", "student", "lawyer",
    "driver", "guard",
    "love", "fear", "hope", "dream", "idea", "story", "truth", "lie", "secret", "joke",
    "peace", "war", "law", "rule", "right", "wrong", "power", "choice", "chance",
    "danger",
    "time", "year", "day", "night", "morning", "evening", "week", "month", "season",
    "hour",
    "light", "dark", "color", "shape", "size", "weight", "length", "depth", "width",
    "height",
)

#: 100 verbs, disjoint from the nouns (checked by :func:`validate`).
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

WORDS: tuple[str, ...] = NOUNS + VERBS

N_NOUNS = len(NOUNS)
N_VERBS = len(VERBS)

N_WORDS = len(WORDS)

#: Neutral element (all ones); binding with it is the identity.
NEUTRAL_ID = 0

#: Role indices, allocated right after the words.
ROLE_SUBJ = N_WORDS + 1
ROLE_VERB = N_WORDS + 2
ROLE_OBJ = N_WORDS + 3
ROLE_CLAUSE_A = N_WORDS + 4
ROLE_CLAUSE_B = N_WORDS + 5
ROLE_DECOY = N_WORDS + 6

ROLES: dict[str, int] = {
    "subj": ROLE_SUBJ,
    "verb": ROLE_VERB,
    "obj": ROLE_OBJ,
    "clause_a": ROLE_CLAUSE_A,
    "clause_b": ROLE_CLAUSE_B,
    "decoy": ROLE_DECOY,
}

#: Vectors to build: words + roles + neutral.
N_VECTORS = ROLE_DECOY + 1

KINDS: tuple[str, ...] = ("hash", "hadamard")


#  Integer primitives: identical in Python and C++
#: Popcount table for 16-bit halves, built once.
_POP16 = np.asarray([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def _popcount(x: np.ndarray) -> np.ndarray:
    """Popcount of a 32-bit word via a 65536-entry table."""
    lo = _POP16[x & 0xFFFF]
    hi = _POP16[(x >> 16) & 0xFFFF]
    return (lo + hi).astype(np.uint8)


def hashed_sign(idx: np.ndarray, j: np.ndarray, salt: int = 0) -> np.ndarray:
    """Sign of component ``j`` of vector ``idx``: ``(-1)^popcount(idx*A + j*B + salt)``.

    Odd ``A``/``B`` make bit parity a fair coin; measured RMS cosine 0.0441
    matches 1/sqrt(512). Sums wrap at 32 bits like ``uint32_t`` in C++: same
    output as ``hashedSign``, no murmur finalizer needed.
    """
    x = (idx.astype(np.uint64) * np.uint64(0x9E3779B1)
         + j.astype(np.uint64) * np.uint64(0x85EBCA77)
         + np.uint64(salt)) & np.uint64(0xFFFFFFFF)
    parity = _popcount(x) & np.uint8(1)
    return np.where(parity == 0, np.float32(1.0), np.float32(-1.0))


def hadamard_row(idx: int, width: int) -> np.ndarray:
    """Hadamard row: ``h_i[j] = (-1)^popcount(i & j)``; exactly orthogonal."""
    j = np.arange(width, dtype=np.int64)
    parity = _popcount(np.uint64(idx) & j.astype(np.uint64)) & np.uint8(1)
    return np.where(parity == 0, np.float32(1.0), np.float32(-1.0))


@dataclass(frozen=True)
class Lexicon:
    """Codebook: one +1/-1 vector of length ``width`` per word and role."""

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
        """Matrix ``[N_VECTORS, width]``; row 0 is the all-ones neutral vector."""
        mat = np.empty((N_VECTORS, self.width), dtype=np.float32)
        mat[NEUTRAL_ID] = 1.0            # neutral: h_0 in every codebook
        ids = np.arange(1, N_VECTORS, dtype=np.int64)
        if self.kind == "hadamard":
            for i in ids:
                mat[int(i)] = hadamard_row(int(i), self.width)
        else:
            j = np.arange(self.width, dtype=np.int64)
            sign = hashed_sign(ids[:, None], j[None, :])
            mat[1:] = sign.astype(np.float32)
        return mat

    def vector(self, idx: int) -> np.ndarray:
        """Vector for index ``idx``: ``[width]`` of +1/-1."""
        return self._mat[int(idx)]

    def matrix(self) -> np.ndarray:
        return self._mat

    def words(self) -> np.ndarray:
        return self._mat[1 : N_WORDS + 1]

    def word(self, i: int) -> str:
        return WORDS[int(i)]

    def word_id(self, w: str) -> int:
        return _WORD_INDEX[w]

    def role(self, name: str) -> np.ndarray:
        """Role vector, e.g. ``r_subj``, ``r_verb``, ``r_clause_a``."""
        return self._mat[ROLES[name]]

    def neutral(self) -> np.ndarray:
        return self._mat[NEUTRAL_ID]

    def gram_stats(self) -> dict[str, float]:
        """Orthogonality over the word vectors (500x500); off-diagonal should be zero."""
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


_WORD_INDEX: dict[str, int] = {w: i for i, w in enumerate(WORDS)}


def validate() -> None:
    """Check sizes, duplicates and noun/verb overlap.

    A word in both lists would silently make the "500 words" claim false.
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
    """Reduce real embeddings to +1/-1 VSA vectors.

    Center, project with a deterministic +1/-1 matrix onto ``width`` dims (JL
    keeps pairwise cosines), then take the sign. Returns ``(vectors, report)``
    with cosine retention and collapsed pairs.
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
    # Zero after the sign is still a choice: map it to +1 so the result does not
    # depend on how numpy compares -0.0.

    # How many cosines survive: dense vs binary correlation.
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
    """Codebook by name; ``glove*`` kinds delegate to the semantic space.

    The graph, training and C++ export only use ``words()`` and ``role()``.
    """
    if kind.startswith("glove"):
        from .semantic import get_semantic_space

        return get_semantic_space(kind, width)
    return Lexicon(kind=kind, width=width)


if __name__ == "__main__":       # pragma: no cover - manual check
    validate()
    for kind in KINDS:
        lex = get_lexicon(kind)
        print(lex.describe())
    lex = get_lexicon("hash")
    print("слова:", ", ".join(lex.word(i) for i in range(8)), "…")
    print("роли:", {name: int(i) for name, i in ROLES.items()})
