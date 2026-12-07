"""Stage 7: GloVe embeddings projected into a VSA-compatible codebook.

Rows are centered GloVe vectors times a fixed ``+/-1/sqrt(width)`` JL matrix,
then L2-normalised; width (512) is independent of the embedding dim (100/300).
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

#: Derived from this file, not cwd: C++ looks here.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: Raw GloVe dumps (not in git: 66-376 MB).
DATA_DIR = PROJECT_ROOT / "data" / "glove"

#: Built codebooks: artifacts read by C++.
SPACE_DIR = PROJECT_ROOT / "results" / "semantic"

#: Same files gensim.downloader fetches.
GLOVE_URLS: dict[int, str] = {
    d: ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
        f"glove-wiki-gigaword-{d}/glove-wiki-gigaword-{d}.gz")
    for d in (50, 100, 300)
}

#: 300 = best analogies; 100 = faster, 200 MB lighter.
DEFAULT_DIM = 100

DEFAULT_VOCAB = 2000

#: Measured: drop 0 -> corr .957, NN@1 80.5%, analogies 88.9%; drop 3 -> corr
#: .716, NN@1 70.8%, analogies 90.7%. The analogy gain is one tuple of 54, so
#: nothing is dropped by default; the knob stays for ``--drop-pcs`` ablations.
DEFAULT_DROP_PCS = 0

#: Fixed so Python and C++ (via the metadata file) agree.
DEFAULT_SALT = 0x51ED2701

QUANTIZE: tuple[str, ...] = ("dense", "bipolar")

#: Ablations: ``shuf`` = same vectors on other words (only the link breaks),
#: ``rand`` = random +/-1. Equal scores mean the graph ignored meaning.
VARIANTS: tuple[str, ...] = ("none", "shuf", "rand")

#: First six roles match stage 6; ``gt``/``lt`` drive transitivity.
ROLES_SEM: tuple[str, ...] = (
    "subj", "verb", "obj", "clause_a", "clause_b", "decoy", "gt", "lt",
)

ROLE_INDEX_SEM: dict[str, int] = {name: i for i, name in enumerate(ROLES_SEM)}


#: Words the tasks need. The 500 stage 6 words must stay first (their indices
#: are load-bearing); frequency fill supplies the rest.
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

#: Fact vocabulary: food, habitats, workplaces, materials.
SEMANTIC_EXTRA: tuple[str, ...] = (
    # animal and human food
    "meat", "bone", "rice", "milk", "hay", "grass", "corn", "potato", "leaf",
    "seed", "insect", "carrot", "cheese", "honey", "zebra", "fruit", "banana",
    "egg", "fly", "plant", "sugar", "flower", "nectar", "bread", "water",
    # habitats and landscape
    "house", "stable", "farm", "lake", "field", "forest", "savanna", "desert",
    "tree", "ocean", "soil", "hive", "web", "mountain", "garden", "nest",
    "den", "cage", "barn", "zoo", "sky", "sun", "moon", "star", "sea", "river",
    # workplaces
    "hospital", "school", "kitchen", "plane", "car", "court", "church",
    "restaurant", "theater", "studio", "bakery", "university", "prison",
    "factory", "office", "army", "laboratory", "library", "shop", "bank",
    # materials
    "wood", "steel", "gold", "glass", "cloth", "silk", "wool", "clay",
    "rubber", "leather", "paper", "stone", "metal", "silver", "iron", "brick",
    "cotton", "plastic",
    # verbs and function words used by the facts
    "eat", "live", "work", "make", "wear", "drive", "grow", "fly", "in", "of",
    "near", "under", "on", "with", "from",
    # objects that have a material
    "table", "knife", "coin", "window", "shirt", "dress", "sweater", "bottle",
    "cup", "wheel", "bag", "book", "roof", "bridge", "spoon", "ring", "floor",
    "throne", "crown", "palace", "priest", "scientist", "guard", "worker",
    "boss", "student", "painter", "baker", "farmer", "pilot", "driver",
    "nurse", "lawyer", "judge", "chef", "teacher", "doctor", "soldier",
)

#: Full curated list; duplicates drop out when the vocabulary is built.
CURATED: tuple[str, ...] = (
    ROYAL + CAPITALS + NUMBERS + ANIMALS + SEMANTIC_EXTRA
)

#: Suffixes for rejecting morphological variants of words already taken;
#: otherwise frequency fill adds "dogs"/"walked" next to the base form.
_MORPH_SUFFIXES: tuple[tuple[str, int], ...] = (
    ("s", 1), ("es", 2), ("ing", 3), ("ed", 2), ("ly", 2), ("er", 2), ("est", 3),
)


def glove_paths(dim: int) -> tuple[Path, Path, Path]:
    """``(gz, npy, words)`` paths for embedding dim ``dim``."""
    base = DATA_DIR / f"glove-wiki-gigaword-{dim}"
    return base.with_suffix(".gz"), DATA_DIR / f"glove{dim}.npy", DATA_DIR / f"words{dim}.txt"


def download_glove(dim: int, verbose: bool = True) -> Path:
    """Download the GloVe archive if missing; returns the ``.gz`` path."""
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
    """Parse GloVe word2vec text: ``N D`` header, then one word per line.

    Chunked so C parses the numbers with bounded memory; a per-line Python loop
    over 400k lines takes minutes.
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
    """GloVe vocabulary and matrix for ``dim`` (cached in ``data/glove``)."""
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


def _is_morph_variant(word: str, known: set[str]) -> bool:
    """Morphological variant of an already-taken word ("dogs", "walked")?"""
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
    """500 stage 6 words, curated list, then frequency fill.

    Invariant: ``vocab[:500] == WORDS``, or the stage 6 table and C++ desync.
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

    for w in glove_words:                      # file order is frequency order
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


def project_matrix(width: int, dim: int, salt: int = DEFAULT_SALT) -> np.ndarray:
    """Projection matrix ``[dim, width]`` of ``+/-1/sqrt(width)`` entries.

    Random signs, not dense noise: in the kernel a sign is just add/subtract, and
    the scale keeps the projection near-isometric.
    """
    j = np.arange(width, dtype=np.int64)
    k = np.arange(dim, dtype=np.int64)
    signs = hashed_sign(k[:, None], j[None, :], salt).astype(np.float32)
    return signs / np.float32(np.sqrt(width))


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Scale rows to unit length (zero rows stay zero)."""
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, np.float32(1e-12))


def shuffle_perm(n: int, salt: int = DEFAULT_SALT) -> np.ndarray:
    """Deterministic permutation of ``0..n-1`` for the ``shuf`` ablation.

    Affine ``perm[i] = (a*i + b) mod n`` with ``a`` odd and coprime to ``n``: no
    RNG, so it is stable across numpy versions.
    """
    a = 2 * int(salt % max(1, n // 2)) + 1
    while math.gcd(a, n) != 1:
        a += 2
    b = int((salt >> 8) % n)
    return (a * np.arange(n, dtype=np.int64) + b) % n


def center_and_drop_pcs(x: np.ndarray, drop_pcs: int = 0) -> np.ndarray:
    """Subtract the mean and optionally the top principal components.

    The mean is a shared "frequent word" direction that inflates every cosine;
    PCs 1-3 encode frequency and POS. Dropping them is a measured knob.
    """
    x = np.asarray(x, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    if drop_pcs <= 0:
        return x
    # Only the right singular vectors of the top components are needed.
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    basis = vt[:drop_pcs]
    return x - (x @ basis.T) @ basis


@dataclass(frozen=True, eq=False)
class SemanticSpace:
    """Stage 7 codebook: word vectors plus roles.

    Layout matches the stage 6 ``Lexicon``: row 0 neutral, ``1..n_words`` words,
    then roles in ``ROLES_SEM`` order.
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
    variant: str = "none"       # "none" | "shuf" | "rand" (ablations)

    @property
    def kind(self) -> str:
        """Codebook identifier; ends up in the graph JSON."""
        base = f"glove{self.dim}-{self.quantize}"
        return base if self.variant == "none" else f"{base}-{self.variant}"

    @property
    def n_roles(self) -> int:
        return len(ROLES_SEM)

    def role_names(self) -> tuple[str, ...]:
        """Role names in matrix order."""
        return ROLES_SEM

    @property
    def n_vectors(self) -> int:
        return self.n_words + 1 + self.n_roles

    def vector(self, idx: int) -> np.ndarray:
        return self.matrix[int(idx)]

    def neutral(self) -> np.ndarray:
        return self.matrix[0]

    def words(self) -> np.ndarray:
        """Word vectors ``[n_words, width]``: the answer search space."""
        return self.matrix[1:self.n_words + 1]

    def word(self, i: int) -> str:
        return self.vocab[int(i)]

    def word_id(self, w: str) -> int:
        return self.vocab.index(w)

    def role(self, name: str) -> np.ndarray:
        return self.matrix[self.n_words + 1 + ROLE_INDEX_SEM[name]]

    def cosine(self, a: int | str, b: int | str) -> float:
        i = self.word_id(a) if isinstance(a, str) else int(a)
        j = self.word_id(b) if isinstance(b, str) else int(b)
        va, vb = self.matrix[1 + i], self.matrix[1 + j]
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        return float(va @ vb) / max(na * nb, 1e-12)

    def neighbours(self, word: str | int, k: int = 8) -> list[tuple[str, float]]:
        """Nearest words by cosine: did meaning survive the projection?

        Cosine, not dot product: rows have length sqrt(width), so raw products
        would be 512x larger - correct but unreadable.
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

    def save(self, path: str | Path | None = None) -> tuple[Path, Path]:
        """Save the codebook: raw ``float32`` matrix plus a JSON sidecar.

        C++ reads the binary; the JSON carries words, projection parameters and
        checksums so a swapped codebook cannot go unnoticed.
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
        """Build a codebook from scratch (slow: SVD + 400k lines)."""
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
            # Sign is already a +/-1 vector: unit normalisation then restores
            # both cosine and exact involution.
            vecs = np.where(proj >= 0.0, np.float32(1.0), np.float32(-1.0))
        else:
            vecs = proj
        vecs = unit_rows(vecs)
        if variant == "shuf":
            # Same vectors, other words: pairwise cosines unchanged, only the
            # word<->vector link is broken.
            vecs = vecs[shuffle_perm(n_words, salt)]
        elif variant == "rand":
            # Stage 6 ablation: random +/-1, same width, no semantics.
            jj = np.arange(width, dtype=np.int64)
            vecs = hashed_sign(
                np.arange(n_words, dtype=np.int64)[:, None], jj[None, :],
                salt ^ 0x5BD1E995,
            ).astype(np.float32) / np.float32(np.sqrt(width))

        # Rescale to the stage 6 convention: words and roles of length
        # sqrt(width), neutral exactly ones. Unit-length words would make BIND of
        # two vectors 1/sqrt(width) long, so a fact would be ~13x shorter than a
        # channel and the soft channel mix would start as pure role noise (loss
        # stuck at log(2000), zero gradient). Cosines are unaffected: every
        # operation here is homogeneous.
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


def _cosine_matrix(x: np.ndarray) -> np.ndarray:
    u = unit_rows(x)
    return u @ u.T


def retention_report(
    space: SemanticSpace,
    raw_cos: np.ndarray,
    sample: int = 400,
    jl_cos: np.ndarray | None = None,
) -> dict[str, float]:
    """How much GloVe geometry the projection kept, as numbers not claims.

    ``corr``/``nn``: pairwise-cosine correlation and share of unchanged nearest
    neighbours over a 400-word sample. ``corr_jl``/``nn_jl`` measure against the
    geometry after centering/PC removal, separating the deliberate PC loss from
    the JL step.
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

    # Mean cosine of the nearest neighbour: how dense the space is.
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


_SPACE_CACHE: dict[tuple[str, int], SemanticSpace] = {}


def space_path(kind: str, width: int) -> Path:
    return SPACE_DIR / f"{kind}-w{width}.f32"


def get_semantic_space(kind: str = "glove100-dense", width: int = 512) -> SemanticSpace:
    """Codebook by identifier (``glove100-dense``), cached on disk and in RAM.

    RAM caching matters: 4 MB per codebook, requested once per table row.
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
        # Rebuild if the file was built with other projection defaults
        # (drop_pcs, salt): silently mixing geometries would invalidate results.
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
