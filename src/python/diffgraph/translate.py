"""Text-to-Concept: text -> MiniLM -> GloVe -> stage 7 codebook -> C++.

A closed-form ridge layer (384->100) maps MiniLM vectors into GloVe space, the
stage 7 JL projection makes codebook vectors, and C++ answers by cosine.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .minilm import DEFAULT_MODEL_DIR, MiniLMEncoder
from .semantic import (
    SemanticSpace,
    load_glove,
    project_matrix,
    space_path,
)
from .semtask import ANALOGY_CAPITAL, ANALOGY_ROYAL, fact_table

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRANSLATE_DIR = PROJECT_ROOT / "results" / "translate"
PROJECTION_NPZ = TRANSLATE_DIR / "minilm_to_glove100.npz"
PROJECTION_JSON = TRANSLATE_DIR / "minilm_to_glove100.json"
RELATION_NPZ = TRANSLATE_DIR / "relation_ops.npz"
RELATION_JSON = TRANSLATE_DIR / "relation_ops.json"
DEFAULT_CPP = PROJECT_ROOT / "src" / "cpp" / "graph_evolve.exe"
ANALOGY_GRAPH = PROJECT_ROOT / "results" / "graphs" / "analogy.json"

#: Stage 7 codebook that C++ reads.
DEFAULT_KIND = "glove100-dense"
DEFAULT_WIDTH = 512
GLOVE_DIM = 100

#: Ridge for the 384 -> 100 layer, tuned on the 54 stage 7 analogies:
#: 0.01 -> 75.9%, 0.1 -> 75.9%, 1.0 -> 64.8%.
PROJECTION_LAMBDA = 0.01

#: Ridge for relation operators. 100 is the compromise: exact pairs reconstruct
#: at cos ~0.99 without turning the operator into a lookup table, so unseen
#: subjects (kitten, puppy) still get sensible answers.
RELATION_LAMBDA = 100.0


def _row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (a * b).sum(axis=1) / np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12
    )


def load_codebook(kind: str = DEFAULT_KIND, width: int = DEFAULT_WIDTH) -> SemanticSpace:
    path = space_path(kind, width)
    if not path.exists():
        raise FileNotFoundError(
            f"missing codebook {path}; build stage 7 first "
            f"(python -m diffgraph.sem_cli build)"
        )
    return SemanticSpace.load(path)


def _normalise_codebook_rows(x: np.ndarray, width: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norm, np.float32(1e-12))) * np.float32(np.sqrt(width))


@dataclass
class LinearProjector:
    """Bias-free linear layer: ``glove = minilm @ W``.

    No bias on purpose: for ``A - B + C`` it would be added once and break
    codebook arithmetic (analogies need linearity, not an offset).
    """

    matrix: np.ndarray                 # [384, 100]
    glove_mean: np.ndarray             # [100]
    drop_basis: np.ndarray | None      # [drop_pcs, 100] or None
    meta: dict = field(default_factory=dict)

    @property
    def dim_in(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def dim_out(self) -> int:
        return int(self.matrix.shape[1])

    def to_glove(self, embeddings: np.ndarray) -> np.ndarray:
        emb = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        return emb @ self.matrix.astype(np.float32)

    def to_concept(self, gloves: np.ndarray, space: SemanticSpace) -> np.ndarray:
        """Centered GloVe-100 -> stage 7 codebook (512).

        The mean is not subtracted again: ``to_glove`` output is already centered.
        """
        x = np.atleast_2d(np.asarray(gloves, dtype=np.float32)).astype(np.float32)
        if self.drop_basis is not None and self.drop_basis.size:
            basis = self.drop_basis.astype(np.float32)
            x = x - (x @ basis.T) @ basis
        jl = project_matrix(space.width, space.dim, space.salt)
        return _normalise_codebook_rows(x @ jl, space.width)

    def project_words(self, words: Sequence[str], encoder: MiniLMEncoder,
                      space: SemanticSpace) -> np.ndarray:
        return self.to_concept(self.to_glove(encoder.encode(list(words))), space)

    @classmethod
    def fit(cls, encoder: MiniLMEncoder, space: SemanticSpace,
            lam: float = PROJECTION_LAMBDA, verbose: bool = False) -> "LinearProjector":
        """Fit on the codebook vocabulary by closed-form ridge.

        ``X`` = MiniLM vectors of the 2000 words, ``Y`` = the same words in
        centered GloVe; then applied to unseen words.
        """
        t0 = time.perf_counter()
        raw_words, raw_mat = load_glove(space.dim, verbose=verbose)
        index = {w: i for i, w in enumerate(raw_words)}
        missing = [w for w in space.vocab if w not in index]
        if missing:
            raise ValueError(f"GloVe is missing {len(missing)} codebook words: {missing[:5]}")

        vocab_rows = raw_mat[[index[w] for w in space.vocab]].astype(np.float64)
        glove_mean = vocab_rows.mean(axis=0).astype(np.float32)
        centered = vocab_rows - glove_mean.astype(np.float64)

        drop_basis: np.ndarray | None = None
        if space.drop_pcs > 0:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            drop_basis = vt[: space.drop_pcs].astype(np.float32)
            centered = centered - (centered @ drop_basis.T) @ drop_basis

        if verbose:
            print(f"  GloVe: {len(raw_words)} words, target: {space.n_words} codebook words")
        x = encoder.encode(list(space.vocab)).astype(np.float64)
        y = centered
        gram = x.T @ x + lam * np.eye(x.shape[1], dtype=np.float64)
        matrix = np.linalg.solve(gram, x.T @ y).astype(np.float32)

        pred = x @ matrix.astype(np.float64)
        recon = float(_row_cosine(pred, y).mean())

        projector = cls(matrix=matrix, glove_mean=glove_mean,
                        drop_basis=drop_basis, meta={})
        analogy = evaluate_analogies(projector, encoder, space, verbose=False)

        meta = {
            "format": "diffgraph-text2concept",
            "version": 1,
            "source": "all-MiniLM-L6-v2",
            "model_dir": str(DEFAULT_MODEL_DIR.relative_to(PROJECT_ROOT)),
            "encoder_backend": encoder.backend,
            "dim_in": int(x.shape[1]),
            "dim_out": int(y.shape[1]),
            "n_words": int(space.n_words),
            "lambda": float(lam),
            "glove_mean_norm": float(np.linalg.norm(glove_mean)),
            "drop_pcs": int(space.drop_pcs),
            "reconstruction_cos": recon,
            "analogy_accuracy": float(analogy["accuracy"]),
            "analogy_rows": int(analogy["rows"]),
            "fit_seconds": float(time.perf_counter() - t0),
            "stage7_codebook": space.kind,
            "stage7_width": space.width,
        }
        projector.meta = meta
        if verbose:
            print(f"  build mode: {recon:.4f} mean cosine, "
                  f"analogies {analogy['accuracy'] * 100:.2f}%")
        return projector

    def save(self, npz_path: Path = PROJECTION_NPZ,
             json_path: Path = PROJECTION_JSON) -> tuple[Path, Path]:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "matrix": self.matrix.astype(np.float32),
            "glove_mean": self.glove_mean.astype(np.float32),
        }
        if self.drop_basis is not None:
            arrays["drop_basis"] = self.drop_basis.astype(np.float32)
        np.savez_compressed(npz_path, **arrays)
        json_path.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, npz_path: Path = PROJECTION_NPZ,
             json_path: Path = PROJECTION_JSON) -> "LinearProjector":
        data = np.load(npz_path, allow_pickle=False)
        meta = {}
        if json_path.exists():
            meta = json.loads(json_path.read_text(encoding="utf-8"))
        return cls(
            matrix=np.asarray(data["matrix"], dtype=np.float32),
            glove_mean=np.asarray(data["glove_mean"], dtype=np.float32),
            drop_basis=(np.asarray(data["drop_basis"], dtype=np.float32)
                        if "drop_basis" in data else None),
            meta=meta,
        )


def evaluate_analogies(projector: LinearProjector, encoder: MiniLMEncoder,
                       space: SemanticSpace, verbose: bool = False) -> dict:
    """Sanity check: the 54 stage 7 analogies through the new input path.

    Inputs are excluded as answers, otherwise ``A`` nearly always wins.
    """
    rows = tuple(ANALOGY_ROYAL) + tuple(ANALOGY_CAPITAL)
    words = sorted({w for row in rows for w in row})
    vec = {w: v for w, v in zip(words, projector.project_words(words, encoder, space))}
    candidates = space.words().astype(np.float64)
    cand_norm = np.linalg.norm(candidates, axis=1)
    correct = 0
    misses: list[tuple[str, str, str, str, str, float, float]] = []
    for a, b, c, d in rows:
        q = vec[a] - vec[b] + vec[c]
        cos = (candidates @ q.astype(np.float64)) / np.maximum(
            cand_norm * np.linalg.norm(q), 1e-12
        )
        for w in (a, b, c):
            cos[space.word_id(w)] = -2.0
        order = np.argsort(-cos)
        pred = space.word(order[0])
        if pred == d:
            correct += 1
        elif len(misses) < 8:
            misses.append((a, b, c, d, pred, float(cos[space.word_id(d)]), float(cos[order[0]])))
    if verbose:
        print(f"  analogies: {correct}/{len(rows)} = {100 * correct / len(rows):.2f}%")
        for a, b, c, d, pred, cd, cp in misses:
            print(f"    {a} - {b} + {c}: {pred} (expected {d}; "
                  f"cos={cd:+.3f}, answer cos={cp:+.3f})")
    return {"rows": len(rows), "correct": correct,
            "accuracy": correct / len(rows), "misses": misses}


@dataclass
class RelationOps:
    """Linear operators ``M_v: subject vector -> object vector``.

    One ridge regression ``S @ M_v ~ O`` per verb, not hardcoded facts: ``dog
    eat`` gives ``meat`` because the direction was learned.
    """

    verbs: tuple[str, ...]
    matrices: np.ndarray               # [n_verbs, width, width]
    lam: float = RELATION_LAMBDA
    meta: dict = field(default_factory=dict)

    def _index(self, verb: str) -> int:
        try:
            return self.verbs.index(verb)
        except ValueError as exc:
            raise KeyError(f"no operator for verb {verb!r}") from exc

    def complete(self, verb: str, subject: np.ndarray) -> np.ndarray:
        m = self.matrices[self._index(verb)]
        return np.asarray(subject, dtype=np.float64) @ m.astype(np.float64)

    def predict(self, verb: str, subject: np.ndarray,
                space: SemanticSpace, k: int = 5,
                exclude: Iterable[str] = ()) -> list[tuple[str, float]]:
        q = self.complete(verb, subject)
        return top_words(q, space, k=k, exclude=exclude)

    @classmethod
    def fit(cls, projector: LinearProjector, encoder: MiniLMEncoder,
            space: SemanticSpace, lam: float = RELATION_LAMBDA,
            verbose: bool = False) -> "RelationOps":
        pairs: dict[str, list[tuple[str, str]]] = {}
        for s, v, o in fact_table():
            if s in space.vocab and o in space.vocab:
                pairs.setdefault(v, []).append((s, o))
        verbs = tuple(sorted(pairs, key=lambda v: (-len(pairs[v]), v)))

        # Subjects exactly as MiniLM produces them, not as "ideal" GloVe rows.
        subjects = sorted({s for rows in pairs.values() for s, _ in rows})
        subject_vec = {
            w: v for w, v in zip(subjects, projector.project_words(subjects, encoder, space))
        }
        matrices = []
        for verb in verbs:
            rows = pairs[verb]
            s_mat = np.stack([subject_vec[s] for s, _ in rows]).astype(np.float64)
            o_mat = np.stack([space.words()[space.word_id(o)]
                              for _, o in rows]).astype(np.float64)
            gram = s_mat.T @ s_mat + lam * np.eye(space.width, dtype=np.float64)
            matrices.append(np.linalg.solve(gram, s_mat.T @ o_mat).astype(np.float32))
            if verbose:
                print(f"  {verb:6s}: {len(rows):3d} pairs")
        ops = cls(verbs=verbs, matrices=np.stack(matrices), lam=float(lam))
        ops.meta = {
            "format": "diffgraph-text2concept-relations",
            "version": 1,
            "lambda": float(lam),
            "width": int(space.width),
            "verbs": list(verbs),
            "pairs": {v: len(pairs[v]) for v in verbs},
            "stage7_codebook": space.kind,
        }
        return ops

    def save(self, npz_path: Path = RELATION_NPZ,
             json_path: Path = RELATION_JSON) -> tuple[Path, Path]:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz_path, verbs=np.array(self.verbs),
                            matrices=self.matrices.astype(np.float32))
        json_path.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        return npz_path, json_path

    @classmethod
    def load(cls, npz_path: Path = RELATION_NPZ,
             json_path: Path = RELATION_JSON) -> "RelationOps":
        data = np.load(npz_path, allow_pickle=False)
        verbs = tuple(str(v) for v in data["verbs"])
        meta = {}
        if json_path.exists():
            meta = json.loads(json_path.read_text(encoding="utf-8"))
        return cls(verbs=verbs,
                   matrices=np.asarray(data["matrices"], dtype=np.float32),
                   lam=float(meta.get("lambda", RELATION_LAMBDA)), meta=meta)


@dataclass(frozen=True)
class Term:
    sign: int
    word: str

    def __str__(self) -> str:
        return f"{'+' if self.sign >= 0 else '-'}{self.word}"


@dataclass(frozen=True)
class ParsedQuery:
    text: str
    terms: tuple[Term, ...]
    had_operator: bool

    @property
    def words(self) -> tuple[str, ...]:
        return tuple(t.word for t in self.terms)

    def expression(self) -> str:
        if not self.had_operator:
            return " ".join(t.word for t in self.terms)
        out = ""
        for i, t in enumerate(self.terms):
            if i == 0:
                out += ("-" if t.sign < 0 else "") + t.word
            else:
                out += (" - " if t.sign < 0 else " + ") + t.word
        return out


_OPERATORS = "+-−–—"


def parse_query(text: str) -> ParsedQuery:
    """Parse ``king - man + woman`` / ``dog eat``.

    Unicode minus signs are accepted, operators need no spaces.
    """
    if not text or not text.strip():
        raise ValueError("empty query")
    raw = text.strip()
    had_operator = any(ch in raw for ch in _OPERATORS)
    # Space out operators: "king-man+woman" must parse like "king - man + woman".
    spaced = re.sub(rf"[{re.escape(_OPERATORS)}]", lambda m: f" {m.group(0)} ", raw)
    tokens = spaced.split()
    terms: list[Term] = []
    sign = 1
    word_re = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
    for tok in tokens:
        if tok in _OPERATORS:
            sign = -1 if tok != "+" else 1
            continue
        m = word_re.search(tok)
        if not m:
            continue
        word = m.group(0).lower().replace("’", "'")
        terms.append(Term(sign, word))
        sign = 1
    if not terms:
        raise ValueError(f"query contains no words: {text!r}")
    return ParsedQuery(text=raw, terms=tuple(terms), had_operator=had_operator)


def top_words(query: np.ndarray, space: SemanticSpace, k: int = 5,
              exclude: Iterable[str] = ()) -> list[tuple[str, float]]:
    """Nearest codebook words by cosine - same metric as C++."""
    vec = np.asarray(query, dtype=np.float64)
    cand = space.words().astype(np.float64)
    cos = (cand @ vec) / np.maximum(np.linalg.norm(cand, axis=1) * np.linalg.norm(vec), 1e-12)
    for w in exclude:
        if w in space.vocab:
            cos[space.word_id(w)] = -2.0
    order = np.argsort(-cos)[:max(1, int(k))]
    return [(space.word(int(i)), float(cos[i])) for i in order]


class CppEngine:
    """Runs ``graph_evolve.exe --query``: vectors out, a word back."""

    def __init__(self, exe: Path | str = DEFAULT_CPP,
                 request_path: Path = TRANSLATE_DIR / "query.json",
                 result_path: Path = TRANSLATE_DIR / "cpp_result.json"):
        self.exe = Path(exe)
        self.request_path = Path(request_path)
        self.result_path = Path(result_path)

    def available(self) -> bool:
        return self.exe.exists()

    def query(self, space: SemanticSpace, channels: Sequence[np.ndarray],
              graph: Path | str | None = None, exclude: Sequence[str] = (),
              top: int = 5, min_ms: int = 20,
              codebook_path: Path | None = None) -> dict:
        if not self.available():
            raise FileNotFoundError(
                f"missing {self.exe}; build the core: .\\src\\cpp\\build.ps1"
            )
        codebook = Path(codebook_path or space_path(space.kind, space.width))
        if not codebook.exists():
            raise FileNotFoundError(f"missing codebook {codebook}")
        self.request_path.parent.mkdir(parents=True, exist_ok=True)
        excl_ids = [space.word_id(w) for w in exclude if w in space.vocab]
        req = {
            "codebook": str(codebook),
            "width": int(space.width),
            "n_words": int(space.n_words),
            "n_roles": int(space.n_roles),
            "channels": [[float(x) for x in np.asarray(ch, dtype=np.float32)]
                         for ch in channels],
            "exclude": excl_ids,
            "top": int(top),
            "min_ms": int(min_ms),
            "out": str(self.result_path),
        }
        if graph is not None:
            req["graph"] = str(graph)
        self.request_path.write_text(json.dumps(req), encoding="utf-8")

        # A stale answer must not survive a failed run: Python would read it as
        # the new result.
        try:
            self.result_path.unlink()
        except FileNotFoundError:
            pass

        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(self.exe), "--query", str(self.request_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(PROJECT_ROOT), timeout=120,
        )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"C++ exited with code {proc.returncode}\n{proc.stderr}\n{proc.stdout}"
            )
        if not self.result_path.exists():
            raise RuntimeError(
                f"C++ did not write the result {self.result_path}\n{proc.stdout}"
            )
        result = json.loads(self.result_path.read_text(encoding="utf-8"))
        result["_wall_seconds"] = wall
        result["_stdout"] = proc.stdout
        result["_stderr"] = proc.stderr
        return result


@dataclass
class QueryResult:
    text: str
    mode: str
    expression: str
    terms: tuple[Term, ...]
    top: list[dict]
    best_word: str
    best_cos: float
    margin: float
    exclude: tuple[str, ...]
    oov: tuple[str, ...]
    graph: str | None
    timings: dict
    cpp: dict

    @property
    def best(self) -> str:
        return self.best_word

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "mode": self.mode,
            "expression": self.expression,
            "terms": [{"sign": t.sign, "word": t.word} for t in self.terms],
            "top": self.top,
            "best": {"word": self.best_word, "cos": self.best_cos},
            "margin": self.margin,
            "exclude": list(self.exclude),
            "oov": list(self.oov),
            "graph": self.graph,
            "timings": self.timings,
            "cpp": {k: v for k, v in self.cpp.items()
                    if not k.startswith("_")},
        }


class Translator:
    """Full pipeline: MiniLM -> linear layer -> codebook -> C++."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR,
                 refit: bool = False, verbose: bool = False,
                 exe: Path | str = DEFAULT_CPP):
        t0 = time.perf_counter()
        self.verbose = verbose
        self.encoder = MiniLMEncoder(model_dir)
        self.space = load_codebook()
        if refit or not PROJECTION_NPZ.exists():
            if verbose:
                print("  training the MiniLM -> GloVe linear layer ...")
            self.projector = LinearProjector.fit(self.encoder, self.space, verbose=verbose)
            self.projector.save()
        else:
            self.projector = LinearProjector.load()
        if refit or not RELATION_NPZ.exists():
            if verbose:
                print("  building relation operators from the fact table ...")
            self.relations = RelationOps.fit(self.projector, self.encoder, self.space,
                                             verbose=verbose)
            self.relations.save()
        else:
            self.relations = RelationOps.load()
        self.cpp = CppEngine(exe=exe)
        self.load_seconds = time.perf_counter() - t0
        # Word cache: the demo and the benchmark see the same words, and one
        # MiniLM call costs ~2 ms.
        self._word_cache: dict[str, np.ndarray] = {}

    def _concept_vectors(self, words: Sequence[str]) -> dict[str, np.ndarray]:
        missing = [w for w in dict.fromkeys(words) if w not in self._word_cache]
        if missing:
            emb = self.encoder.encode(missing)
            gloves = self.projector.to_glove(emb)
            vecs = self.projector.to_concept(gloves, self.space)
            for w, v in zip(missing, vecs):
                self._word_cache[w] = v.astype(np.float32)
        return {w: self._word_cache[w] for w in words}

    def _combine(self, terms: Sequence[Term]) -> np.ndarray:
        vecs = self._concept_vectors([t.word for t in terms])
        q = np.zeros(self.space.width, dtype=np.float64)
        for t in terms:
            q += t.sign * vecs[t.word].astype(np.float64)
        return q

    def query(self, text: str, top: int = 5, use_graph: bool = True,
              exclude_inputs: bool = True, min_ms: int = 20,
              fresh: bool = False) -> QueryResult:
        t_start = time.perf_counter()
        parsed = parse_query(text)
        t_parse = time.perf_counter()

        # Benchmarks must clear the cache: a cached query would "translate" in
        # 0 us and make the comparison against the graph dishonest.
        if fresh:
            self._word_cache.clear()
        t_neuro0 = time.perf_counter()

        mode = "expression"
        graph: Path | None = None
        exclude: tuple[str, ...] = ()
        channels: list[np.ndarray]

        if parsed.had_operator or any(t.sign < 0 for t in parsed.terms):
            # Word arithmetic: king - man + woman
            signs = [t.sign for t in parsed.terms]
            words = parsed.words
            if exclude_inputs and len(parsed.terms) > 1:
                exclude = words
            if (use_graph and len(parsed.terms) == 3 and signs == [1, -1, 1]
                    and ANALOGY_GRAPH.exists()):
                graph = ANALOGY_GRAPH
                vecs = self._concept_vectors(words)
                channels = [vecs[words[0]], vecs[words[1]], vecs[words[2]],
                            self.space.neutral()]
                mode = "analogy-graph"
            else:
                channels = [self._combine(parsed.terms)]
                mode = "expression"
        elif len(parsed.terms) == 1:
            # One word: nearest concept
            w = parsed.terms[0].word
            channels = [self._concept_vectors([w])[w]]
            mode = "concept"
        elif len(parsed.terms) == 2:
            # Two words: subject + verb -> object
            a, b = parsed.terms[0].word, parsed.terms[1].word
            if a in self.relations.verbs and b not in self.relations.verbs:
                verb, subject = a, b
            elif b in self.relations.verbs and a not in self.relations.verbs:
                verb, subject = b, a
            else:
                verb, subject = None, None
            if verb is not None:
                channels = [self.relations.complete(
                    verb, self._concept_vectors([subject])[subject])]
                exclude = (subject, verb) if exclude_inputs else ()
                mode = f"relation:{verb}"
            else:
                channels = [self._combine(parsed.terms)]
                exclude = parsed.words if exclude_inputs else ()
                mode = "sum"
        else:
            # More than two words, no operators: sum of concepts
            channels = [self._combine(parsed.terms)]
            exclude = parsed.words if exclude_inputs else ()
            mode = "sum"

        t_neuro = time.perf_counter() - t_neuro0
        cpp = self.cpp.query(self.space, channels, graph=graph, exclude=exclude,
                             top=top, min_ms=min_ms)
        cpp_us = cpp.get("timing_us", {})
        timings = {
            "parse_ms": (t_parse - t_start) * 1e3,
            "neuro_ms": t_neuro * 1e3,
            "cpp_wall_ms": cpp.get("_wall_seconds", 0.0) * 1e3,
            "cpp_total_us": float(cpp_us.get("total", 0.0)),
            "cpp_graph_us": float(cpp_us.get("graph", 0.0)),
            "cpp_readout_us": float(cpp_us.get("readout", 0.0)),
            "cpp_load_ms": float(cpp.get("load_ms", 0.0)),
            "total_ms": (time.perf_counter() - t_start) * 1e3,
        }
        tops = cpp.get("top", [])
        best = tops[0] if tops else {"word": "", "cos": -2.0}
        expression = parsed.expression()
        return QueryResult(
            text=parsed.text, mode=mode, expression=expression,
            terms=parsed.terms, top=tops, best_word=str(best.get("word", "")),
            best_cos=float(best.get("cos", -2.0)),
            margin=float(cpp.get("margin", 0.0)),
            exclude=tuple(exclude),
            oov=tuple(w for w in parsed.words if w not in self.space.vocab),
            graph=(str(graph) if graph else None),
            timings=timings, cpp=cpp,
        )

    def describe(self) -> str:
        p = self.projector.meta
        return (
            f"MiniLM ({self.encoder.backend}) -> linear layer "
            f"{self.projector.dim_in}->{self.projector.dim_out} "
            f"(build mode {p.get('reconstruction_cos', 0):.3f}, "
            f"analogies {100 * p.get('analogy_accuracy', 0):.1f}%) -> "
            f"{self.space.describe()}"
        )


__all__ = [
    "ANALOGY_GRAPH",
    "CppEngine",
    "DEFAULT_CPP",
    "DEFAULT_KIND",
    "DEFAULT_WIDTH",
    "LinearProjector",
    "ParsedQuery",
    "QueryResult",
    "RelationOps",
    "Term",
    "Translator",
    "evaluate_analogies",
    "load_codebook",
    "parse_query",
    "top_words",
]
