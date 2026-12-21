"""Local all-MiniLM-L6-v2 encoder: same forward pass as SentenceTransformer.

Uses ``sentence_transformers`` when installed, else a 6-layer BERT reading
``model.safetensors`` with a WordPiece tokenizer built from ``tokenizer.json``.
"""

from __future__ import annotations

import json
import math
import struct
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

try:  # pragma: no cover - depends on environment
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "minilm"

#: Standard BERT token ids, in vocab.txt order.
PAD_ID = 0
UNK_ID = 100
CLS_ID = 101
SEP_ID = 102


_DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def read_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Read a ``.safetensors`` file into numpy arrays.

    8-byte header length, JSON header, flat buffer; tensor ``data_offsets``
    index that buffer. No pickle, so loading is safe.
    """
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: file is too short")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_len].decode("utf-8"))
    data = raw[8 + header_len:]
    out: dict[str, np.ndarray] = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPES.get(spec["dtype"])
        if dtype is None:
            raise ValueError(f"{path}: unknown dtype {spec['dtype']}")
        start, end = spec["data_offsets"]
        arr = np.frombuffer(data, dtype=dtype, count=(end - start) // np.dtype(dtype).itemsize,
                            offset=start)
        out[name] = arr.reshape(spec["shape"]).copy()
    return out


def _is_whitespace(ch: str) -> bool:
    if ch in " \t\n\r":
        return True
    return unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in "\t\n\r":
        return False
    return unicodedata.category(ch) in ("Cc", "Cf")


def _is_punctuation(ch: str) -> bool:
    code = ord(ch)
    if 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_chinese_char(code: int) -> bool:
    return (
        0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF or 0x2F800 <= code <= 0x2FA1F
    )


def _clean_text(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code == 0 or code == 0xFFFD or _is_control(ch):
            continue
        out.append(" " if _is_whitespace(ch) else ch)
    return "".join(out)


def _strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def _tokenize_chinese_chars(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if _is_chinese_char(ord(ch)):
            out.append(" ")
            out.append(ch)
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _basic_tokenize(text: str) -> list[str]:
    text = _clean_text(text)
    text = _tokenize_chinese_chars(text)
    text = text.lower()
    text = _strip_accents(text)
    text = _tokenize_chinese_chars(text)
    out: list[str] = []
    for token in text.split():
        current: list[str] = []
        for ch in token:
            if _is_punctuation(ch):
                if current:
                    out.append("".join(current))
                    current = []
                out.append(ch)
            else:
                current.append(ch)
        if current:
            out.append("".join(current))
    return out


@dataclass(frozen=True)
class BertTokenizer:
    """WordPiece tokenizer backed by ``vocab.txt`` (30522 lines)."""

    vocab: dict[str, int]
    max_length: int = 128

    @classmethod
    def load(cls, model_dir: str | Path = DEFAULT_MODEL_DIR,
             max_length: int = 128) -> "BertTokenizer":
        model_dir = Path(model_dir)
        vocab_path = model_dir / "vocab.txt"
        if not vocab_path.exists():
            raise FileNotFoundError(f"missing {vocab_path}")
        words = vocab_path.read_text(encoding="utf-8").splitlines()
        vocab = {w: i for i, w in enumerate(words)}
        # tokenizer.json declares max_length=128; queries are 1-4 words, but
        # keep the limit the model was configured with.
        try:
            cfg = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
            trunc = cfg.get("truncation") or {}
            if isinstance(trunc, dict) and trunc.get("max_length"):
                max_length = int(trunc["max_length"])
        except (OSError, ValueError, TypeError):
            pass
        return cls(vocab=vocab, max_length=max_length)

    def _wordpiece(self, token: str) -> list[str]:
        if len(token) > 100:
            return ["[UNK]"]
        pieces: list[str] = []
        start = 0
        while start < len(token):
            end = len(token)
            found: str | None = None
            while start < end:
                sub = token[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.vocab:
                    found = sub
                    break
                end -= 1
            if found is None:
                return ["[UNK]"]
            pieces.append(found)
            start = end
        return pieces

    def tokenize(self, text: str) -> list[str]:
        pieces: list[str] = []
        for token in _basic_tokenize(text):
            pieces.extend(self._wordpiece(token))
        return pieces

    def encode(self, text: str) -> list[int]:
        ids = [CLS_ID] + [self.vocab.get(p, UNK_ID) for p in self.tokenize(text)] + [SEP_ID]
        return ids[: self.max_length]

    def batch(self, texts: Sequence[str]) -> tuple["np.ndarray", "np.ndarray"]:
        """``(input_ids, attention_mask)``, padded to the longest text."""
        encoded = [self.encode(t) for t in texts]
        width = max(len(e) for e in encoded) if encoded else 1
        ids = np.zeros((len(encoded), width), dtype=np.int64)
        mask = np.zeros((len(encoded), width), dtype=np.int64)
        for i, row in enumerate(encoded):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        return ids, mask


class _BertEncoder:
    """6-layer BERT loaded from ``model.safetensors``; eval mode, no dropout."""

    def __init__(self, weights: dict[str, np.ndarray]):
        if torch is None:
            raise ImportError("torch is required for local MiniLM")
        self.w = {
            k: torch.from_numpy(np.ascontiguousarray(v)).to(torch.float32)
            for k, v in weights.items()
            if v.dtype == np.float32
        }
        self.n_layers = 6
        self.n_heads = 12
        self.head_dim = 32
        self.hidden = 384

    def _linear(self, x, name: str):
        return F.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _layer_norm(self, x, name: str):
        return F.layer_norm(x, (self.hidden,), self.w[name + ".weight"],
                            self.w[name + ".bias"], eps=1e-12)

    def forward(self, input_ids: np.ndarray, attention_mask: np.ndarray):
        ids = torch.from_numpy(input_ids)
        mask = torch.from_numpy(attention_mask).to(torch.float32)
        b, t = ids.shape

        pos = torch.arange(t, dtype=torch.long).unsqueeze(0).expand(b, -1)
        h = (F.embedding(ids, self.w["embeddings.word_embeddings.weight"])
             + F.embedding(pos, self.w["embeddings.position_embeddings.weight"])
             + F.embedding(torch.zeros_like(ids),
                           self.w["embeddings.token_type_embeddings.weight"]))
        h = self._layer_norm(h, "embeddings.LayerNorm")

        bias = (1.0 - mask[:, None, None, :]) * -10000.0
        for layer in range(self.n_layers):
            p = f"encoder.layer.{layer}"
            q = self._linear(h, p + ".attention.self.query")
            k = self._linear(h, p + ".attention.self.key")
            v = self._linear(h, p + ".attention.self.value")
            q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = scores + bias
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, t, self.hidden)
            ctx = self._linear(ctx, p + ".attention.output.dense")
            h = self._layer_norm(h + ctx, p + ".attention.output.LayerNorm")

            inter = F.gelu(self._linear(h, p + ".intermediate.dense"))
            out = self._linear(inter, p + ".output.dense")
            h = self._layer_norm(h + out, p + ".output.LayerNorm")
        return h

    def encode(self, input_ids: np.ndarray, attention_mask: np.ndarray,
               batch_size: int = 64) -> np.ndarray:
        """Masked mean pooling + L2 normalisation (Pooling + Normalize)."""
        parts: list[np.ndarray] = []
        for start in range(0, input_ids.shape[0], batch_size):
            ids = input_ids[start:start + batch_size]
            mask = attention_mask[start:start + batch_size]
            with torch.no_grad():
                hidden = self.forward(ids, mask)
                m = torch.from_numpy(mask).to(torch.float32).unsqueeze(-1)
                pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
                pooled = F.normalize(pooled, p=2, dim=1)
            parts.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 384), np.float32)


class MiniLMEncoder:
    """Encoder compatible with ``SentenceTransformer("models/minilm")``.

    ``encode`` returns L2-normalised ``[N, 384]`` vectors for
    ``translate.LinearProjector``.
    """

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR,
                 prefer_sentence_transformers: bool = True):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"model directory {self.model_dir} not found; expected a local MiniLM"
            )
        self.backend = ""
        self._st = None
        self._tok: BertTokenizer | None = None
        self._bert: _BertEncoder | None = None

        if prefer_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._st = SentenceTransformer(str(self.model_dir))
                self.backend = "sentence-transformers"
            except Exception:
                self._st = None

        if self._st is None:
            weights = read_safetensors(self.model_dir / "model.safetensors")
            self._tok = BertTokenizer.load(self.model_dir)
            self._bert = _BertEncoder(weights)
            self.backend = "local-bert"

    @property
    def dim(self) -> int:
        return 384

    def encode(self, texts: str | Iterable[str], batch_size: int = 64) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) for t in texts]
        if self._st is not None:
            vecs = self._st.encode(texts, batch_size=batch_size,
                                   convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)
        assert self._tok is not None and self._bert is not None
        ids, mask = self._tok.batch(texts)
        return self._bert.encode(ids, mask, batch_size=batch_size)

    def describe(self) -> str:
        return (f"all-MiniLM-L6-v2, {self.dim} components, backend={self.backend}, "
                f"model={self.model_dir}")


__all__ = ["BertTokenizer", "DEFAULT_MODEL_DIR", "MiniLMEncoder", "read_safetensors"]
