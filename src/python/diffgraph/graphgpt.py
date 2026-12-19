"""Graph-GPT: a tiny autoregressive language model over learned word vectors.

The model is deliberately not a transformer. It learns a word codebook, one
transition matrix per context slot, and an output projection. One graph step
per token::

    h = tanh(e[prev1] @ M1 + e[prev2] @ M2 + ... + b)
    z = h @ M_out
    p(next) = softmax(logit_scale * cos(z, e[word]))

The same operators are executed by the C++ engine (``--generate``), so the
python side is only training and export.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "graphgpt"
OUT_DIR = PROJECT_ROOT / "results" / "graphgpt"
GRAPH_PATH = PROJECT_ROOT / "results" / "graphs" / "graphgpt.json"

WIDTH = 512
DEFAULT_VOCAB = 4096
DEFAULT_ORDER = 2
PAD, BOS, UNK, EOS = 0, 1, 2, 3
SPECIALS = ("<pad>", "<bos>", "<unk>", "<eos>")

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[.,!?;:]")
PUNCT = {".", ",", "!", "?", ";", ":"}
SENTENCE_END = {".", "!", "?"}


def tokenize(text: str) -> list[str]:
    """Lowercase word/punctuation tokens; apostrophes stay inside words."""
    return TOKEN_RE.findall(text.lower())


DISPLAY_WORDS = {"i": "I", "ai": "AI", "graphbot": "GraphBot"}


def detokenize(tokens: list[str]) -> str:
    """Join tokens into readable text and restore sentence capitalization."""
    out: list[str] = []
    capitalize = True
    for tok in tokens:
        if tok in PUNCT:
            if out:
                out[-1] += tok
            capitalize = tok in SENTENCE_END
            continue
        word = DISPLAY_WORDS.get(tok, tok)
        if word == tok and capitalize:
            word = word[:1].upper() + word[1:]
        capitalize = False
        out.append(word)
    return " ".join(out)


@dataclass
class Vocabulary:
    words: list[str]
    index: dict[str, int]

    @classmethod
    def build(cls, stories: list[list[str]], max_words: int = DEFAULT_VOCAB,
              min_count: int = 3) -> "Vocabulary":
        counts: dict[str, int] = {}
        for story in stories:
            for tok in story:
                counts[tok] = counts.get(tok, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        words = list(SPECIALS)
        for tok, n in ranked:
            if n < min_count or len(words) >= max_words:
                break
            words.append(tok)
        return cls(words=words, index={w: i for i, w in enumerate(words)})

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.index.get(t, UNK) for t in tokens]

    def __len__(self) -> int:
        return len(self.words)


def load_corpus(path: Path = DATA_DIR / "corpus.txt") -> list[list[str]]:
    text = path.read_text(encoding="utf-8")
    stories = []
    for chunk in text.split("<|endoftext|>"):
        toks = tokenize(chunk)
        if 16 <= len(toks) <= 1200:
            stories.append(toks)
    if not stories:
        raise ValueError(f"no stories in {path}")
    return stories


def build_examples(stories: list[list[str]], vocab: Vocabulary,
                   order: int) -> tuple[np.ndarray, np.ndarray]:
    """Context ids (most recent first) and next-token ids; story-local."""
    ctx: list[list[int]] = []
    target: list[int] = []
    for story in stories:
        ids = vocab.encode(story)
        full = [BOS] + ids + [EOS]
        for t in range(1, len(full)):
            if full[t] == UNK:
                continue
            row = []
            for k in range(1, order + 1):
                row.append(full[t - k] if t - k >= 0 else BOS)
            ctx.append(row)
            target.append(full[t])
    return (np.asarray(ctx, dtype=np.int64),
            np.asarray(target, dtype=np.int64))


class TransitionLM(nn.Module):
    """Order-k transition + tanh + output projection, cosine over the codebook."""

    def __init__(self, n_words: int, width: int = WIDTH, order: int = DEFAULT_ORDER):
        super().__init__()
        self.n_words = n_words
        self.width = width
        self.order = order
        self.embed = nn.Embedding(n_words, width)
        self.mats = nn.Parameter(torch.empty(order, width, width))
        self.out_mat = nn.Parameter(torch.eye(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        nn.init.normal_(self.embed.weight, std=0.02)
        with torch.no_grad():
            self.mats.zero_()
            for k in range(order):
                self.mats[k].fill_diagonal_(0.6 if k == 0 else 0.15)

    def codebook(self) -> torch.Tensor:
        return F.normalize(self.embed.weight, dim=-1)

    def forward(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ctx [B, order] -> logits [B, V], normalized state [B, width]."""
        e = self.codebook()[ctx]
        h = torch.einsum("bow,owv->bov", e, self.mats)
        h = torch.tanh(h.sum(dim=1) + self.bias)
        z = F.normalize(h @ self.out_mat, dim=-1)
        scale = self.log_scale.exp().clamp(2.0, 50.0)
        return scale * (z @ self.codebook().T), z

    @torch.no_grad()
    def generate(self, seed: list[int], steps: int = 20, temperature: float = 0.8,
                 top_k: int = 5, eos_id: int = EOS, banned: tuple[int, ...] = (PAD, BOS, UNK),
                 rng: torch.Generator | None = None) -> list[int]:
        out: list[int] = []
        ctx = (list(seed) + [BOS] * self.order)[-self.order:][::-1]
        for _ in range(steps):
            logits, _ = self(torch.tensor([ctx], dtype=torch.long))
            scores = logits[0].clone()
            for b in banned:
                scores[b] = -1e9
            k = min(top_k, scores.numel())
            vals, ids = torch.topk(scores, k)
            probs = F.softmax(vals / max(temperature, 1e-3), dim=-1)
            pick = torch.multinomial(probs, 1, generator=rng).item()
            tok = int(ids[pick])
            if tok == eos_id:
                break
            out.append(tok)
            ctx = [tok] + ctx[:-1]
        return out


@dataclass
class TrainResult:
    vocab: Vocabulary
    model: TransitionLM
    history: list[dict]
    best: dict
    stories: int = 0


@torch.no_grad()
def evaluate(model: TransitionLM, ctx: np.ndarray, target: np.ndarray,
             batch: int = 1024) -> tuple[float, float]:
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for i in range(0, len(target), batch):
        x = torch.from_numpy(ctx[i:i + batch])
        y = torch.from_numpy(target[i:i + batch])
        logits, _ = model(x)
        loss_sum += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(dim=-1) == y).sum())
        total += len(y)
    model.train()
    return correct / max(total, 1), math.exp(loss_sum / max(total, 1))


def train(corpus_path: Path = DATA_DIR / "corpus.txt", width: int = WIDTH,
          order: int = DEFAULT_ORDER, max_words: int = DEFAULT_VOCAB,
          epochs: int = 8, batch: int = 512, lr: float = 3e-3,
          min_count: int = 3, val_frac: float = 0.05,
          seed: int = 42, verbose: bool = True) -> TrainResult:
    torch.manual_seed(seed)
    np.random.seed(seed)
    stories = load_corpus(corpus_path)
    n_val = max(1, int(len(stories) * val_frac))
    train_stories, val_stories = stories[:-n_val], stories[-n_val:]

    vocab = Vocabulary.build(train_stories, max_words=max_words, min_count=min_count)
    tr_ctx, tr_y = build_examples(train_stories, vocab, order)
    va_ctx, va_y = build_examples(val_stories, vocab, order)
    if verbose:
        total_tok = sum(len(s) for s in train_stories)
        known = sum(1 for s in train_stories for t in s if t in vocab.index)
        print(f"stories: {len(train_stories)} train / {len(val_stories)} val")
        print(f"tokens:  {len(tr_y)} train / {len(va_y)} val; vocab {len(vocab)}; "
              f"coverage {known / max(total_tok, 1) * 100:.2f}%")

    model = TransitionLM(len(vocab), width=width, order=order)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(tr_y) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_epoch), eta_min=lr * 0.05)

    history: list[dict] = []
    best = {"epoch": 0, "val_top1": 0.0, "val_ppl": float("inf")}
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        perm = np.random.permutation(len(tr_y))
        model.train()
        running = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            x = torch.from_numpy(tr_ctx[idx])
            y = torch.from_numpy(tr_y[idx])
            logits, _ = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.detach()) * len(y)
        train_loss = running / max(len(perm), 1)
        top1, ppl = evaluate(model, va_ctx, va_y)
        rec = {"epoch": epoch, "train_loss": round(train_loss, 5),
               "val_top1": round(top1, 5), "val_ppl": round(ppl, 3)}
        history.append(rec)
        if verbose:
            print(f"epoch {epoch:2d}: loss {train_loss:.4f}  "
                  f"val top1 {top1 * 100:.2f}%  ppl {ppl:.2f}")
        if top1 > best["val_top1"]:
            best = rec
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    uni = np.bincount(tr_y, minlength=len(vocab)).astype(np.float64)
    uni /= max(uni.sum(), 1.0)
    uni_acc = float(uni[va_y].mean()) if len(va_y) else 0.0
    best["unigram_top1"] = round(uni_acc, 5)
    if verbose:
        print(f"best epoch {best['epoch']}: top1 {best['val_top1'] * 100:.2f}%  "
              f"(unigram {uni_acc * 100:.2f}%)  ppl {best['val_ppl']:.2f}")
    return TrainResult(vocab=vocab, model=model, history=history, best=best,
                       stories=len(stories))


def _write_f32(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(data, dtype=np.float32).tofile(path)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def export(result: TrainResult, out_dir: Path = OUT_DIR,
           graph_path: Path = GRAPH_PATH, corpus_path: Path | None = None) -> dict:
    out_dir = Path(out_dir).resolve()
    graph_path = Path(graph_path).resolve()
    corpus_path = Path(corpus_path or DATA_DIR / "corpus.txt").resolve()
    model, vocab = result.model, result.vocab
    width, order = model.width, model.order
    E = model.codebook().detach().cpu().numpy().astype(np.float32)
    mats = torch.cat([model.mats.detach(), model.out_mat.detach().unsqueeze(0)],
                     dim=0).cpu().numpy().astype(np.float32)
    bias = model.bias.detach().cpu().numpy().reshape(1, width).astype(np.float32)
    scale = float(model.log_scale.exp().clamp(2.0, 50.0).detach())

    out_dir.mkdir(parents=True, exist_ok=True)
    codebook = np.zeros((len(vocab) + 1, width), dtype=np.float32)
    codebook[0] = 1.0
    codebook[1:] = E
    cb_path = out_dir / f"codebook-w{width}.f32"
    _write_f32(cb_path, codebook)
    _write_json(out_dir / f"codebook-w{width}.json", {
        "format": "diffgraph-vsa",
        "version": 1,
        "kind": "graphgpt",
        "dim": width,
        "width": width,
        "quantize": "dense",
        "n_words": len(vocab),
        "n_roles": 0,
        "bytes": int(codebook.size * 4),
        "checksum_x": float(codebook.sum(dtype=np.float64)),
        "checksum_abs": float(np.abs(codebook).sum(dtype=np.float64)),
        "words": vocab.words,
    })

    mat_files = []
    for k in range(mats.shape[0]):
        name = f"transition-{k + 1}" if k < order else "output"
        path = out_dir / f"{name}-w{width}.f32"
        _write_f32(path, mats[k])
        mat_files.append(str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"))
    bias_path = out_dir / f"bias-w{width}.f32"
    _write_f32(bias_path, bias)

    nodes = [{"op": "INPUT"} for _ in range(order)]
    for k in range(order):
        nodes.append({"op": "MAT", "in": [k, k]})
    acc = order
    for k in range(1, order):
        nodes.append({"op": "PLUS", "in": [acc, order + k]})
        acc = len(nodes) - 1
    nodes.append({"op": "BIAS", "in": [acc, 0]})
    nodes.append({"op": "TANH", "in": [len(nodes) - 1]})
    nodes.append({"op": "MAT", "in": [len(nodes) - 1, order]})

    graph = {
        "format": "diffgraph",
        "version": 1,
        "mode": "generate",
        "task": "graphgpt",
        "width": width,
        "n_inputs": order,
        "n_outputs": 1,
        "execution": "float",
        "channels": [f"prev{k + 1}" for k in range(order)],
        "nodes": nodes,
        "outputs": [len(nodes) - 1],
        "matrices": mat_files,
        "biases": [str(bias_path.relative_to(PROJECT_ROOT)).replace("\\", "/")],
        "scale": round(scale, 6),
        "order": order,
        "dataset": {
            "task": "graphgpt",
            "n_words": len(vocab),
            "n_clauses": 1,
            "vectors": str(cb_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "n_roles": 0,
            "corpus": str(corpus_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "n_matrices": len(mat_files),
            "width": width,
        },
        "meta": {
            "trained": "py",
            "val_top1": result.best.get("val_top1"),
            "val_ppl": result.best.get("val_ppl"),
            "unigram_top1": result.best.get("unigram_top1"),
            "epochs": len(result.history),
        },
    }
    _write_json(graph_path, graph)
    _write_json(out_dir / "train.json", {
        "model": "graphgpt",
        "corpus": graph["dataset"]["corpus"],
        "stories": result.stories,
        "width": width,
        "order": order,
        "n_words": len(vocab),
        "params": int(model.embed.weight.numel() + model.mats.numel() +
                      model.out_mat.numel() + model.bias.numel()),
        "best": result.best,
        "history": result.history,
    })
    return graph


def load_checkpoint(vocab: Vocabulary, path: Path, width: int = WIDTH,
                    order: int = DEFAULT_ORDER) -> TransitionLM:
    model = TransitionLM(len(vocab), width=width, order=order)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


__all__ = [
    "BOS", "DATA_DIR", "DEFAULT_ORDER", "DEFAULT_VOCAB", "EOS", "GRAPH_PATH",
    "OUT_DIR", "PAD", "PUNCT", "SENTENCE_END", "SPECIALS", "TOKEN_RE", "UNK",
    "WIDTH", "TrainResult", "TransitionLM", "Vocabulary", "build_examples",
    "detokenize", "evaluate", "export", "load_checkpoint", "load_corpus",
    "tokenize", "train",
]
