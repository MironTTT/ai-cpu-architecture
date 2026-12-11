"""Deep state-space language model: one 512-wide recurrent state per layer.

Stage 10 replaces the order-2 transition with a linear recurrence. One token is
one graph execution; the state is carried between executions::

    u     = e[token]                          # 512-wide word vector
    s_l   = s_l @ A_l + u @ B_l + bias_l      # A_l, B_l: 512x512, learned
    u     = u + tanh(s_l)                     # residual stream into layer l+1
    z     = u @ M_out                         # cosine readout over the codebook

A graph step is therefore (2 * layers + 1) matrix-vector products instead of the
three of the bigram model, and the prediction depends on the whole history
instead of the last two words. The C++ engine runs the same graph
(``mode=generate`` with ``state_layers``) and holds the state itself.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graphgpt import (BOS, DEFAULT_VOCAB, EOS, OUT_DIR, PAD, PROJECT_ROOT, UNK,
                       WIDTH, Vocabulary, _write_f32, _write_json, load_corpus,
                       tokenize)

DEEP_DIR = OUT_DIR / "deep"
DEEP_GRAPH = PROJECT_ROOT / "results" / "graphs" / "graphgpt-deep.json"

DEFAULT_LAYERS = 6
DEFAULT_WINDOW = 160
DEFAULT_WARMUP = 32
DEFAULT_EPOCHS = 10
DEFAULT_BATCH = 16


@dataclass
class DeepConfig:
    """Shape of the recurrence; everything here ends up in the graph JSON."""

    width: int = WIDTH
    layers: int = DEFAULT_LAYERS
    decay: float = 0.98       # A init: memory horizon ~1/(1-decay) tokens
    window: int = DEFAULT_WINDOW
    warmup: int = DEFAULT_WARMUP


class DeepStateLM(nn.Module):
    """Linear recurrence per layer, residual readout, cosine head."""

    def __init__(self, n_words: int, cfg: DeepConfig | None = None):
        super().__init__()
        self.cfg = cfg or DeepConfig()
        c = self.cfg
        self.n_words = n_words
        self.width = c.width
        self.layers = c.layers
        self.embed = nn.Embedding(n_words, c.width)
        # A is a learned per-channel decay, sigmoid keeps it in (0,1): a dense A
        # over 160 BPTT steps grows its spectral radius past 1 and the state
        # overflows (seen: val ppl = nan). Mamba and RWKV restrict it the same way.
        self.a_logit = nn.Parameter(
            torch.full((c.layers, c.width), math.log(c.decay / (1.0 - c.decay))))
        self.b_in = nn.Parameter(torch.empty(c.layers, c.width, c.width))
        self.bias = nn.Parameter(torch.zeros(c.layers, c.width))
        self.out_mat = nn.Parameter(torch.empty(c.width, c.width))
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        nn.init.normal_(self.embed.weight, std=0.02)
        # 0.14 keeps a 512-wide state at O(1): B@u for ||u||=1 is ~0.14 per
        # channel, and the decay sums it to ~0.7. A random out_mat (not I)
        # stops the copy-the-input-word shortcut, which out_mat=I locks in.
        nn.init.normal_(self.b_in, std=0.14)
        nn.init.normal_(self.out_mat, std=0.02)

    def codebook(self) -> torch.Tensor:
        return F.normalize(self.embed.weight, dim=-1)

    def matrices(self) -> torch.Tensor:
        """A as a dense [layers, width, width] tensor, right-multiplied.

        Diagonal in value, dense on disk: the engine still runs a full 512x512
        MAT, so the cost of the step is the one the task asked for.
        """
        return torch.diag_embed(torch.sigmoid(self.a_logit))

    def step(self, u: torch.Tensor, states: list[torch.Tensor],
             a_mat: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """One token: update every layer state, return the residual stream."""
        new: list[torch.Tensor] = []
        for l in range(self.layers):
            s = states[l] @ a_mat[l] + u @ self.b_in[l] + self.bias[l]
            new.append(s)
            u = u + torch.tanh(s)
        return u, new

    def head(self, u: torch.Tensor, cb: torch.Tensor | None = None) -> torch.Tensor:
        z = F.normalize(u @ self.out_mat, dim=-1)
        codebook = self.codebook() if cb is None else cb
        scale = self.log_scale.exp().clamp(2.0, 50.0)
        return scale * (z @ codebook.T)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [B, T] -> logits [B, T, V]; position t predicts the next token."""
        e = self.codebook()[ids]
        b, t = ids.shape
        states = [e.new_zeros(b, self.width) for _ in range(self.layers)]
        a_mat = self.matrices()
        cb = self.codebook()
        outs = []
        for k in range(t):
            u, states = self.step(e[:, k], states, a_mat)
            outs.append(self.head(u, cb))
        return torch.stack(outs, dim=1)


@dataclass
class DeepTrainResult:
    vocab: Vocabulary
    model: DeepStateLM
    history: list[dict]
    best: dict
    stories: int = 0


def evaluator_config(cfg: DeepConfig) -> dict:
    """Config as stored in the JSON/checkpoint (no window, which is training-only)."""
    d = asdict(cfg)
    return {"width": d["width"], "layers": d["layers"], "decay": d["decay"]}


def config_from_dict(d: dict) -> DeepConfig:
    return DeepConfig(width=int(d["width"]), layers=int(d["layers"]),
                      decay=float(d.get("decay", 0.98)))


def story_ids(stories: list[list[str]], vocab: Vocabulary) -> list[list[int]]:
    """BOS ... EOS ids per story."""
    return [[BOS] + vocab.encode(s) + [EOS] for s in stories]


def sample_windows(ids: list[list[int]], cfg: DeepConfig, rng: np.random.Generator,
                   n: int) -> np.ndarray:
    """Random windows of `window` tokens; short stories are PAD-padded on the right."""
    w = cfg.window
    rows = np.full((n, w), PAD, dtype=np.int64)
    for i in range(n):
        s = ids[int(rng.integers(len(ids)))]
        if len(s) >= w:
            start = int(rng.integers(0, len(s) - w + 1))
            rows[i] = s[start:start + w]
        else:
            rows[i, :len(s)] = s
    return rows


def batches(rows: np.ndarray, cfg: DeepConfig, batch: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split windows into (input, target) pairs; warmup and padding targets are PAD."""
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        x = chunk[:, :-1]
        y = chunk[:, 1:].copy()
        y[:, :cfg.warmup] = PAD
        out.append((x, y))
    return out


@torch.no_grad()
def evaluate(model: DeepStateLM, stories: list[list[str]], vocab: Vocabulary,
             batch: int = 16) -> tuple[float, float]:
    """Whole-story teacher forcing: top-1 accuracy and perplexity on every token."""
    model.eval()
    ids = story_ids(stories, vocab)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    correct = total = 0
    loss_sum = 0.0
    for i in range(0, len(order), batch):
        group = [ids[j] for j in order[i:i + batch]]
        t = max(len(g) - 1 for g in group)
        x = torch.full((len(group), t), PAD, dtype=torch.long)
        y = torch.full((len(group), t), PAD, dtype=torch.long)
        for r, g in enumerate(group):
            x[r, :len(g) - 1] = torch.tensor(g[:-1], dtype=torch.long)
            y[r, :len(g) - 1] = torch.tensor(g[1:], dtype=torch.long)
        logits = model(x)
        loss_sum += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                          y.reshape(-1), ignore_index=PAD,
                                          reduction="sum"))
        mask = y != PAD
        correct += int((logits.argmax(dim=-1)[mask] == y[mask]).sum())
        total += int(mask.sum())
    model.train()
    return correct / max(total, 1), math.exp(loss_sum / max(total, 1))


def train(corpus_path: Path, cfg: DeepConfig, max_words: int = DEFAULT_VOCAB,
          epochs: int = DEFAULT_EPOCHS, batch: int = DEFAULT_BATCH, lr: float = 3e-3,
          min_count: int = 3, val_frac: float = 0.05, seed: int = 42,
          checkpoint: Path | None = None, model: DeepStateLM | None = None,
          verbose: bool = True) -> DeepTrainResult:
    """Train by truncated BPTT on random windows; early positions warm the state.

    Small batches matter: the corpus fixes the tokens per epoch, so batch 16
    buys 4x the optimizer steps of batch 48 for the same wall clock.
    A deep run takes ~5 min/epoch, so every improvement is checkpointed.
    Pass `model` to continue an existing run with a fresh learning-rate schedule.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    stories = load_corpus(corpus_path)
    n_val = max(1, int(len(stories) * val_frac))
    train_stories, val_stories = stories[:-n_val], stories[-n_val:]

    vocab = Vocabulary.build(train_stories, max_words=max_words, min_count=min_count)
    ids = story_ids(train_stories, vocab)
    total_tok = sum(len(g) - 1 for g in ids)
    graded = cfg.window - 1 - cfg.warmup
    n_windows = max(1, math.ceil(total_tok / graded))
    if verbose:
        known = sum(1 for s in train_stories for t in s if t in vocab.index)
        raw = sum(len(s) for s in train_stories)
        print(f"stories: {len(train_stories)} train / {len(val_stories)} val")
        print(f"tokens:  {total_tok} (vocab {len(vocab)}, coverage "
              f"{known / max(raw, 1) * 100:.2f}%)")
        print(f"model:   {cfg.layers} layers x {cfg.width}, window {cfg.window} "
              f"({cfg.warmup} warmup), {n_windows} windows/epoch")

    model = model or DeepStateLM(len(vocab), cfg)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"params:  {n_params:,}".replace(",", " "))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(n_windows / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_epoch), eta_min=lr * 0.05)

    history: list[dict] = []
    best = {"epoch": 0, "val_top1": 0.0, "val_ppl": float("inf")}
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        rows = sample_windows(ids, cfg, rng, n_windows)
        model.train()
        running = 0.0
        seen = 0
        for x_np, y_np in batches(rows, cfg, batch):
            x = torch.from_numpy(x_np)
            y = torch.from_numpy(y_np)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), ignore_index=PAD,
                                   label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            kept = int((y != PAD).sum())
            running += float(loss.detach()) * kept
            seen += kept
        train_loss = running / max(seen, 1)
        top1, ppl = evaluate(model, val_stories, vocab)
        rec = {"epoch": epoch, "train_loss": round(train_loss, 5),
               "val_top1": round(top1, 5), "val_ppl": round(ppl, 3),
               "seconds": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        if verbose:
            print(f"epoch {epoch:2d}: loss {train_loss:.4f}  "
                  f"val top1 {top1 * 100:.2f}%  ppl {ppl:.2f}  "
                  f"({rec['seconds']:.0f}s)", flush=True)
        if top1 > best["val_top1"]:
            best = rec
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if checkpoint is not None:
                save_checkpoint(DeepTrainResult(vocab=vocab, model=model,
                                                history=history, best=best), checkpoint)
                if verbose:
                    print(f"         checkpoint saved: {checkpoint}", flush=True)
    model.load_state_dict(best_state)
    model.eval()

    uni = np.bincount(np.concatenate([np.asarray(g[1:]) for g in ids]),
                      minlength=len(vocab)).astype(np.float64)
    uni /= max(uni.sum(), 1.0)
    val_ids = np.concatenate([np.asarray(g[1:]) for g in story_ids(val_stories, vocab)])
    best["unigram_top1"] = round(float(uni[val_ids].mean()), 5)
    if verbose:
        print(f"best epoch {best['epoch']}: top1 {best['val_top1'] * 100:.2f}%  "
              f"(unigram {best['unigram_top1'] * 100:.2f}%)  ppl {best['val_ppl']:.2f}")
    return DeepTrainResult(vocab=vocab, model=model, history=history, best=best,
                           stories=len(stories))


def export(result: DeepTrainResult, out_dir: Path = DEEP_DIR,
           graph_path: Path = DEEP_GRAPH, corpus_path: Path | None = None) -> dict:
    """Write codebook, A/B/out matrices, biases and the recurrent graph JSON."""
    out_dir = Path(out_dir).resolve()
    graph_path = Path(graph_path).resolve()
    model, vocab, cfg = result.model, result.vocab, result.model.cfg
    width, layers = cfg.width, cfg.layers
    corpus = Path(corpus_path or "data/graphgpt/corpus.txt").resolve()
    if not corpus.is_absolute():
        corpus = PROJECT_ROOT / corpus

    codebook = np.zeros((len(vocab) + 1, width), dtype=np.float32)
    codebook[0] = 1.0                                   # neutral row, as stage 9
    codebook[1:] = model.codebook().detach().cpu().numpy().astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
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

    a_mat = model.matrices().detach().cpu().numpy().astype(np.float32)
    b_mat = model.b_in.detach().cpu().numpy().astype(np.float32)
    out_mat = model.out_mat.detach().cpu().numpy().astype(np.float32)
    biases = model.bias.detach().cpu().numpy().astype(np.float32)

    def rel(p: Path) -> str:
        p = Path(p)
        try:
            return str(p.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            return str(p).replace("\\", "/")

    mat_files: list[str] = []
    for l in range(layers):
        for name, arr in (("a", a_mat[l]), ("b", b_mat[l])):
            p = out_dir / f"{name}-{l + 1}-w{width}.f32"
            _write_f32(p, arr)
            mat_files.append(rel(p))
    p = out_dir / f"output-w{width}.f32"
    _write_f32(p, out_mat)
    mat_files.append(rel(p))

    bias_files = []
    for l in range(layers):
        p = out_dir / f"bias-{l + 1}-w{width}.f32"
        _write_f32(p, biases[l].reshape(1, width))
        bias_files.append(rel(p))

    # One DAG per token: the layer stack is static, only the state is carried.
    nodes: list[dict] = [{"op": "INPUT"} for _ in range(layers + 1)]
    state_node = list(range(1, layers + 1))
    state_out: list[int] = []
    u = 0                                                   # residual stream node
    for l in range(layers):
        nodes.append({"op": "MAT", "in": [state_node[l], 2 * l]})
        nodes.append({"op": "MAT", "in": [u, 2 * l + 1]})
        nodes.append({"op": "PLUS", "in": [len(nodes) - 2, len(nodes) - 1]})
        nodes.append({"op": "BIAS", "in": [len(nodes) - 1, l]})
        nodes.append({"op": "TANH", "in": [len(nodes) - 1]})
        nodes.append({"op": "PLUS", "in": [u, len(nodes) - 1]})
        state_out.append(len(nodes) - 3)                    # the BIAS node = new state
        u = len(nodes) - 1
    nodes.append({"op": "MAT", "in": [u, 2 * layers]})
    z_node = len(nodes) - 1

    graph = {
        "format": "diffgraph",
        "version": 1,
        "mode": "generate",
        "task": "graphgpt",
        "arch": "state",
        "width": width,
        "n_inputs": layers + 1,
        "n_outputs": layers + 1,
        "execution": "float",
        "channels": ["word"] + [f"state{l + 1}" for l in range(layers)],
        "nodes": nodes,
        "outputs": [z_node] + state_out,
        "matrices": mat_files,
        "biases": bias_files,
        "scale": round(float(model.log_scale.exp().clamp(2.0, 50.0).detach()), 6),
        "state_layers": layers,
        "order": 1,
        "dataset": {
            "task": "graphgpt",
            "n_words": len(vocab),
            "n_clauses": 1,
            "vectors": rel(cb_path),
            "n_roles": 0,
            "corpus": rel(corpus),
            "n_matrices": len(mat_files),
            "width": width,
        },
        "meta": {
            "trained": "py",
            "arch": "state",
            "layers": layers,
            "decay": round(float(torch.sigmoid(model.a_logit).detach().mean()), 6),
            "params": int(sum(p.numel() for p in model.parameters())),
            "val_top1": result.best.get("val_top1"),
            "val_ppl": result.best.get("val_ppl"),
            "unigram_top1": result.best.get("unigram_top1"),
            "epochs": len(result.history),
        },
    }
    _write_json(graph_path, graph)
    _write_json(out_dir / "train.json", {
        "model": "graphgpt-state",
        "corpus": graph["dataset"]["corpus"],
        "stories": result.stories,
        **evaluator_config(cfg),
        "n_words": len(vocab),
        "params": graph["meta"]["params"],
        "best": result.best,
        "history": result.history,
    })
    return graph


def save_checkpoint(result: DeepTrainResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": evaluator_config(result.model.cfg),
                "state_dict": result.model.state_dict()}, path)


def load_checkpoint(path: Path, vocab: Vocabulary) -> DeepStateLM:
    """Load a deep checkpoint; a bare state_dict falls back to the default shape."""
    raw = torch.load(path, map_location="cpu")
    if isinstance(raw, dict) and "state_dict" in raw:
        cfg = config_from_dict(raw["config"])
        state = raw["state_dict"]
    else:
        cfg, state = DeepConfig(), raw
    model = DeepStateLM(len(vocab), cfg)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def iter_story_logits(model, stories: list[list[str]], vocab: Vocabulary,
                      arch: str = "deep", batch: int = 8):
    """Yield [len(story), V] logits predicting each token, story by story.

    The state model consumes BOS + the prefix, the transition model a window of
    the last `order` tokens; both predict token t from tokens before t.
    """
    ids = [vocab.encode(s) for s in stories]
    for i in range(0, len(ids), batch):
        group = ids[i:i + batch]
        if arch == "deep":
            width = max(len(g) for g in group)
            x = torch.full((len(group), width), PAD, dtype=torch.long)
            for r, g in enumerate(group):
                seq = [BOS] + g
                x[r, :len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long)
            logits = model(x)
            for r, g in enumerate(group):
                yield logits[r, :len(g)].numpy()
        else:
            order = model.order
            for g in group:
                rows = []
                for t in range(len(g)):
                    rows.append([g[t - k] if t - k >= 0 else BOS
                                 for k in range(1, order + 1)])
                out, _ = model(torch.tensor(rows, dtype=torch.long))
                yield out.numpy()


@torch.no_grad()
def greedy_ids(model: DeepStateLM, seed: list[int], steps: int,
               banned: tuple[int, ...] = (PAD, BOS, UNK)) -> list[int]:
    """Reference generation: argmax over the codebook, same bans as the engine."""
    states = [torch.zeros(1, model.width) for _ in range(model.layers)]
    a_mat = model.matrices()
    cb = model.codebook()
    u = None
    for tok in seed:
        u, states = model.step(cb[tok].unsqueeze(0), states, a_mat)
    out: list[int] = []
    for _ in range(steps):
        logits = model.head(u, cb)[0].clone()
        for b in banned:
            logits[b] = -1e9
        tok = int(logits.argmax())
        out.append(tok)
        u, states = model.step(cb[tok].unsqueeze(0), states, a_mat)
    return out


# ==== gender agreement =====================================================
# The bug the state is meant to fix: after "Lily" the bigram model writes "he".
# Metric: at every position whose target is a pronoun, take the gender of the
# most recent gendered mention (name, noun or pronoun) and ask whether the model
# prefers a pronoun of that gender.

PRONOUN_GENDER = {"he": "m", "him": "m", "his": "m", "himself": "m",
                  "she": "f", "her": "f", "hers": "f", "herself": "f"}

FEMALE_WORDS = frozenset({
    "she", "her", "hers", "herself", "lily", "anna", "emma", "mia", "lucy",
    "sarah", "bella", "daisy", "sophie", "alice", "lisa", "susan", "susie",
    "kate", "katie", "amy", "ellie", "chloe", "molly", "nina", "rosa", "zoe",
    "mom", "mommy", "mother", "mummy", "grandma", "granny", "sister", "girl",
    "woman", "queen", "princess", "lady", "aunt", "wife", "daughter", "mrs",
    "girlfriend", "sister", "snowman"})

MALE_WORDS = frozenset({
    "he", "him", "his", "himself", "timmy", "tom", "ben", "benny", "max", "sam",
    "jack", "bob", "tim", "peter", "david", "mike", "john", "charlie", "tommy",
    "leo", "oliver", "james", "dad", "daddy", "father", "grandpa", "grandfather",
    "brother", "boy", "man", "king", "prince", "sir", "uncle", "husband", "son",
    "mr", "boyfriend", "monster"})

#: Gendered word -> gender. Names and nouns count as "name" referents, pronouns
#: as "pronoun" ones (a pronoun refers back to whoever was named before it).
GENDER_WORDS: dict[str, str] = {}
for _w in FEMALE_WORDS:
    GENDER_WORDS[_w] = "f"
for _w in MALE_WORDS:
    GENDER_WORDS[_w] = "m"


def gender_rows(tokens: list[str]) -> list[tuple[int, str, str, str]]:
    """(position, target gender, referent gender, referent kind) for pronouns."""
    rows = []
    ref: str | None = None
    kind = ""
    for t, tok in enumerate(tokens):
        target = PRONOUN_GENDER.get(tok)
        if target is not None and ref is not None:
            rows.append((t, target, ref, kind))
        g = GENDER_WORDS.get(tok)
        if g is not None:
            ref = g
            kind = "pronoun" if tok in PRONOUN_GENDER else "name"
    return rows


@dataclass
class GenderReport:
    n: int = 0
    pair: float = 0.0            # prefers a pronoun of the referent gender
    emitted: float = 0.0         # argmax is any pronoun
    emitted_right: float = 0.0   # argmax is a pronoun of the referent gender
    n_name: int = 0
    pair_name: float = 0.0       # same, but referent was a name/noun


def gender_report(stories: list[list[str]], logits: list[np.ndarray],
                  vocab: Vocabulary) -> GenderReport:
    """logits[i] is [len(stories[i]), V]: the prediction of each story token."""
    ids = vocab.index
    pronoun_ids = {w: ids[w] for w in PRONOUN_GENDER if w in ids}
    right = {"f": [i for w, i in pronoun_ids.items() if PRONOUN_GENDER[w] == "f"],
             "m": [i for w, i in pronoun_ids.items() if PRONOUN_GENDER[w] == "m"]}
    rep = GenderReport()
    all_pr = set(pronoun_ids.values())
    hits = 0
    name_hits = 0
    for tokens, lg in zip(stories, logits):
        for pos, target, ref, kind in gender_rows(tokens):
            want = [i for i in right[ref] if i < lg.shape[1]]
            bad = [i for i in right["m" if ref == "f" else "f"] if i < lg.shape[1]]
            if not want or not bad:
                continue
            row = lg[pos]
            ok = float(row[want].max()) > float(row[bad].max())
            top = int(row.argmax())
            rep.n += 1
            hits += int(ok)
            rep.emitted += int(top in all_pr)
            rep.emitted_right += int(top in want)
            if kind == "name":
                rep.n_name += 1
                name_hits += int(ok)
    rep.pair = hits / max(rep.n, 1)
    rep.pair_name = name_hits / max(rep.n_name, 1)
    rep.emitted /= max(rep.n, 1)
    rep.emitted_right /= max(rep.n, 1)
    return rep


def demo_gender_check(text: str) -> dict:
    """Pronouns in a generated text that agree with the last gendered mention."""
    tokens = tokenize(text)
    total = right = 0
    flips: list[str] = []
    ref: str | None = None
    who = ""
    for tok in tokens:
        target = PRONOUN_GENDER.get(tok)
        if target is not None and ref is not None:
            total += 1
            if target == ref:
                right += 1
            elif len(flips) < 12:
                flips.append(f"{who} -> {tok}")
        g = GENDER_WORDS.get(tok)
        if g is not None:
            ref, who = g, tok
    return {"pronouns": total, "agree": right,
            "agree_rate": right / max(total, 1), "flips": flips}


__all__ = [
    "DEEP_DIR", "DEEP_GRAPH", "DEFAULT_LAYERS", "DEFAULT_WARMUP", "DEFAULT_WINDOW",
    "DeepConfig", "DeepStateLM", "DeepTrainResult", "FEMALE_WORDS", "GENDER_WORDS",
    "GenderReport", "MALE_WORDS", "PRONOUN_GENDER", "batches", "config_from_dict",
    "demo_gender_check", "evaluate", "evaluator_config", "export", "gender_report",
    "gender_rows", "greedy_ids", "iter_story_logits", "load_checkpoint",
    "sample_windows", "save_checkpoint", "story_ids", "train",
]
