"""Graph-GPT chat: stage-10 recurrence trained on user/bot pairs.

One training sequence is::

    <bos> <user> user tokens <bot> answer tokens <eos>

The recurrence is the stage-10 state model: six 512-wide state layers, no
attention. Loss is applied only to answer tokens and <eos>; the user tokens
still advance the state, so the model has to store the question in its state
before it starts answering.

The export writes both float32 files for the generic graph executor and
per-row symmetric int8 files with float32 scales for the C++ chat engine.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dialog_data import (BOT, BOS, DATA_DIR, EOS, PAD, SPECIALS, UNK, USER,
                          read_jsonl)
from .graphgpt import (PROJECT_ROOT, Vocabulary, _write_f32, _write_json,
                       detokenize, tokenize)
from .statelm import DeepConfig, DeepStateLM, evaluator_config

CHAT_DIR = PROJECT_ROOT / "results" / "graphgpt" / "chat"
CHAT_GRAPH = PROJECT_ROOT / "results" / "graphs" / "graphgpt-chat.json"
TRAIN_JSONL = DATA_DIR / "pairs_train.jsonl"
VAL_JSONL = DATA_DIR / "pairs_val.jsonl"
VOCAB_PATH = CHAT_DIR / "vocab.json"

DEMO_PROMPTS: list[tuple[str, str]] = [
    ("Hello", "Hello! How are you?"),
    ("What games do you know?", "I know chess, football, and video games."),
    ("How are you?", "I am fine, thank you."),
    ("Tell me about yourself", "I am an AI assistant."),
    ("What is your name?", "My name is GraphBot."),
]

DEFAULT_LAYERS = 6
DEFAULT_BATCH = 64
DEFAULT_EPOCHS = 14


@dataclass
class Example:
    ids: list[int]
    loss_start: int            # index of <bot>; targets before it are masked


@dataclass
class ChatTrainResult:
    vocab: Vocabulary
    model: DeepStateLM
    cfg: DeepConfig
    history: list[dict]
    best: dict
    pair_counts: dict


def load_vocab(path: Path = VOCAB_PATH) -> Vocabulary:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    words = payload["words"]
    return Vocabulary(words=words, index={w: i for i, w in enumerate(words)})


def encode_pair(vocab: Vocabulary, user: str, bot: str) -> Example:
    u = vocab.encode(tokenize(user))
    b = vocab.encode(tokenize(bot))
    ids = [BOS, USER] + u + [BOT] + b + [EOS]
    return Example(ids=ids, loss_start=2 + len(u))


def examples_from_rows(rows: list[dict], vocab: Vocabulary) -> list[Example]:
    return [encode_pair(vocab, r["user"], r["bot"]) for r in rows]


def make_batches(examples: list[Example], batch: int
                 ) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Length-sorted batches; padding never contributes to the loss."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].ids))
    batches: list[tuple[np.ndarray, np.ndarray, int]] = []
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        t = max(len(examples[j].ids) for j in idx) - 1
        x = np.full((len(idx), t), PAD, dtype=np.int64)
        y = np.full((len(idx), t), PAD, dtype=np.int64)
        for r, j in enumerate(idx):
            ex = examples[j]
            n = len(ex.ids) - 1
            x[r, :n] = ex.ids[:-1]
            y[r, :n] = ex.ids[1:]
            y[r, :ex.loss_start] = PAD
        batches.append((x, y, int((y != PAD).sum())))
    return batches


def _to_device(x_np: np.ndarray, y_np: np.ndarray, device: torch.device
               ) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(x_np).to(device, non_blocking=True)
    y = torch.from_numpy(y_np).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate_batches(model: DeepStateLM,
                     batches: list[tuple[np.ndarray, np.ndarray, int]],
                     device: torch.device) -> tuple[float, float, int]:
    """Top-1 and perplexity over answer tokens and <eos>."""
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    n_words = model.n_words
    for x_np, y_np, kept in batches:
        x, y = _to_device(x_np, y_np, device)
        logits = model(x)
        loss_sum += float(F.cross_entropy(
            logits.reshape(-1, n_words), y.reshape(-1), ignore_index=PAD,
            reduction="sum"))
        mask = y != PAD
        correct += int((logits.argmax(dim=-1)[mask] == y[mask]).sum())
        total += kept
    return correct / max(total, 1), math.exp(loss_sum / max(total, 1)), total


@torch.no_grad()
def greedy_reply(model: DeepStateLM, vocab: Vocabulary, user: str,
                 max_tokens: int = 40,
                 device: torch.device | str = "cpu") -> list[str]:
    """Argmax answer for one user message; same bans as the C++ chat mode."""
    dev = torch.device(device)
    model.to(dev)
    model.eval()
    ids = [BOS, USER] + vocab.encode(tokenize(user)) + [BOT]
    states = [torch.zeros(1, model.width, device=dev)
              for _ in range(model.layers)]
    a_mat = model.matrices()
    cb = model.codebook()
    u = None
    for tok in ids:
        u, states = model.step(cb[tok].unsqueeze(0), states, a_mat)
    out: list[str] = []
    banned = (PAD, BOS, UNK, USER, BOT)
    for _ in range(max_tokens):
        logits = model.head(u, cb)[0].clone()
        for b in banned:
            logits[b] = -1e9
        tok = int(logits.argmax())
        if tok == EOS:
            break
        out.append(vocab.words[tok])
        u, states = model.step(cb[tok].unsqueeze(0), states, a_mat)
    return out


def save_checkpoint(model: DeepStateLM, cfg: DeepConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": evaluator_config(cfg),
                "state_dict": {k: v.detach().cpu()
                               for k, v in model.state_dict().items()}}, path)


def train(train_rows: list[dict], val_rows: list[dict], vocab: Vocabulary,
          cfg: DeepConfig | None = None, epochs: int = DEFAULT_EPOCHS,
          batch: int = DEFAULT_BATCH, lr: float = 3e-3, seed: int = 42,
          device: str = "auto", out_dir: Path = CHAT_DIR,
          verbose: bool = True) -> ChatTrainResult:
    cfg = cfg or DeepConfig()
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    train_examples = examples_from_rows(train_rows, vocab)
    val_examples = examples_from_rows(val_rows, vocab)
    train_batches = make_batches(train_examples, batch)
    val_batches = make_batches(val_examples, batch)

    model = DeepStateLM(len(vocab), cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"[train] device={dev} pairs={len(train_examples)} "
              f"val={len(val_examples)} vocab={len(vocab)} "
              f"width={cfg.width} layers={cfg.layers} batch={batch} "
              f"params={n_params}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train_batches))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * steps_per_epoch), eta_min=lr * 0.05)

    history: list[dict] = []
    best = {"epoch": 0, "val_top1": 0.0, "val_ppl": float("inf")}
    best_state = {k: v.detach().cpu().clone()
                  for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        order = np.random.permutation(len(train_batches))
        model.train()
        running = 0.0
        seen = 0
        for bi in order:
            x_np, y_np, kept = train_batches[int(bi)]
            x, y = _to_device(x_np, y_np, dev)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, len(vocab)), y.reshape(-1),
                                   ignore_index=PAD, label_smoothing=0.02)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += float(loss.detach()) * kept
            seen += kept
        train_loss = running / max(seen, 1)
        top1, ppl, _ = evaluate_batches(model, val_batches, dev)
        rec = {"epoch": epoch, "train_loss": round(train_loss, 5),
               "val_top1": round(top1, 5), "val_ppl": round(ppl, 3),
               "seconds": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        if verbose:
            print(f"[train] epoch={epoch} loss={train_loss:.4f} "
                  f"val_top1={top1 * 100:.2f}% val_ppl={ppl:.2f} "
                  f"seconds={rec['seconds']}", flush=True)
        if top1 > best["val_top1"] or (
                top1 == best["val_top1"] and ppl < best["val_ppl"]):
            best = rec
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            save_checkpoint(model, cfg, Path(out_dir) / "model.pt")
            if verbose:
                print(f"[train] checkpoint={Path(out_dir) / 'model.pt'}",
                      flush=True)

    model.load_state_dict(best_state)
    top1, ppl, n_tokens = evaluate_batches(model, val_batches, dev)
    best["val_top1"] = round(top1, 5)
    best["val_ppl"] = round(ppl, 3)
    best["target_tokens"] = n_tokens

    counts = np.zeros(len(vocab), dtype=np.float64)
    for ex in train_examples:
        for tok in ex.ids[ex.loss_start + 1:]:
            counts[tok] += 1.0
    uni = counts / max(counts.sum(), 1.0)
    val_target_ids = [tok for ex in val_examples
                      for tok in ex.ids[ex.loss_start + 1:]]
    best["unigram_top1"] = round(float(uni[np.asarray(val_target_ids)].mean()),
                                 5)

    model.cpu()
    model.eval()
    if verbose:
        print(f"[train] best epoch={best['epoch']} "
              f"val_top1={best['val_top1'] * 100:.2f}% "
              f"val_ppl={best['val_ppl']:.2f} "
              f"unigram_top1={best['unigram_top1'] * 100:.2f}%",
              flush=True)
    pair_counts = {
        "train_total": len(train_examples),
        "train_bst": sum(1 for r in train_rows if r.get("source") != "synthetic"),
        "train_synthetic": sum(1 for r in train_rows
                               if r.get("source") == "synthetic"),
        "val": len(val_examples),
    }
    return ChatTrainResult(vocab=vocab, model=model, cfg=cfg, history=history,
                           best=best, pair_counts=pair_counts)


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def quantize_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization, matching kernels::quantizeRow."""
    mat = np.asarray(mat, dtype=np.float32)
    scales = (np.max(np.abs(mat), axis=1) / 127.0).astype(np.float32)
    scales[scales == 0.0] = 1.0
    q = np.rint(mat / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int8)
    return q, scales


def _write_i8(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(data, dtype=np.int8).tofile(path)


def export(result: ChatTrainResult, out_dir: Path = CHAT_DIR,
           graph_path: Path = CHAT_GRAPH) -> dict:
    """Write float graph files, int8 files with float32 scales, and vocab."""
    out_dir = Path(out_dir).resolve()
    graph_path = Path(graph_path).resolve()
    model, vocab, cfg = result.model, result.vocab, result.model.cfg
    width, layers = cfg.width, cfg.layers
    n_words = len(vocab)
    out_dir.mkdir(parents=True, exist_ok=True)

    codebook = model.codebook().detach().cpu().numpy().astype(np.float32)
    codebook_f32 = np.zeros((n_words + 1, width), dtype=np.float32)
    codebook_f32[0] = 1.0
    codebook_f32[1:] = codebook
    cb_path = out_dir / f"codebook-w{width}.f32"
    _write_f32(cb_path, codebook_f32)
    _write_json(out_dir / f"codebook-w{width}.json", {
        "format": "diffgraph-vsa",
        "version": 1,
        "kind": "graphgpt-chat",
        "dim": width,
        "width": width,
        "quantize": "dense",
        "n_words": n_words,
        "n_roles": 0,
        "bytes": int(codebook_f32.size * 4),
        "checksum_x": float(codebook_f32.sum(dtype=np.float64)),
        "checksum_abs": float(np.abs(codebook_f32).sum(dtype=np.float64)),
        "words": vocab.words,
    })
    q_cb, cb_scales = quantize_rows(codebook)
    _write_i8(out_dir / "codebook.i8", q_cb)
    _write_f32(out_dir / "codebook.scales.f32", cb_scales)
    cb_norms = np.sqrt((codebook.astype(np.float64) ** 2).sum(axis=1))
    _write_f32(out_dir / "codebook.norms.f32", cb_norms.astype(np.float32))

    a_dense = model.matrices().detach().cpu().numpy().astype(np.float32)
    a_diag = np.diagonal(a_dense, axis1=1, axis2=2).astype(np.float32)
    b_src = model.b_in.detach().cpu().numpy().astype(np.float32)      # [L][in][out]
    out_src = model.out_mat.detach().cpu().numpy().astype(np.float32)  # [in][out]
    biases = model.bias.detach().cpu().numpy().astype(np.float32)
    scale = float(model.log_scale.exp().clamp(2.0, 50.0).detach())

    mat_files: list[str] = []
    bias_files: list[str] = []
    for l in range(layers):
        p = out_dir / f"a-{l + 1}-w{width}.f32"
        _write_f32(p, a_dense[l])
        mat_files.append(_rel(p))
        p = out_dir / f"b-{l + 1}-w{width}.f32"
        _write_f32(p, b_src[l])
        mat_files.append(_rel(p))
        p = out_dir / f"bias-{l + 1}-w{width}.f32"
        _write_f32(p, biases[l].reshape(1, width))
        bias_files.append(_rel(p))

        _write_f32(out_dir / f"a-{l + 1}.diag.f32", a_diag[l])
        q_b, b_scales = quantize_rows(b_src[l].T)
        _write_i8(out_dir / f"b-{l + 1}.i8", q_b)
        _write_f32(out_dir / f"b-{l + 1}.scales.f32", b_scales)
        _write_f32(out_dir / f"bias-{l + 1}.f32", biases[l])
    p = out_dir / f"output-w{width}.f32"
    _write_f32(p, out_src)
    mat_files.append(_rel(p))
    q_out, out_scales = quantize_rows(out_src.T)
    _write_i8(out_dir / "out.i8", q_out)
    _write_f32(out_dir / "out.scales.f32", out_scales)

    nodes: list[dict] = [{"op": "INPUT"} for _ in range(layers + 1)]
    state_node = list(range(1, layers + 1))
    state_out: list[int] = []
    u = 0
    for l in range(layers):
        nodes.append({"op": "MAT", "in": [state_node[l], 2 * l]})
        nodes.append({"op": "MAT", "in": [u, 2 * l + 1]})
        nodes.append({"op": "PLUS", "in": [len(nodes) - 2, len(nodes) - 1]})
        nodes.append({"op": "BIAS", "in": [len(nodes) - 1, l]})
        nodes.append({"op": "TANH", "in": [len(nodes) - 1]})
        nodes.append({"op": "PLUS", "in": [u, len(nodes) - 1]})
        state_out.append(len(nodes) - 3)
        u = len(nodes) - 1
    nodes.append({"op": "MAT", "in": [u, 2 * layers]})
    z_node = len(nodes) - 1

    graph = {
        "format": "diffgraph",
        "version": 1,
        "mode": "generate",
        "task": "graphgpt-chat",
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
        "scale": round(scale, 6),
        "state_layers": layers,
        "order": 1,
        "dataset": {
            "task": "graphgpt-chat",
            "n_words": n_words,
            "n_clauses": 1,
            "vectors": _rel(cb_path),
            "n_roles": 0,
            "corpus": "data/dialog/pairs_train.jsonl",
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
            "chat": True,
        },
    }
    _write_json(graph_path, graph)

    vocab_payload = {
        "format": "graphgpt-chat-vocab",
        "version": 1,
        "tokenizer": "word-level: [A-Za-z]+(?:'[A-Za-z]+)?|[.,!?;:]",
        "special_tokens": list(SPECIALS),
        "n_words": n_words,
        "words": vocab.words,
    }
    _write_json(out_dir / "vocab.json", vocab_payload)

    meta = {
        "format": "graphgpt-chat",
        "version": 1,
        "arch": "state",
        "width": width,
        "layers": layers,
        "n_words": n_words,
        "logit_scale": round(scale, 6),
        "quantization": "per-row symmetric int8, scale = max(abs(row)) / 127",
        "special_tokens": list(SPECIALS),
        "vocab": "vocab.json",
        "codebook": "codebook.i8",
        "codebook_scales": "codebook.scales.f32",
        "codebook_norms": "codebook.norms.f32",
        "a_diag": "a-{l}.diag.f32",
        "b": "b-{l}.i8",
        "b_scales": "b-{l}.scales.f32",
        "bias": "bias-{l}.f32",
        "out": "out.i8",
        "out_scales": "out.scales.f32",
        "graph": _rel(graph_path),
    }
    _write_json(out_dir / "meta.json", meta)

    n_params = int(sum(p.numel() for p in model.parameters()))
    _write_json(out_dir / "train.json", {
        "model": "graphgpt-chat",
        "corpus": "data/dialog/pairs_train.jsonl",
        "source": "blended_skill_talk + synthetic",
        "pairs": result.pair_counts,
        **evaluator_config(cfg),
        "n_words": n_words,
        "params": n_params,
        "best": result.best,
        "history": result.history,
        "scale": round(scale, 6),
        "quantization": meta["quantization"],
    })
    return graph


__all__ = [
    "CHAT_DIR", "CHAT_GRAPH", "DEFAULT_BATCH", "DEFAULT_EPOCHS", "DEFAULT_LAYERS",
    "DEMO_PROMPTS", "TRAIN_JSONL", "VAL_JSONL", "VOCAB_PATH", "ChatTrainResult",
    "Example", "encode_pair", "evaluate_batches", "examples_from_rows", "export",
    "greedy_reply", "load_vocab", "make_batches", "quantize_rows", "save_checkpoint",
    "train",
]
