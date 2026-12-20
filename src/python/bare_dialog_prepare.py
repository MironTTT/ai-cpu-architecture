"""Prepare BlendedSkillTalk next-token pairs for BARE and the hybrid chat.

The dialogue corpus and the 11,443-token vocabulary are the same files used by
the Graph-GPT chat model.  Every user/bot pair becomes a token sequence

    <bos> <user> ... <bot> answer ... <eos>

and BARE rows are ``(context_oldest..context_newest) -> next token`` with a
left-padded context of K tokens.  Two target sets are written:

* ``answer``: only bot tokens and <eos> (the Graph-GPT chat evaluation mask);
* ``stream``: every token after <bos>.

The answer split is the one used for the reported held-out top-1/top-5.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from diffgraph.graphgpt import tokenize  # noqa: E402
from diffgraph.dialog_data import dialogue_turns  # noqa: E402

PAD, BOS, UNK, EOS, USER, BOT = 0, 1, 2, 3, 4, 5
MAX_TURN_TOKENS = 80
MAX_DIALOGUES = 4819


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_vocab(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["words"])


def padded_context(prefix: list[int], target_pos: int, window: int) -> tuple[int, ...]:
    # K left pads keep short prompts and early answer tokens reachable.
    start = target_pos - window
    if start >= 0:
        return tuple(prefix[start:target_pos])
    return (BOS,) * (-start) + tuple(prefix[:target_pos])


def build_rows(pairs: list[dict], index: dict[str, int], window: int,
               target_mode: str) -> list[tuple[tuple[int, ...], int]]:
    rows: list[tuple[tuple[int, ...], int]] = []
    for row in pairs:
        user = [index.get(t, UNK) for t in tokenize(row["user"])]
        bot = [index.get(t, UNK) for t in tokenize(row["bot"])]
        seq = [BOS, USER] + user + [BOT] + bot + [EOS]
        answer_start = 2 + len(user) + 1
        if target_mode == "answer":
            positions = range(answer_start, len(seq))
        else:
            positions = range(1, len(seq))
        for pos in positions:
            target = seq[pos]
            ctx = padded_context(seq, pos, window)
            # The pair file stores exactly window ids; the context is left-padded.
            rows.append((ctx, target))
    return rows


def dialogue_sequences_from_parquet(parquet: Path, index: dict[str, int],
                                    train: bool) -> list[tuple[list[int], set[int]]]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()[:MAX_DIALOGUES]
    n_val = max(1, int(round(len(rows) * 0.05)))
    split = rows[:-n_val] if train else rows[-n_val:]
    out: list[tuple[list[int], set[int]]] = []
    for row in split:
        seq = [BOS]
        targets: set[int] = set()
        turns = dialogue_turns(row)
        for i in range(0, len(turns) - 1, 2):
            user = [index.get(t, UNK) for t in tokenize(turns[i])]
            bot = [index.get(t, UNK) for t in tokenize(turns[i + 1])]
            if not user or not bot or len(user) > MAX_TURN_TOKENS or len(bot) > MAX_TURN_TOKENS:
                continue
            seq.extend([USER] + user + [BOT])
            start = len(seq)
            seq.extend(bot)
            targets.update(range(start, len(seq)))
        if len(seq) > 1:
            targets.add(len(seq))  # final EOS
            seq.append(EOS)
            out.append((seq, targets))
    return out


def build_dialogue_rows(seqs: list[tuple[list[int], set[int]]], window: int,
                        target_mode: str) -> list[tuple[tuple[int, ...], int]]:
    rows: list[tuple[tuple[int, ...], int]] = []
    for seq, answer_targets in seqs:
        for pos in range(1, len(seq)):
            if target_mode == "answer" and pos not in answer_targets:
                continue
            rows.append((padded_context(seq, pos, window), seq[pos]))
    return rows


def write_pairs(path: Path, window: int, rows: list[tuple[tuple[int, ...], int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{window} {len(rows)}\n")
        for ctx, target in rows:
            handle.write(" ".join(map(str, (*ctx, target))) + "\n")


def write_windows(path: Path, pairs: list[dict], index: dict[str, int], window: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{len(pairs)}\n")
        for row in pairs:
            user = [index.get(t, UNK) for t in tokenize(row["user"])]
            bot = [index.get(t, UNK) for t in tokenize(row["bot"])] + [EOS]
            ids = user + bot
            handle.write(f"{len(user)} {len(bot)} " + " ".join(map(str, ids)) + "\n")


def baselines(train_rows: list[tuple[tuple[int, ...], int]],
              val_rows: list[tuple[tuple[int, ...], int]]) -> dict:
    unigram = collections.Counter(target for _, target in train_rows)
    ranked = [t for t, _ in sorted(unigram.items(), key=lambda kv: (-kv[1], kv[0]))]
    top1_set = set(ranked[:1])
    top5_set = set(ranked[:5])
    val_targets = [target for _, target in val_rows]
    top1 = sum(1 for t in val_targets if t in top1_set) / max(1, len(val_targets))
    top5 = sum(1 for t in val_targets if t in top5_set) / max(1, len(val_targets))
    return {"top1": round(top1, 6), "top5": round(top5, 6),
            "train_targets": sum(unigram.values()), "val_targets": len(val_targets)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "bare_dialog"))
    parser.add_argument("--vocab-json",
                        default=str(ROOT / "results" / "graphgpt" / "chat" / "vocab.json"))
    parser.add_argument("--train", default=str(ROOT / "data" / "dialog" / "pairs_train.jsonl"))
    parser.add_argument("--val", default=str(ROOT / "data" / "dialog" / "pairs_val.jsonl"))
    parser.add_argument("--parquet",
                        default=str(ROOT / "data" / "dialog" / "bst-train.parquet"))
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--windows", default="8,12,16")
    parser.add_argument("--demo-count", type=int, default=10)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    words = load_vocab(Path(args.vocab_json))
    allowed = {"<pad>", "<bos>", "<unk>", "<eos>", "<user>", "<bot>"}
    if len(words) < 4 or words[:4] != ["<pad>", "<bos>", "<unk>", "<eos>"]:
        raise SystemExit("vocabulary must start with the BARE special tokens")
    index = {w: i for i, w in enumerate(words)}

    train_pairs = read_jsonl(Path(args.train))
    train_pairs_real = [r for r in train_pairs if r.get("source") == "bst"]
    val_pairs = read_jsonl(Path(args.val))
    train_dialogues = dialogue_sequences_from_parquet(Path(args.parquet), index, True)
    val_dialogues = dialogue_sequences_from_parquet(Path(args.parquet), index, False)

    with (out / "vocab.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{len(words)}\n")
        for word in words:
            handle.write(word + "\n")

    windows = [int(x) for x in args.windows.split(",") if x.strip()]
    if args.window not in windows:
        windows.append(args.window)
    meta: dict = {
        "source": "data/dialog/pairs_train.jsonl and data/dialog/pairs_val.jsonl",
        "source_note": "BlendedSkillTalk train split, 4,819 dialogues; same split and "
                       "11,443-token vocabulary as Graph-GPT chat",
        "vocab_size": len(words),
        "special_ids": {"pad": PAD, "bos": BOS, "unk": UNK, "eos": EOS,
                        "user": USER, "bot": BOT},
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "train_real": sum(1 for r in train_pairs if r.get("source") == "bst"),
        "train_synthetic": sum(1 for r in train_pairs if r.get("source") == "synthetic"),
        "tasks": {},
    }
    for window in windows:
        train_answer = build_rows(train_pairs, index, window, "answer")
        val_answer = build_rows(val_pairs, index, window, "answer")
        train_stream = build_rows(train_pairs, index, window, "stream")
        val_stream = build_rows(val_pairs, index, window, "stream")
        write_pairs(out / f"train_answer_k{window}.txt", window, train_answer)
        write_pairs(out / f"val_answer_k{window}.txt", window, val_answer)
        write_pairs(out / f"train_stream_k{window}.txt", window, train_stream)
        write_pairs(out / f"val_stream_k{window}.txt", window, val_stream)
        write_pairs(out / f"train_answer_real_k{window}.txt", window,
                    build_rows(train_pairs_real, index, window, "answer"))
        write_pairs(out / f"train_stream_real_k{window}.txt", window,
                    build_rows(train_pairs_real, index, window, "stream"))
        train_dialogue_answer = build_dialogue_rows(train_dialogues, window, "answer")
        val_dialogue_answer = build_dialogue_rows(val_dialogues, window, "answer")
        train_dialogue_stream = build_dialogue_rows(train_dialogues, window, "stream")
        val_dialogue_stream = build_dialogue_rows(val_dialogues, window, "stream")
        write_pairs(out / f"train_dialogue_answer_k{window}.txt", window, train_dialogue_answer)
        write_pairs(out / f"val_dialogue_answer_k{window}.txt", window, val_dialogue_answer)
        write_pairs(out / f"train_dialogue_stream_k{window}.txt", window, train_dialogue_stream)
        write_pairs(out / f"val_dialogue_stream_k{window}.txt", window, val_dialogue_stream)
        meta["tasks"][str(window)] = {
            "train_answer_rows": len(train_answer),
            "val_answer_rows": len(val_answer),
            "train_stream_rows": len(train_stream),
            "val_stream_rows": len(val_stream),
            "unique_answer_contexts_train": len({c for c, _ in train_answer}),
            "unique_answer_associations_train": len(set(train_answer)),
            "unique_stream_contexts_train": len({c for c, _ in train_stream}),
            "unique_stream_associations_train": len(set(train_stream)),
            "unigram_answer": baselines(train_answer, val_answer),
            "unigram_stream": baselines(train_stream, val_stream),
            "train_dialogues": len(train_dialogues),
            "val_dialogues": len(val_dialogues),
            "train_dialogue_answer_rows": len(train_dialogue_answer),
            "val_dialogue_answer_rows": len(val_dialogue_answer),
            "unique_dialogue_answer_contexts_train": len({c for c, _ in train_dialogue_answer}),
            "unique_dialogue_answer_associations_train": len(set(train_dialogue_answer)),
            "unigram_dialogue_answer": baselines(train_dialogue_answer, val_dialogue_answer),
            "unigram_dialogue_stream": baselines(train_dialogue_stream,
                                                 val_dialogue_stream),
        }

    # The primary task uses the requested window.
    for mode in ("answer", "stream"):
        write_pairs(out / f"train_{mode}.txt", args.window,
                    build_rows(train_pairs, index, args.window, mode))
        write_pairs(out / f"val_{mode}.txt", args.window,
                    build_rows(val_pairs, index, args.window, mode))
    for mode in ("answer", "stream"):
        write_pairs(out / f"train_dialogue_{mode}.txt", args.window,
                    build_dialogue_rows(train_dialogues, args.window, mode))
        write_pairs(out / f"val_dialogue_{mode}.txt", args.window,
                    build_dialogue_rows(val_dialogues, args.window, mode))

    # Hybrid evaluator input: prompt ids and answer ids (answer ends with EOS).
    write_windows(out / "val_eval.txt", val_pairs, index, args.window)
    write_windows(out / "train_eval.txt", train_pairs, index, args.window)

    demo = val_pairs[: args.demo_count]
    with (out / "demo10.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in demo:
            handle.write(json.dumps({"user": row["user"], "bot": row["bot"]},
                                    ensure_ascii=False) + "\n")

    meta["primary_window"] = args.window
    meta["reference"] = {
        "graphgpt_chat_val_top1": 0.2411,
        "graphgpt_chat_perplexity": 81.29,
        "graphgpt_chat_heldout_token_f1": 0.157,
        "note": "Graph-GPT stage-10 recurrence, answer tokens and <eos>, same split",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    task = meta["tasks"][str(args.window)]
    print(f"[dialog-prepare] vocab={len(words)} window={args.window} "
          f"train_answer={task['train_answer_rows']} val_answer={task['val_answer_rows']} "
          f"uni_top1={task['unigram_answer']['top1']} uni_top5={task['unigram_answer']['top5']} "
          f"unique_assoc={task['unique_answer_associations_train']}")


if __name__ == "__main__":
    main()
