"""Dialogue corpus preparation for Graph-GPT chat.

BlendedSkillTalk stores one record as three concatenated alternating sections:
``previous_utterance``, ``free_messages`` and ``guided_messages``. Every even
turn is the user and every odd turn is the assistant, so a record of 2 + 2N
turns yields N user/bot pairs.

The synthetic greeting pairs are training data only. The C++ chat engine never
reads this file; it samples every answer from the trained model.
"""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .graphgpt import PROJECT_ROOT, tokenize

DATA_DIR = PROJECT_ROOT / "data" / "dialog"
BST_TRAIN = DATA_DIR / "bst-train.parquet"
BST_URL = ("https://huggingface.co/datasets/blended_skill_talk/resolve/main/"
           "data/train-00000-of-00001.parquet")

PAD, BOS, UNK, EOS, USER, BOT = 0, 1, 2, 3, 4, 5
SPECIALS = ("<pad>", "<bos>", "<unk>", "<eos>", "<user>", "<bot>")

MAX_TURN_TOKENS = 80
MAX_DIALOGUES = 4819
VAL_FRAC = 0.05
MIN_COUNT = 2
MAX_WORDS = 15000

# (prompts, answer, repetitions). Required demo prompts are repeated more than
# the paraphrases so the model learns their exact wording reliably.
SYNTHETIC_GROUPS: list[tuple[list[str], str, int]] = [
    (["Hello", "Hi", "Hey", "Hello there", "Hi there", "Good morning",
      "Good afternoon", "Good evening"], "Hello! How are you?", 60),
    (["How are you?", "How are you doing?", "How are you today?",
      "How is it going?", "How do you feel?", "Are you okay?",
      "Are you all right?", "How are things?", "How are you feeling?"],
     "I am fine, thank you.", 60),
    (["What games do you know?", "What games do you like?",
      "What games do you play?", "Which games do you know?",
      "Do you know any games?", "Tell me about games.",
      "Do you know any good games?", "Do you know video games?"],
     "I know chess, football, and video games.", 60),
    (["Tell me about yourself.", "Tell me about yourself", "Describe yourself.",
      "What are you?", "What kind of assistant are you?"],
     "I am an AI assistant.", 60),
    (["What is your name?", "What's your name?", "Whats your name?",
      "Who are you?", "Do you have a name?", "May I know your name?"],
     "My name is GraphBot.", 60),
    (["What can you do?", "What can you help me with?", "How can you help me?",
      "What are your skills?"], "I am an AI assistant.", 40),
    (["Do you know chess?", "Do you know football?", "Do you like games?",
      "Do you play video games?", "What is your favorite game?",
      "What is your favorite sport?"],
     "I know chess, football, and video games.", 40),
    (["Thank you.", "Thanks.", "Thanks a lot.", "Thank you very much."],
     "You are welcome.", 40),
    (["Goodbye.", "Bye.", "See you later.", "See you soon."], "Goodbye.", 40),
    (["Good night.", "Good night!"], "Good night.", 40),
    (["Nice to meet you.", "Nice to meet you!"], "Nice to meet you too.", 40),
    (["Do you like music?", "Do you like to listen to music?"],
     "Yes, I like music.", 40),
    (["Do you like to read?", "Do you like books?"], "Yes, I like to read.", 40),
    (["Where do you live?", "Where are you from?"],
     "I live on your computer.", 40),
    (["Are you human?", "Are you a robot?", "Are you a person?"],
     "No, I am an AI assistant.", 40),
    (["Do you sleep?"], "No, I do not sleep.", 40),
    (["Do you eat?", "Do you eat food?"], "No, I do not eat food.", 40),
    (["What is your favorite color?", "What color do you like?"],
     "My favorite color is blue.", 40),
    (["What is your favorite food?", "What food do you like?"],
     "I do not eat food.", 40),
    (["What time is it?", "What is the weather today?",
      "Do you know the weather?"], "I do not know.", 40),
    (["How old are you?"], "I do not know my age.", 40),
    (["Can you help me?", "Please help me."], "Yes, I can help you.", 40),
    (["What do you like?", "Do you like talking with me?", "Do you love me?"],
     "I like talking with you.", 40),
    (["Tell me a joke.", "Do you know any jokes?"],
     "I do not know any jokes.", 40),
    (["Have a nice day.", "Have a good day."], "Thank you, you too.", 40),
    (["What is two plus two?", "What is 2 plus 2?"],
     "Two plus two is four.", 30),
    (["Are you there?", "Can you hear me?"], "Yes, I am here.", 30),
]


@dataclass
class DialogueStats:
    dialogues_total: int
    dialogues_train: int
    dialogues_val: int
    pairs_real_train: int
    pairs_real_val: int
    pairs_synthetic: int
    tokens_train: int
    tokens_val: int
    vocab: int
    min_count: int
    max_words: int
    coverage_val: float
    skipped_pairs: int


def download_bst(path: Path = BST_TRAIN) -> Path:
    """Fetch the single train parquet used by this task."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(BST_URL, path)
    return path


def dialogue_turns(row: dict) -> list[str]:
    """A BST record as one alternating conversation starting with the user."""
    turns: list[str] = []
    for key in ("previous_utterance", "free_messages", "guided_messages"):
        value = row.get(key) or []
        turns.extend(value)
    return turns


def extract_pairs(turns: list[str], skipped: list[int]) -> list[tuple[str, str]]:
    """Even turns are the user, odd turns are the assistant."""
    pairs: list[tuple[str, str]] = []
    for i in range(0, len(turns) - 1, 2):
        user, bot = turns[i], turns[i + 1]
        utoks, btoks = tokenize(user), tokenize(bot)
        if not utoks or not btoks:
            skipped[0] += 1
            continue
        if len(utoks) > MAX_TURN_TOKENS or len(btoks) > MAX_TURN_TOKENS:
            skipped[0] += 1
            continue
        pairs.append((user, bot))
    return pairs


def synthetic_pairs() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for prompts, answer, repeat in SYNTHETIC_GROUPS:
        for prompt in prompts:
            out.extend([(prompt, answer)] * repeat)
    return out


def build_vocab(pairs: list[tuple[str, str]], min_count: int = MIN_COUNT,
                max_words: int = MAX_WORDS) -> tuple[list[str], Counter]:
    counts: Counter = Counter()
    for user, bot in pairs:
        counts.update(tokenize(user))
        counts.update(tokenize(bot))
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    words = list(SPECIALS)
    for tok, n in ranked:
        if n < min_count or len(words) >= max_words:
            break
        words.append(tok)
    return words, counts


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def prepare(max_dialogues: int = MAX_DIALOGUES, val_frac: float = VAL_FRAC,
            min_count: int = MIN_COUNT, max_words: int = MAX_WORDS,
            out_dir: Path = DATA_DIR, vocab_path: Path | None = None) -> DialogueStats:
    """Build JSONL train/validation pairs and the chat vocabulary."""
    import pyarrow.parquet as pq

    table = pq.read_table(download_bst())
    rows = table.to_pylist()[:max_dialogues]
    if not rows:
        raise ValueError("BlendedSkillTalk train split is empty")

    n_val = max(1, int(round(len(rows) * val_frac)))
    train_rows = rows[:-n_val]
    val_rows = rows[-n_val:]

    skipped = [0]
    real_train: list[tuple[str, str]] = []
    for row in train_rows:
        real_train.extend(extract_pairs(dialogue_turns(row), skipped))
    real_val: list[tuple[str, str]] = []
    for row in val_rows:
        real_val.extend(extract_pairs(dialogue_turns(row), skipped))

    synthetic = synthetic_pairs()
    train_rows_out = [{"user": u, "bot": b, "source": "bst"} for u, b in real_train]
    train_rows_out += [{"user": u, "bot": b, "source": "synthetic"}
                       for u, b in synthetic]
    val_rows_out = [{"user": u, "bot": b, "source": "bst"} for u, b in real_val]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "pairs_train.jsonl", train_rows_out)
    write_jsonl(out_dir / "pairs_val.jsonl", val_rows_out)
    with (out_dir / "corpus.txt").open("w", encoding="utf-8") as f:
        for row in train_rows_out:
            user = " ".join(row["user"].split())
            bot = " ".join(row["bot"].split())
            f.write(f"User: {user}\nBot: {bot} <EOS>\n\n")

    vocab, counts = build_vocab(list(zip(
        [r["user"] for r in train_rows_out],
        [r["bot"] for r in train_rows_out])), min_count=min_count,
        max_words=max_words)
    index = set(vocab)
    val_tokens = [t for u, b in real_val for t in tokenize(u) + tokenize(b)]
    coverage = sum(1 for t in val_tokens if t in index) / max(len(val_tokens), 1)
    tokens_train = sum(len(tokenize(u)) + len(tokenize(b))
                       for u, b in [(r["user"], r["bot"]) for r in train_rows_out])
    tokens_val = len(val_tokens)

    vocab_path = vocab_path or (PROJECT_ROOT / "results" / "graphgpt" / "chat"
                                / "vocab.json")
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_payload = {
        "format": "graphgpt-chat-vocab",
        "version": 1,
        "tokenizer": "word-level: [A-Za-z]+(?:'[A-Za-z]+)?|[.,!?;:]",
        "special_tokens": list(SPECIALS),
        "n_words": len(vocab),
        "min_count": min_count,
        "max_words": max_words,
        "words": vocab,
    }
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False, indent=2)
                          + "\n", encoding="utf-8")

    stats = DialogueStats(
        dialogues_total=len(rows), dialogues_train=len(train_rows),
        dialogues_val=len(val_rows), pairs_real_train=len(real_train),
        pairs_real_val=len(real_val), pairs_synthetic=len(synthetic),
        tokens_train=tokens_train, tokens_val=tokens_val, vocab=len(vocab),
        min_count=min_count, max_words=max_words, coverage_val=round(coverage, 5),
        skipped_pairs=skipped[0])
    (out_dir / "stats.json").write_text(
        json.dumps(stats.__dict__, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return stats


__all__ = [
    "BOT", "BOS", "BST_TRAIN", "BST_URL", "DATA_DIR", "EOS", "MAX_DIALOGUES",
    "MAX_TURN_TOKENS", "MAX_WORDS", "MIN_COUNT", "PAD", "SPECIALS", "UNK",
    "USER", "VAL_FRAC", "DialogueStats", "build_vocab", "dialogue_turns",
    "download_bst", "extract_pairs", "prepare", "read_jsonl", "synthetic_pairs",
    "write_jsonl",
]
