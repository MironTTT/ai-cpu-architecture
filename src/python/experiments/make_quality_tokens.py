"""Write a 500-position validation token sequence for cachebench --mode quality.

The vocabulary is rebuilt from the training split with the same settings as
stage 10 and checked against the exported codebook metadata. Positions are
taken from the held-out stories, starting at <bos>.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "python"))

from diffgraph.graphgpt import BOS, EOS, Vocabulary, load_corpus  # noqa: E402

N_POSITIONS = 500


def main() -> None:
    stories = load_corpus(PROJECT_ROOT / "data" / "graphgpt" / "corpus.txt")
    n_val = max(1, int(len(stories) * 0.05))
    train_stories, val_stories = stories[:-n_val], stories[-n_val:]
    vocab = Vocabulary.build(train_stories, max_words=4096, min_count=3)

    meta_path = PROJECT_ROOT / "results" / "graphgpt" / "deep" / "codebook-w512.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if vocab.words != meta["words"]:
        raise SystemExit("rebuilt vocabulary does not match the exported codebook")

    ids: list[int] = []
    for story in val_stories:
        seq = [BOS] + vocab.encode(story) + [EOS]
        ids.extend(seq)
        if len(ids) >= N_POSITIONS + 1:
            break
    ids = ids[: N_POSITIONS + 1]

    out_path = PROJECT_ROOT / "results" / "cachebench" / "val_tokens.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(str(i) for i in ids) + "\n", encoding="utf-8")
    special = sum(1 for i in ids[1:] if i in (0, 1, 2))
    print(f"[quality-tokens] vocab={len(vocab)} positions={len(ids) - 1} "
          f"special_targets={special} out={out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
