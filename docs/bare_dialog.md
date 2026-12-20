# BARE dialogue stage: semantic codebook and hybrid Graph-GPT chat

This stage applies BARE to BlendedSkillTalk, the same 4,819-dialogue corpus and
11,443-token vocabulary used by the Graph-GPT chat model. It adds three things:

- a PMI + truncated-SVD word codebook for BARE, binarized to 1024-bit
  hypervectors with SimHash;
- K = 8, 12 and 16 dialog context windows with answer-token and full-stream
  next-token tasks;
- a hybrid chat path where BARE returns 16 candidates and the int8 Graph-GPT
  recurrence either reranks them or supplies the token when BARE has no
  candidate.

The held-out answer-token top-1/top-5 targets from the request are 30%/50%.
The measured best is 24.62%/43.44% for the single K=8 semantic model; the
hybrid sweep reaches 25.76%/45.64%. The best held-out top-5 on the larger
full-stream task is 47.19%, with top-1 25.18%. The quality target is not met
and the gap is stated below with the measured constraints.

## Data and tasks

**src/python/bare_dialog_prepare.py** reads the existing files:

- **data/dialog/pairs_train.jsonl**: 34,537 pairs, 30,217 real BlendedSkillTalk
  training pairs and 4,320 synthetic greeting/QA pairs;
- **data/dialog/pairs_val.jsonl**: 1,606 held-out real pairs;
- **results/graphgpt/chat/vocab.json**: 11,443 tokens.

The split is the same dialogue split as Graph-GPT: 4,578 training dialogues and
241 held-out dialogues. The vocabulary starts with `<pad>`, `<bos>`, `<unk>`,
`<eos>`, `<user>`, `<bot>`. A pair is converted to

```text
<bos> <user> user tokens... <bot> answer tokens... <eos>
```

Every next-token row has a left-padded context of K tokens. The `answer` files
contain only bot tokens and `<eos>`; this is the evaluation mask used by the
Graph-GPT chat model. The `stream` files contain every token after `<bos>`.
The prepare script also writes full-dialogue variants that keep earlier turns
inside one sequence, and real-only training files that omit the synthetic
rows.

The prepared task sizes at K=8:

| Task | Train rows | Held-out rows | Unique training associations |
|---|---:|---:|---:|
| answer, isolated pairs | 522,072 | 27,755 | 484,881 |
| stream, isolated pairs | 1,066,707 | 56,951 | 890,942 |
| answer, full dialogues | 463,733 | 26,390 | 461,140 |

The answer unigram baseline is 5.79% top-1 and 20.80% top-5. The Graph-GPT chat
reference on the same answer tokens is 24.11% top-1, perplexity 81.29, and
token F1 0.157 on 1,606 held-out replies.

The large task `*.txt` files are generated intermediates, not source. They are
ignored by git and are recreated by **bare_dialog_prepare.py**; only the script,
the small task metadata and the result reports are tracked. The same rule
applies to the generated `data/bare/` and `data/bare_k8/` task files.

## Semantic codebook without backpropagation

**src/python/bare_semantic.py** builds the codebook in four steps:

1. Take the 30,217 real training pairs only. The synthetic rows and the
   held-out pairs are excluded. The token stream has 1,035,634 tokens.
2. Count symmetric co-occurrence inside a token window. The default window is
   8; the option accepts 5 to 10. With window 8 the matrix has 1,824,511
   non-zero counts.
3. Apply positive PMI with context-distribution smoothing
   `alpha = 0.75`. The PPMI matrix keeps 1,281,180 non-zero entries.
4. Run randomized truncated SVD with rank 512, 32 oversampling columns and 2
   power iterations. Only numpy is used. The top 512 singular values explain
   34.31% of the PPMI Frobenius energy.

The word vectors are `U * S` from the truncated decomposition. The 256- and
512-dimensional versions are saved as **semantic-256.npy** and
**semantic-512.npy**. Each row is centered by the vocabulary mean, scaled to
unit length and projected with a deterministic 1024-bit SimHash matrix. The
centered rows have a bit-probability standard deviation of 0.012, against
0.138 for uncentered rows; centering avoids a few almost-constant bits that
skew the context LSH index.

The binarized codebook is **data/bare_dialog/semantic-512.hv** (1,464,728
bytes including the header) and **semantic-256.hv**. The C++ engine reads it
with:

```powershell
.\src\bare\bare.exe train --codebook semantic `
    --embeddings data\bare_dialog\semantic-256.hv ...
```

The model file stores the codebook for the semantic variants, so evaluation
and generation do not need the embedding file. The continuous embeddings are
not used at inference.

The geometry check over 4,000 random word pairs gives Pearson correlation
-0.719 between embedding cosine and 1024-bit Hamming distance for the 512
dimensional codebook, and -0.742 for the 256 dimensional codebook. Nearest
neighbours include `music -> listen, rock, listening, pop, jazz, genres` and
`happy -> hope, me, proud, bet, sure, glad, lucky, good`; the remaining
neighbours are adjacency-driven, as expected from co-occurrence PMI.

## Multi-step resonance and softmax sampling

The fuzzy query returns stored context cells and their target ids. The default
path scores each target with the counted distance decay and a small unigram
prior. Two optional mechanisms were added:

- Resonance (`--resonance N`, default 1). For each nearest cell, BARE
  reconstructs the stored link `key XOR codebook[target]`, unbinds it with the
  query, bundles the read-outs by bitwise majority, and cleans the bundle
  through the codebook index. The cleaned vector is removed from the bundle
  and the loop repeats for 2 or 3 iterations. Cleaned candidates receive a
  resonance score term controlled by `--resonance-weight`.
- Softmax top-k (`--softmax`). Generation samples the selected top-k with
  `exp((score - max) / T)` instead of `score^(1/T)`. The held-out top-k ranking
  is unchanged because this transform is monotone. It is a sampling option,
  not a quality change.

Resonance does not improve held-out ranking in this task. On the K=8 512
dimensional model with top-m 64, the baseline top-1/top-5 is 24.24%/44.87%;
2 and 3 iterations both give 24.24%/44.48%. The stored target id is already
clean, and the unbound read-out adds context-key noise. The default therefore
remains one iteration, and the option is kept for experiments.

## Large-memory retrieval and speed

The dialogue model has about 485,000 live cells, not the 10,000 cells of the
TinyStories task. The 16 x 15 LSH geometry is heavily clustered on dialogue
contexts: with 484,881 cells it probes a mean of 4,499 cells per query under
the measured configuration (the TinyStories model probed 72). A full query
takes about 150 microseconds and the full semantic256 bench-gen run reaches
4,891 tokens/s. The 8 x 16 geometry reduces the mean to 2,148 cells and the
query to about 61 microseconds; its full bench-gen run reaches 14,768
tokens/s.

Two runtime options reduce the probe cost without retraining:

- `--sketch-top N` stores a 64-bit sketch per LSH bucket entry and keeps the N
  nearest sketches per table before the full 1024-bit Hamming comparison.
- `--sketch-scan N` scans at most N entries per bucket with a stride. This is
  an approximation; the default scans every entry.

The 8 x 16 model with `--sketch-top 8 --sketch-scan 64 --top-m 64` runs at
126,533 tokens/s on the 500-token `bench-gen` run. It gives 22.51%/41.04%
held-out top-1/top-5, against 23.48%/42.24% for the same model without the
sketch prefilter. The 16 x 15 model with `--sketch-top 2 --sketch-scan 64
--top-m 64` runs at 114,151 tokens/s and gives 22.71%/40.16%. Both fast
configurations meet the 100,000 tokens/s target and lose 1 to 3 points of
quality. The full 16 x 15 model gives the best quality and misses the speed
target.

## Held-out results

All numbers are on the held-out answer tokens unless the task is marked as
stream. K is the context window; the codebook is semantic-512 unless marked
word or 256. The full query configuration uses the stored geometry and
`top-m 32` unless noted.

| Configuration | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|
| Unigram baseline | 5.79% | 20.80% | - |
| Graph-GPT chat reference (CPU float reload) | 24.11% | - | - |
| K=8, word codebook, 16 x 15 | 24.17% | 43.15% | 0.3287 |
| K=8, semantic-256, 16 x 15 | 24.62% | 43.44% | 0.3333 |
| K=8, semantic-512, 16 x 15 | 24.26% | 43.51% | 0.3311 |
| K=8, semantic-512, top-m 64 | 24.24% | 44.87% | 0.3377 |
| K=8, semantic-256, top-m 64 | 24.45% | 44.33% | 0.3375 |
| K=12, semantic-512 | 23.16% | 40.37% | 0.3125 |
| K=16, semantic-512 | 21.22% | 35.55% | 0.2840 |
| K=8, full-dialogue context, word | 22.14% | 41.13% | 0.3084 |
| K=8, stream task, word, top-m 32 | 25.90% | 45.95% | 0.3511 |
| K=8, stream task, word, top-m 128 | 25.18% | 47.19% | 0.3550 |

The semantic codebook raises the K=8 answer top-1 from 24.17% to 24.62% with
256 dimensions and top-5 from 43.15% to 43.51% with 512 dimensions. The gain
is small but positive in both directions. The 256 dimensional codebook has the
best top-1, the 512 dimensional codebook has the best top-5 at the same top-m.

K=12 and K=16 lose quality: the longer context creates more unique
associations (486,783 and 487,221 against 484,881 at K=8) and the LSH buckets
become less informative. The full-dialogue variant keeps earlier turns but
loses 2 points, likely because the 8-token window mostly sees the current turn
while the association set becomes more specific.

No held-out configuration reaches 30%/50%. The best single-model answer result
is 24.62%/43.44%; the best top-5 on any measured held-out task is 47.19% on
the stream task. That stream result does not have a matching top-1 above 30%.

## Hybrid chat

**src/cpp/chat.cpp** adds `--hybrid` to the existing Graph-GPT chat mode. Every
answer token follows the same router:

1. The BARE model builds the context from the last K tokens of
   `<bos> <user> ... <bot> ...`.
2. BARE returns up to 16 allowed candidates. The confidence is the top
   candidate score divided by the sum of the 16 candidate scores.
3. If confidence is at or above `--bare-threshold`, BARE's top candidate is
   used.
4. Otherwise Graph-GPT reranks the 16 BARE candidates by its int8 cosine
   score. `--bare-hint` can add a weighted BARE log score.
5. If BARE returns no candidate, Graph-GPT samples from its full vocabulary.

The default model is **results/bare_dialog/model-k8-semantic256.bare**, the
default threshold is 0.20 and the default candidate count is 16. The token
sources are reported per turn. The Graph-GPT model is the same int8 512 x 6
recurrence as in [chat_gpt.md](chat_gpt.md).

The held-out token-level sweep uses 27,755 answer tokens from the same 1,606
validation pairs. With the K=8 semantic-256 BARE model and top-m 32:

| Router | Top-1 | Top-5 | Bare share |
|---|---:|---:|---:|
| BARE only | 24.62% | 43.44% | 100% |
| Graph-GPT rerank of BARE top-16 | 24.29% | 45.50% | 0% |
| Graph-GPT full vocabulary | 23.98% | 44.72% | 0% |
| Hybrid, threshold 0.20 | 25.76% | 45.64% | 32.5% |
| Hybrid, threshold 0.30 | 25.22% | 45.76% | 14.7% |

BARE top-16 recall on this set is 56.28%. The reranker improves top-5 over both
inputs and the router improves top-1 at threshold 0.20. The threshold was
chosen from this validation sweep; the number is not a nested-holdout
estimate. The 8 x 16 fast model with sketch prefilter and threshold 0.20 gives
24.80%/44.38% at the token level.

### Ten-turn demo

The demo uses the first 10 held-out user lines in
**data/bare_dialog/demo10.jsonl**. Replies are compared with the held-out
reference reply by multiset token F1. Decode speed is the engine-reported
`steps / gen_ms` over the 10 turns. The fast mode uses the 8 x 16 semantic
model with `--sketch-top 8 --sketch-scan 64 --top-m 64`.

| Mode | Token F1 | Decode tokens/s | Exact replies | Decode steps | Bare tokens | Graph tokens |
|---|---:|---:|---:|---:|---:|---:|
| Graph-GPT only | 0.1894 | 1,550.7 | 0 | 90 | - | - |
| BARE only | 0.2549 | 1,152.7 | 0 | 138 | 138 | 0 |
| Hybrid, threshold 0.20 | 0.2556 | 908.2 | 0 | 120 | 96 | 24 |
| Hybrid fast | 0.2025 | 1,590.3 | 0 | 83 | 38 | 45 |

The demo sample is small and the references are open-domain conversational
replies. The token F1 is low for all modes, but the BARE and hybrid replies are
usually coherent short sentences, while the Graph-GPT-only replies are more
generic. Two examples from the BARE-only run:

```text
User: That's very interesting. What others things do you like to do as a hobby? I enjoy water skiing.
Bot: I love to cook. I used to do it as a profession but that took the fun out of it.

User: Ahh I used to play deus ex but lately I'm battling quake it's my happy place
Bot: I love the way, but I don't like the cold, but I love the outdoors.
```

The hybrid mode leaves the BARE-confident turns unchanged and reranks the
low-confidence turns. The decode speed is lower than Graph-GPT-only because
each token also performs a BARE query and, on the low-confidence turns, a
candidate rerank.

## Build and run

The BARE engine and the hybrid chat binary are built separately.

```powershell
.\src\bare\build.ps1
.\src\cpp\build.ps1
```

Prepare the dialogue task and the semantic codebooks:

```powershell
.\.venv\Scripts\python.exe src\python\bare_dialog_prepare.py --window 16
.\.venv\Scripts\python.exe src\python\bare_semantic.py --window 8 --rank 512 --dims 256,512
```

Train the primary semantic model and the fast 8 x 16 variant:

```powershell
.\src\bare\bare.exe train --vocab data\bare_dialog\vocab.txt `
    --pairs data\bare_dialog\train_answer_k8.txt `
    --val data\bare_dialog\val_answer_k8.txt `
    --model results\bare_dialog\model-k8-semantic256.bare `
    --json results\bare_dialog\train-k8-semantic256.json `
    --window 8 --context-mode bundle --context-window 8 `
    --codebook semantic --embeddings data\bare_dialog\semantic-256.hv `
    --memory fuzzy --table-mb 128 --shards 64 --seed 42 --decode-limit 0

.\src\bare\bare.exe train --vocab data\bare_dialog\vocab.txt `
    --pairs data\bare_dialog\train_answer_k8.txt `
    --val data\bare_dialog\val_answer_k8.txt `
    --model results\bare_dialog\model-k8-semantic512-t8b16.bare `
    --json results\bare_dialog\train-k8-semantic512-t8b16.json `
    --window 8 --context-mode bundle --context-window 8 `
    --codebook semantic --embeddings data\bare_dialog\semantic-512.hv `
    --memory fuzzy --lsh-tables 8 --lsh-key-bits 16 --table-mb 128 `
    --shards 64 --seed 42 --decode-limit 0
```

Evaluate the full and fast configurations:

```powershell
.\src\bare\bare.exe eval --model results\bare_dialog\model-k8-semantic256.bare `
    --pairs data\bare_dialog\val_answer_k8.txt `
    --json results\bare_dialog\eval-k8-semantic256.json --decode-limit 0
.\src\bare\bare.exe eval --model results\bare_dialog\model-k8-semantic512-t8b16.bare `
    --pairs data\bare_dialog\val_answer_k8.txt `
    --json results\bare_dialog\eval-t8b16-sketch8.json --decode-limit 0 `
    --top-m 64 --sketch-top 8 --sketch-scan 64
.\src\bare\bare.exe bench-gen --model results\bare_dialog\model-k8-semantic512-t8b16.bare `
    --prompt "hello" --tokens 500 --repeats 3 --temperature 0.8 --top-k 5 `
    --top-m 64 --sketch-top 8 --sketch-scan 64 `
    --json results\bare_dialog\bench-fast-sketch8.json
```

Run the hybrid held-out sweep and the 10-turn demo:

```powershell
.\src\cpp\graph_evolve.exe --hybrid-eval data\bare_dialog\val_eval.txt `
    --bare-model results\bare_dialog\model-k8-semantic256.bare `
    --bare-threshold 0.2 --bare-top 16 --bare-top-m 32 `
    --hybrid-out results\bare_dialog\hybrid-eval-semantic256.json
.\src\cpp\graph_evolve.exe --hybrid
.\.venv\Scripts\python.exe src\python\experiments\run_hybrid_demo.py
```

The full suite, including optional retraining, is:

```powershell
.\.venv\Scripts\python.exe src\python\experiments\run_bare_dialog.py
```

**results/bare_dialog/summary.json** collects the task metadata, semantic
codebook report, held-out metrics, speed runs, hybrid sweep and demo. Use
`--skip-train` to re-evaluate the existing model files.

## Limits

- The requested top-1/top-5 target is not met: the best single semantic answer
  model is 24.62%/43.44%, and the best hybrid sweep point is 25.76%/45.64%.
  The best top-5 over all measured held-out tasks is 47.19% on the stream task.
- The full-quality model does not meet 100,000 tokens/s with 485,000 cells.
  The fast sketch configuration meets the speed target but loses 1 to 3 quality
  points. The 16 x 15 LSH buckets are strongly clustered because the context
  bits are dominated by a few recent tokens.
- The semantic gain is small. The model predicts the next token from an
  associative context memory; token similarity does not replace the missing
  recurrence or attention.
- The K sweep selects K=8. Longer windows add unique contexts faster than they
  add useful evidence. The full-dialogue context variant is worse than the
  isolated-pair task on the same data.
- Multi-step resonance and softmax sampling are implemented and measured, but
  they do not raise held-out top-k accuracy. The default remains single-step
  scoring and `score^(1/T)` sampling.
- The hybrid evaluation and the demo live on the same held-out validation set
  that was used for the threshold sweep. The demo has 10 turns and low token
  F1; it is a qualitative check, not a general chatbot benchmark.
- The hybrid language model is still the single-turn Graph-GPT recurrence.
  BARE candidates are restricted to its 11,443-token word vocabulary. Unknown
  input words become `<unk>`.
- The semantic embeddings come from real training pairs only. Synthetic pairs
  and the validation split are excluded from the co-occurrence matrix.
- Model files are native little-endian dumps. Version 3 adds semantic
  codebooks and LSH/resonance fields; version 1 and 2 files still load.

## Files

- **src/python/bare_dialog_prepare.py**: BlendedSkillTalk answer/stream and
  full-dialogue task files, vocabulary, splits, baselines and demo rows.
- **src/python/bare_semantic.py**: co-occurrence, PPMI, randomized SVD,
  SimHash hypervectors, geometry report and nearest-neighbour check.
- **src/python/experiments/run_bare_dialog.py**: full dialogue suite and
  **results/bare_dialog/summary.json** writer.
- **src/python/experiments/run_hybrid_demo.py**: 10-turn Graph-GPT, BARE-only,
  hybrid and fast-hybrid comparison.
- **src/bare/model.cpp**, **src/bare/model.h**: semantic codebook loading and
  saving, resonance scoring, softmax sampling, model version 3.
- **src/bare/fuzzy.cpp**, **src/bare/fuzzy.h**: 64-bit sketch prefilter,
  candidate cap, and scan limits for large memories.
- **src/bare/main.cpp**: `--codebook semantic`, `--embeddings`, `--resonance`,
  `--softmax`, `--sketch-top`, `--sketch-scan` and runtime evaluation overrides.
- **src/cpp/chat.cpp**, **src/cpp/options.h**, **src/cpp/main.cpp**,
  **src/cpp/print.cpp**: hybrid mode, router, held-out sweep and demo output.
- **src/cpp/build.ps1**, **src/cpp/Makefile**, **src/cpp/CMakeLists.txt**:
  link the BARE sources into **graph_evolve**.
- **data/bare_dialog/**: **vocab.txt**, K-specific task files, **val_eval.txt**,
  **demo10.jsonl**, **semantic-*.hv**, **semantic-*.npy** and
  **semantic-meta.json**.
- **results/bare_dialog/**: models, per-run JSON files, **summary.json**,
  demo text and hybrid evaluation outputs.
