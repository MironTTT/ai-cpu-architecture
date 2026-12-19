# BARE fuzzy/VSA stage: soft associative context

The exact BARE prototype in [bare.md](bare.md) addresses a context with a hash
tag. A held-out context that differs by one token misses the table, and the
prototype reaches only 16.12% held-out top-1 and 22.46% top-5 on its 10k-pair
TinyStories task. This stage keeps the 1024-bit hypervector unit and the local
count update, and replaces exact addressing with a composite context, an
optional subword codebook, nearest-context resonance and a sliding-history
generator.

The new memory is single-threaded. The exact table remains available for the
original bigram task and for the locality and thread benchmarks in
[bare.md](bare.md).

## What changed

- **Composite context.** A context is built from the last K tokens, K in 4 to
  8. Each token vector is rotated by its role, multiplied by a recency weight
  and combined by bitwise majority.
- **Subword codebook.** The default codebook still gives every token an
  independent vector. The character codebook builds a word vector from the
  majority bundle of its character trigram vectors.
- **Fuzzy memory.** Cells store the full context hypervector, the target id and
  the count. A multi-table LSH index over context keys generates candidates,
  which are ranked by full Hamming distance. Soft scores use a distance decay
  and a small unigram prior.
- **Sparse updates.** An update inserts or increments the exact association and
  also increments up to four nearest same-target cells within a 384-bit radius.
- **History generation.** The generator carries the last window of tokens. It
  rebuilds the composite context on every step and never falls back to the
  two-token bigram during generation.

## Context encoding

For a window of K tokens with weights `w[0..K-1]`, the context bit is:

```text
ctx[b] = 1 if sum_i w[i] * bit(rot(codebook[t-K+1+i], i*389)) > sum_i w[i] / 2
```

Rotation is a cyclic left rotation of the 1024-bit string. The default weights
are `[1, ..., 1, 2, 4]`, so the newest token has four units of weight, the
previous token has two, and older tokens have one. For K = 8 the weights are
`1,1,1,1,1,1,2,4`. Ties resolve to zero.

Majority bundling is used instead of XOR superposition because XOR is the
binding operation, not a similarity-preserving superposition. Replacing one
token in an XOR context randomizes roughly half of the 1024 bits, so contexts
that share K-1 tokens are no closer than unrelated contexts. The measured K = 8
XOR variant reaches 9.48% held-out top-1 and 26.64% top-5, barely above the
unigram top-5 baseline of 25.56%. The majority bundle reaches 20.74% top-1 and
42.34% top-5.

The context mode is selected with `--context-mode bundle`. The XOR mode is kept
as a comparison baseline. The exact mode keeps the hash-addressed table and
uses the last `--context-window` tokens.

## Character codebook

The `--codebook char` option pads a token with `<` and `>`, takes all character
n-grams of order `--char-n` (default 3), maps each n-gram deterministically to a
hypervector from the model seed and a hash of the n-gram, and forms the word
vector by bitwise majority. Repeated n-grams inside a word count more than once.
The vector is generated once at model init or load, so no extra matrix or
embedding table is stored.

The character codebook gives graded similarity to words that share substrings,
which the word codebook does not. On this 10k-pair split it does not improve the
held-out target quality: top-1 is 19.80% and top-5 is 42.06%, compared with
20.74% and 42.34% for the word codebook. It does increase the number of LSH
candidates because more contexts are near each other in Hamming space.

## Fuzzy memory and soft resonance

A fuzzy cell stores:

- the 1024-bit context key;
- a 16-bit target id;
- a 16-bit count;
- an entry in each context LSH table.

The link is implicit. BARE defines the link as `key XOR codebook[target]`. The
Hamming distance between a query and a stored key equals the distance between
`link XOR query` and the target vector, because XOR is an isometry. The fuzzy
path therefore verifies a candidate with `hamming(query, key) <= maxDist`
instead of storing a second 128-byte link and decoding it through the target
codebook. The exact path keeps the stored link and the target-codebook decode.

The context index has 12 tables of 13 selected bits by default. A query probes
every table, deduplicates cell ids, computes the full Hamming distance to each
candidate and keeps the nearest `--top-m` cells, default 32. A 4 MB fuzzy memory
with these index settings holds 20,658 cells. The primary model uses 9,889
cells for 10,000 training pairs.

Each candidate cell contributes:

```text
score += count * exp(-beta * hamming(query, key))
```

The score is aggregated per target. The engine adds
`priorScale * log(unigram[target] + 1)` to the targets in the top
`--prior-top` unigram list and to the targets found by the LSH query. Defaults
are `beta = 0.02`, `priorScale = 0.01` and `priorTop = 16`. Sampling uses
`score^(1/T)`, with `T = 0` selecting the top candidate.

The exact path read a context tag, so every lookup was exact. The fuzzy path
uses the stored key vectors and full Hamming distance. In the primary model the
LSH query sees 35 candidate cells per token on the validation pairs. The exact
association `(context, target)` is present for only 1.32% of the held-out pairs,
so the held-out ranking is driven by near contexts rather than exact matches.
The evaluation reports this exact-association recall separately.

## Sparse associative update

`update()` performs two operations:

1. Find the nearest cells through the same LSH query. Increment the exact
   `(context, target)` cell if it exists, otherwise insert it.
2. Increment up to `--neighbors` same-target cells whose Hamming distance is at
   most `--radius` bits. The defaults are 4 neighbors and 384 bits.

The exact cell counts once toward the neighbor limit. The primary training run
inserted 9,889 cells and applied 17,045 cell increments. Of those, 10,000 are
the mandatory insert or exact-repeat increment and 7,045 are additional
same-target neighbor increments. The exact cell was already present for 111
pairs.

The sparse update does not change the held-out top-5 on this split by a
measurable amount. With `--neighbors 1`, 4 and 8 the top-5 rates are 42.36%,
42.34% and 42.54%; top-1 is 20.78%, 20.74% and 20.62%. The nearest cells
dominate the soft score, and incrementing non-exact cells changes their counts
only slightly. The option is kept because it is the requested distributed
update and because it makes the write path explicit; the default can be set to
1 when update throughput matters more than this mechanism.

## Generation

Generation keeps a ring of the last `window` tokens. For every step it calls
`contextVector()` on that ring, queries the fuzzy memory, ranks the soft
candidates, verifies the resonance threshold with `--max-dist` and samples with
the requested temperature. The ring is advanced after each generated token.
The two-token bigram is never substituted for the K-token context, including
when the prompt is shorter than K (the history is padded with `<bos>`).

A recorded prompt `once upon a time` with temperature 0.8, top-k 5, 40 tokens
and seed 42:

```text
He had a little girl named lily. She was so excited! She wanted to play with a smile and said, lily was very sad that he liked to the store to see who wanted to play
```

A greedy run from `in and` with 30 tokens and `--ignore-eos`:

```text
Said, he was so happy and said, the little girl named lily. She was so happy and said, you, but she was very happy and
```

The text is grammatical in short spans and repeats phrases. It is not a general
language model; the 10k-pair memory is small.

## Build and run

Requirements are the same as in [bare.md](bare.md): MSVC or g++, Python for the
task files and runners, and a CPU with AVX2 for the fast hypervector path.

```powershell
.\src\bare\build.ps1
.\.venv\Scripts\python.exe src\python\bare_prepare.py --window 8 --out data\bare_k8 `
    --pairs 10000 --val-pairs 5000 --vocab-size 4096 --min-count 3 --seed 42
```

Train the primary model. The defaults for the fuzzy memory are 12 LSH tables,
13 key bits, 4 neighbors, radius 384, top-m 32, beta 0.02, prior scale 0.01,
prior top 16 and a 512-bit generation acceptance threshold. The context mode
and codebook must be selected explicitly.

```powershell
.\src\bare\bare.exe train --vocab data\bare_k8\vocab.txt `
    --pairs data\bare_k8\train.txt --val data\bare_k8\val.txt `
    --model results\bare_fuzzy\model-k8-word.bare `
    --json results\bare_fuzzy\train-k8-word.json `
    --window 8 --context-mode bundle --context-window 8 `
    --weights 1,1,1,1,1,1,2,4 --codebook word --memory fuzzy `
    --table-mb 4 --seed 42 --decode-limit 0
```

Evaluate, generate and measure:

```powershell
.\src\bare\bare.exe eval --model results\bare_fuzzy\model-k8-word.bare `
    --pairs data\bare_k8\val.txt --json results\bare_fuzzy\eval.json
.\src\bare\bare.exe generate --model results\bare_fuzzy\model-k8-word.bare `
    --prompt "once upon a time" --tokens 40 --temperature 0.8 --top-k 5 `
    --seed 42 --json results\bare_fuzzy\generate.json
.\src\bare\bare.exe bench-gen --model results\bare_fuzzy\model-k8-word.bare `
    --prompt "once upon a time" --tokens 500 --repeats 5 `
    --temperature 0.8 --top-k 5 --json results\bare_fuzzy\bench-gen.json
.\src\bare\bare.exe fuzzy-latency --model results\bare_fuzzy\model-k8-word.bare `
    --pairs data\bare_k8\val.txt --queries 1000 --repeats 7 `
    --out results\bare_fuzzy\latency.json
```

The codebook LSH noise test can be run with the model's index settings or with
an explicit override:

```powershell
.\src\bare\bare.exe codebook --model results\bare_fuzzy\model-k8-word.bare `
    --queries 512 --out results\bare_fuzzy\codebook-word-32x12.json
.\src\bare\bare.exe codebook --model results\bare_fuzzy\model-k8-word.bare `
    --queries 512 --tables 64 --key-bits 10 `
    --out results\bare_fuzzy\codebook-word-64x10.json
```

The full suite builds the 8-token task, trains all variants, runs the
codebook noise test, generation, latency and an independently sampled
validation file:

```powershell
.\.venv\Scripts\python.exe src\python\experiments\run_bare_fuzzy.py
```

It writes **results/bare_fuzzy/summary.json** and the per-run JSON files. The
auxiliary scripts **src/python/experiments/bare_fuzzy_probe.py** and
**bare_fuzzy_index_probe.py** compare context weights and retrieval options in
numpy. **bare_independent_val.py** resamples validation rows with the same
vocabulary and story split using seed 123.

## Measurements

Machine: Intel Core i5-11400H, 6 cores, 16 GB DDR4-3200, Windows 11, MSVC
19.43, `/O2`, AVX2 kernels. The task is the 8-token-window TinyStories split:
10,000 training pairs and 5,000 validation pairs, vocabulary 3,624. The context
is the last K tokens of each 8-token row.

### Held-out quality

`top-1` and `top-5` use the sorted soft candidates, with the target id as a
deterministic tie-break. `updates/s` is the training update loop only, including
context encoding, LSH lookup and the sparse update. `bigram-exact` is the exact
memory trained on the last two tokens of the same 8-token rows.

| Model | Top-1 | Top-5 | MRR | Updates/s |
|---|---:|---:|---:|---:|
| Unigram baseline | 8.40% | 25.56% | 0.1692 | - |
| Exact bigram, same rows | 13.74% | 20.52% | 0.1670 | 6,554,798 |
| Fuzzy K=8, word, 12 tables | 20.74% | 42.34% | 0.3002 | 250,490 |
| Fuzzy K=6, word codebook | 20.68% | 43.68% | 0.3050 | 189,518 |
| Fuzzy K=4, word codebook | 20.90% | 43.78% | 0.3080 | 195,424 |
| Fuzzy K=8, char codebook | 19.80% | 42.06% | 0.2941 | 168,604 |
| Fuzzy K=8, XOR context | 9.48% | 26.64% | 0.1727 | 1,188,820 |
| Fuzzy K=8, 8 LSH tables | 20.12% | 41.20% | 0.2921 | 359,293 |
| Fuzzy K=8, 32 LSH tables | 21.14% | 43.78% | 0.3084 | 143,892 |
| Fuzzy K=8, 1 neighbor | 20.78% | 42.36% | 0.3007 | 314,186 |
| Fuzzy K=8, 8 neighbors | 20.62% | 42.54% | 0.2998 | 308,570 |

The unigram MRR is computed from the same training counts. The exact
bigram row is the same task and row sample with `--context-mode exact
--context-window 2`. The old 2-token split in [bare.md](bare.md) remains at
16.12% top-1 and 22.46% top-5, with 60.4% exact context coverage; that number is
not directly comparable because its 5,000 validation rows are a different
sample.

On the independently sampled validation file (**val_seed123.txt**, 5,000 rows,
same vocabulary and story split, different row shuffle) the primary fuzzy model
reaches 20.80% top-1 and 41.54% top-5, against 13.04% and 19.48% for the exact
bigram and 7.74% and 24.84% for the unigram baseline. The result therefore is
not specific to the original validation sample. It is still not a nested
holdout: the context weights, beta, prior scale and LSH table count were chosen
while looking at the original validation file.

The recurrent Graph-GPT stage in [graph_gpt.md](graph_gpt.md) reports 29.44%
top-1 on its two-word TinyStories task (different split and window). The fuzzy
BARE top-1 closes the gap from the exact bigram value (13.74% on this row
sample) to 20.74%, and remains 8.70 percentage points below that recurrent
reference. Top-5 BARE is 42.34%; no comparable recurrent top-5 number is
recorded for that stage.

### Codebook LSH noise

The test flips independent bits of a copied codebook vector and decodes it with
the hash index and with a linear full-Hamming scan. The linear scan always
returns the nearest concept. `cand` is the average number of concepts examined
by the hash index. The default index is 32 tables of 12 bits; the high-noise
variant is 64 tables of 10 bits. The codebook is 3,624 concepts.

| Bit flips | Word 32x12 recall | Word 32x12 cand | Word 64x10 recall | Word 64x10 cand | Char 32x12 recall | Char 64x10 recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.000 | 60.0 | 1.000 | 291.1 | 1.000 | 1.000 |
| 1% | 1.000 | 56.4 | 1.000 | 285.0 | 1.000 | 1.000 |
| 2% | 1.000 | 53.3 | 1.000 | 279.1 | 1.000 | 1.000 |
| 5% | 1.000 | 45.9 | 1.000 | 264.9 | 1.000 | 1.000 |
| 10% | 0.998 | 37.3 | 1.000 | 248.7 | 0.998 | 1.000 |
| 20% | 0.873 | 30.5 | 0.994 | 233.0 | 0.873 | 0.994 |
| 30% | 0.336 | 28.3 | 0.814 | 228.3 | 0.336 | 0.814 |

The 8-table, 12-bit index from [bare.md](bare.md) reaches 43.4% recall at 20%
noise. The default 32x12 index raises that to 87.3% at 20% and 99.8% at 10%.
The 64x10 option raises 20% recall to 99.4% and 30% recall to 81.4%, at the cost
of 291 candidates per query. At 30% noise the 32x12 index still misses two
thirds of the true concepts; the linear scan remains exact at all tested rates.
The word and character codebooks have the same hash recall; the character
codebook produces more candidates because its vectors share n-gram components.

Hash search for 512 exact queries takes 1,225.6 ns per query with the word 32x12
index and 4,573.2 ns with the 64x10 index, against 20,850.6 ns and 21,252.1 ns
for the linear scan. The character index takes 1,555.9 ns (32x12) and
5,872.7 ns (64x10), against 21,082.6 ns and 21,092.2 ns linear. These noise
tests cover the target-vector codebook, not bit flips in the 1024-bit context
key.

### Speed and latency

The generation speed is a warmed cache-resident run with a 4 MB fuzzy memory.
The latency breakdown is from `fuzzy-latency` on 1,000 validation contexts,
median of 7 repeats, and excludes sampling.

| Measurement | Value |
|---|---:|
| `contextVector()` | 516 ns |
| LSH query, top-m 32 | 3,680 ns |
| Soft query including LSH and scoring | 4,822 ns |
| Context plus soft query, no sampling | 5,495 ns (181,970 tokens/s) |
| Warmed `bench-gen`, link verification | 154,174 tokens/s (6.5 us/token) |
| Warmed `bench-gen`, no verification | 148,155 tokens/s |
| Cold 40-token generation | 74,405 tokens/s |
| Training update loop | 250,490 pairs/s |
| 8 LSH tables, warmed generation | 185,793 tokens/s |
| 32 LSH tables, warmed generation | 74,705 tokens/s |
| Character codebook, warmed generation | 101,174 tokens/s |

Repeated runs of the same binary varied between 143,000 and 154,000 tokens/s
for the warmed word model. The 32-table model has better held-out quality
(21.14% top-1, 43.78% top-5) but falls below 100,000 tokens/s. The default 12
tables and 13 key bits were chosen to keep the warmed generation above 100,000
tokens/s with margin while retaining most of the quality. The 8-table model is
faster (185,793 tokens/s) but loses about 1.1 points of top-5. The cold 40-token
call is below 100,000 tokens/s. The character-codebook variant is near the
threshold; the final suite recorded 101,174 tokens/s, while an earlier run on
the same binary recorded 82,414 tokens/s. The training loop is 0.040 seconds
for 10,000 pairs; the exact bigram loop is 0.0015 seconds, so the soft path
costs about 26 times more per update.

## Limits

- The fuzzy path is single-threaded. It has no sharded lock or owned-shard
  scaling; the threading result in [bare.md](bare.md) applies to the exact
  table only.
- Retrieval is approximate. LSH can miss the nearest cells; the 32-table run
  gains about 0.4 points of top-1 and 1.4 points of top-5 over the default 12
  tables at roughly half the warmed generation speed.
- The 4 MB memory has a 20,658-cell limit. A larger context set needs a larger
  table, and the working set leaves L3 once the key and index arrays grow.
- The sparse update did not improve held-out top-5 on this split. It is part of
  the design and is measured, but the current model gains no quality from it.
- The character codebook is not better than the word codebook on this split. It
  is a separate representation option, not an improvement claim.
- Hyperparameters were tuned on the validation rows. The independent validation
  file confirms the direction of the gain, but a separate tuning split is
  needed for an unbiased estimate.
- The codebook noise test is not a context-noise test. The context LSH path has
  no additional error-correcting index; a noisy context will reduce table hits
  in the same way as the codebook test at high flip rates.
- The model has no recurrence, attention or backpropagation. It is a local
  associative memory plus a recency-weighted context. Its top-1 remains below
  the 29.44% recurrent Graph-GPT reference on the earlier task.
- The model file is a native little-endian dump. Version 2 adds the fuzzy
  geometry and context parameters; version 1 files still load as the exact
  word-codebook model.

## Files

- **src/bare/fuzzy.h**, **src/bare/fuzzy.cpp**: fuzzy cell store, context LSH
  index, candidate query and sparse update.
- **src/bare/model.h**, **src/bare/model.cpp**: composite context encoding,
  character codebook, soft scoring, generation and version 2 model file.
- **src/bare/main.cpp**: train, eval, generate, probe, codebook and fuzzy
  latency commands and the new model options.
- **src/bare/bench.h**, **src/bare/bench.cpp**: codebook noise overrides and
  `fuzzy-latency`.
- **src/bare/build.ps1**: adds **fuzzy.cpp** to the build.
- **src/python/experiments/run_bare_fuzzy.py**: the full fuzzy suite and
  **results/bare_fuzzy/summary.json** writer.
- **src/python/experiments/bare_fuzzy_probe.py**: numpy comparison of context
  weights, codebooks and soft scoring.
- **src/python/experiments/bare_fuzzy_index_probe.py**: numpy comparison of
  exhaustive retrieval, postings and LSH tables.
- **src/python/experiments/bare_independent_val.py**: independent validation
  sample with the fixed vocabulary.
- **data/bare_k8/**: 8-token task files, metadata and **val_seed123.txt**.
- **results/bare_fuzzy/**: models, per-run JSON files, independent validation
  and **summary.json**.
