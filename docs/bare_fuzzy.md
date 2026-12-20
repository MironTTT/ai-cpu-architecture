# BARE fuzzy/VSA stage: soft associative context

The exact BARE prototype in [bare.md](bare.md) addresses a context with a hash
tag. A held-out context that differs by one token misses the table, and the
prototype reaches only 16.12% held-out top-1 and 22.46% top-5 on its 10k-pair
TinyStories task. This stage keeps the 1024-bit hypervector unit and the local
count update, and replaces exact addressing with a composite context, an
optional subword codebook, nearest-context resonance and a sliding-history
generator.

The optimized primary model reaches 21.26% held-out top-1 and 42.38% top-5 on
the 8-token split, with a mean of 76 LSH candidates per query. Warmed
generation runs at 516,209 tokens/s (1.94 us/token), and the exact-cell
training loop runs at 843,419 pairs/s. The hot path uses a contiguous
LSH index, batched Hamming ranking with AVX-512 VPOPCNTDQ or AVX2, BMI2 PEXT key
extraction, a precomputed role-vector table, fixed-point resonance scores and a
generation path that samples only the chosen top-k. Sparse neighbor updates are
off by default.

The new memory is single-threaded. The exact table remains available for the
original bigram task and for the locality and thread benchmarks in
[bare.md](bare.md). The dialogue extension, with a PMI+SVD semantic codebook,
multi-step resonance, a large BlendedSkillTalk memory and the Graph-GPT
reranker, is documented in [bare_dialog.md](bare_dialog.md).

## What changed

- **Composite context.** A context is built from the last K tokens, K in 4 to
  8. Each token vector is rotated by its role, multiplied by a recency weight
  and combined by bitwise majority. Role rotation is precomputed into a role
  codebook, so a context step only reads vectors and runs bitwise majority.
- **Subword codebook.** The default codebook still gives every token an
  independent vector. The character codebook builds a word vector from the
  majority bundle of its character trigram vectors.
- **Fuzzy memory.** Cells store the full context hypervector, the target id and
  the count. A multi-table LSH index over context keys generates candidates,
  which are ranked by full Hamming distance. Soft scores use a fixed-point
  distance-decay table and a small unigram prior.
- **Sparse updates.** The default is `--neighbors 1`: an update inserts or
  increments only the exact `(context, target)` cell. Setting `--neighbors N`
  with `N > 1` enables the optional distributed sparse update.
- **History generation.** The generator carries the last window of tokens. It
  builds the composite context from the role table, queries the fuzzy memory,
  ranks and filters the soft candidates, samples only the selected top-k and
  never falls back to the two-token bigram during generation.
- **Contiguous LSH index.** After training, the per-table linked lists are
  flattened into CSR bucket arrays for the query path. The linked index remains
  available for sparse updates.
- **Batched ranking.** Keys are extracted in one PEXT pass, candidate ids are
  deduplicated with a word-bitset, and all Hamming distances are computed in one
  batch while the query vector stays in registers. The AVX-512 path uses
  `vpopcntq` over two 512-bit vectors; AVX2 uses a nibble lookup kernel; the
  scalar fallback uses a 16-word SWAR loop without per-bit branches.
- **Fixed-point soft scores.** The distance table stores
  `round(exp(-beta * dist) * 2^24)` as a 32-bit integer. The prior is stored on
  the same scale. Hot aggregation never calls `exp()`; the top-k sample
  converts the selected fixed-point scores back to doubles.
- **Fused generation.** The generation path aggregates resonance scores for the
  memory hits and prior candidates, filters disallowed and low-resonance
  entries, keeps a sorted top-k and samples with `score^(1/T)` only for those
  entries. It does not build or sort the 64-entry evaluation candidate list.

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
unigram top-5 baseline of 25.56%. The majority bundle reaches 21.26% top-1 and
42.38% top-5.

The context mode is selected with `--context-mode bundle`. The XOR mode is kept
as a comparison baseline. The exact mode keeps the hash-addressed table and
uses the last `--context-window` tokens.

`contextVector()` reads the role codebook at `[position * vocab + token]`. For
the primary K = 8 weights, the six unit-weight bits, the 2-weight bit and the
4-weight bit are compressed with bitwise carry-save adders and compared with
the threshold 7 by one AND/OR expression per 64-bit word. This path is used when
the weights exactly match the default `[1,1,1,1,1,1,2,4]`. Other weight choices
use the general bit-sliced sum.

## Character codebook

The `--codebook char` option pads a token with `<` and `>`, takes all character
n-grams of order `--char-n` (default 3), maps each n-gram deterministically to a
hypervector from the model seed and a hash of the n-gram, and forms the word
vector by bitwise majority. Repeated n-grams inside a word count more than once.
The vector is generated once at model init or load, so no extra matrix or
embedding table is stored.

The character codebook gives graded similarity to words that share substrings,
which the word codebook does not. On this 10k-pair split it does not improve the
held-out target quality: under the primary 16 x 15 index, top-1 is 19.54% and
top-5 is 41.82%, compared with 21.26% and 42.38% for the word codebook. It does
increase the number of LSH candidates because more contexts are near each other
in Hamming space.

## Fuzzy memory and soft resonance

A fuzzy cell stores:

- the 1024-bit context key;
- a 16-bit target id and a 16-bit count packed into one 32-bit word;
- an entry in each context LSH table.

The link is implicit. BARE defines the link as `key XOR codebook[target]`. The
Hamming distance between a query and a stored key equals the distance between
`link XOR query` and the target vector, because XOR is an isometry. The fuzzy
path therefore verifies a candidate with `hamming(query, key) <= maxDist`
instead of storing a second 128-byte link and decoding it through the target
codebook. The exact path keeps the stored link and the target-codebook decode.

The context index defaults to 16 tables of 15 selected bits. A query probes
every table, deduplicates cell ids with a bitset, computes the full Hamming
distance to each candidate and keeps the nearest `--top-m` cells, default 32.
Cells tied at the cutoff distance are included, so the returned set can be
slightly larger than 32 when distances tie. With a 4 MB requested fuzzy memory
the index geometry holds 10,485 cells; the primary model uses 9,889 cells for
10,000 training pairs. Its reported fuzzy-memory footprint, including the CSR
bucket arrays and seen bitset, is 6,884,416 bytes.

The LSH query is split into three hot stages. Key extraction uses one PEXT pass
per table when BMI2 is available; the fallback uses the sorted selected bit
positions directly. Bucket scans write unique cell ids into a preallocated id
buffer without a branch on duplicates. Hamming distances are computed by one
batched kernel call. The top-m cutoff is found from a 16-bit histogram of the
1024 possible distances without moving candidate records; output records are
created only for cells at or below the cutoff. The query output order is
unspecified; callers that need distance order sort the small result.

Each candidate cell contributes:

```text
score += count * exp(-beta * hamming(query, key))
```

The score is aggregated per target and stored as a fixed-point integer on a
`2^24` scale. The engine adds `priorScale * log(unigram[target] + 1)` to the
targets in the top `--prior-top` unigram list and to the targets found by the
LSH query. Defaults are `beta = 0.02`, `priorScale = 0.01` and `priorTop = 16`.
Sampling uses `score^(1/T)`, with `T = 0` selecting the top candidate. The
evaluation path still sorts the soft candidate list; the generation path keeps
only the top-k after filtering.

The exact path read a context tag, so every lookup was exact. The fuzzy path
uses the stored key vectors and full Hamming distance. In the primary model the
LSH query sees a mean of 76.0 candidate cells per validation token and 14
candidates on the last query. The exact association `(context, target)` is
present for only 1.32% of the held-out pairs, so the held-out ranking is driven
by near contexts rather than exact matches. The evaluation reports this
exact-association recall separately.

## Sparse associative update

`update()` has two modes:

1. With `neighbors <= 1` (the default), find the exact
   `(context, target)` cell through the linked LSH index. Increment it if it
   exists, otherwise insert it. This is the exact-cell update only.
2. With `--neighbors N`, `N > 1`, increment up to `N` same-target cells whose
   Hamming distance is at most `--radius` bits. The defaults for this optional
   mode are 384 bits. The exact cell counts once toward the limit.

The primary training run with the default `neighbors = 1` inserted 9,889 cells
and applied exactly 10,000 increments. Of those, 111 pairs hit an existing exact
cell. The optional sparse run with `--neighbors 8` applied 20,185 increments and
reached 20.50% top-1 and 42.44% top-5, against 21.26% and 42.38% for the default
exact-cell update. Sparse updates therefore did not add held-out quality in the
measured run while increasing the write work: the update loop runs at 843,419
pairs/s by default and 379,780 pairs/s with `neighbors = 8`. The previous
four-neighbor default ran at 250,490 pairs/s before the hot-path changes.

The sparse update remains available for the distributed-update experiment. The
shift in the default keeps the common training path exact and faster.

## Generation

Generation keeps a ring of the last `window` tokens. For every step it calls
`contextVector()` on that ring, queries the fuzzy memory, aggregates the
fixed-point soft scores, filters the allowed targets and resonance threshold,
then samples the selected top-k. The ring is advanced after each generated
token. The two-token bigram is never substituted for the K-token context,
including when the prompt is shorter than K (the history is padded with `<bos>`).

A recorded prompt `once upon a time` with temperature 0.8, top-k 5, 36 tokens
and seed 42 stops at `<eos>`:

```text
She went, the grass and she was so happy and said. He looked the little girl named lily. She loved to play with her mom, but it was the mommy.
```

A greedy run from `in and` with 30 tokens and `--ignore-eos`:

```text
Said, no, lily was a little girl named lily. She loved to play with his toy cars. They all the way, lily. She was
```

The text is grammatical in short spans and repeats phrases. It is not a general
language model; the 10k-pair memory is small.

## Build and run

Requirements are the same as in [bare.md](bare.md): MSVC or g++, Python for the
task files and runners, and a CPU with AVX2 for the fast hypervector path.
`hv_avx512.cpp` is compiled with AVX-512 VPOPCNTDQ when the compiler accepts the
flags and falls back to a scalar stub otherwise; the kernel is selected at
runtime. PEXT key extraction is selected at runtime when BMI2 is available.
`--scalar` forces the scalar hypervector kernels and disables the vector and
PEXT dispatch. The default context LSH geometry is 16 tables of 15 bits,
`--neighbors 1`, `--top-m 32`, `--beta 0.02`, `--prior 0.01`,
`--prior-top 16` and a 512-bit generation acceptance threshold.

```powershell
.\src\bare\build.ps1
.\src\bare\bare.exe selftest
.\src\bare\bare.exe selftest --scalar
```

Prepare the 8-token task (when the data files are not present):

```powershell
.\.venv\Scripts\python.exe src\python\bare_prepare.py --window 8 --out data\bare_k8 `
    --pairs 10000 --val-pairs 5000 --vocab-size 4096 --min-count 3 --seed 42
```

Train the primary model. The default geometry is the tuned 16 x 15 index and
the default update is exact-cell only.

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

The full suite builds the 8-token task, trains all variants, runs the codebook
noise test, generation, latency and an independently sampled validation file:

```powershell
.\.venv\Scripts\python.exe src\python\experiments\run_bare_fuzzy.py
```

It writes **results/bare_fuzzy/summary.json** and the per-run JSON files. The
auxiliary scripts **src/python/experiments/bare_fuzzy_probe.py** and
**bare_fuzzy_index_probe.py** compare context weights and retrieval options in
numpy. **bare_independent_val.py** resamples validation rows with the same
vocabulary and story split using seed 123. **bare_fuzzy_sweep.py** trains a
disk-backed temporary set of LSH geometries and writes
**results/bare_fuzzy/geometry.json** with held-out quality, mean candidate
count, pipeline latency and warmed generation speed for each geometry.

## Measurements

Machine: Intel Core i5-11400H, 6 cores, 16 GB DDR4-3200, Windows 11, MSVC
19.43, `/O2`, AVX2 and AVX-512 VPOPCNTDQ kernels. The task is the 8-token-window
TinyStories split: 10,000 training pairs and 5,000 validation pairs, vocabulary
3,624. The context is the last K tokens of each 8-token row. The primary model
uses the default 16 x 15 LSH index with exact-cell updates. Warmed generation
is measured by `bench-gen` over 2,500 tokens after its warmup call; a single
cold `generate` call is reported separately.

### Held-out quality

`top-1` and `top-5` use the sorted soft candidates, with the target id as a
deterministic tie-break. `updates/s` is the training update loop only, including
context encoding, LSH lookup and the update. `bigram-exact` is the exact
memory trained on the last two tokens of the same 8-token rows.

| Model | Top-1 | Top-5 | MRR | Updates/s |
|---|---:|---:|---:|---:|
| Unigram baseline | 8.40% | 25.56% | 0.1692 | - |
| Exact bigram, same rows | 13.74% | 20.52% | 0.1670 | 7,909,515 |
| Fuzzy K=8, word, 16 x 15, exact-cell | 21.26% | 42.38% | 0.3034 | 843,419 |
| Fuzzy K=6, word codebook | 21.24% | 43.92% | 0.3103 | 568,634 |
| Fuzzy K=4, word codebook | 21.28% | 44.04% | 0.3118 | 436,935 |
| Fuzzy K=8, char codebook | 19.54% | 41.82% | 0.2919 | 720,565 |
| Fuzzy K=8, XOR context | 9.48% | 26.64% | 0.1722 | 1,371,629 |
| Fuzzy K=8, 8 tables, 13 bits | 20.20% | 41.22% | 0.2921 | 1,545,547 |
| Fuzzy K=8, 32 tables, 13 bits | 21.56% | 43.86% | 0.3115 | 338,199 |
| Fuzzy K=8, 1 neighbor | 21.26% | 42.38% | 0.3034 | 857,309 |
| Fuzzy K=8, 8 neighbors | 20.50% | 42.44% | 0.2989 | 379,780 |

The unigram MRR is computed from the same training counts. The exact bigram row
is the same task and row sample with `--context-mode exact --context-window 2`.
The old 2-token split in [bare.md](bare.md) remains at 16.12% top-1 and 22.46%
top-5, with 60.4% exact context coverage; that number is not directly comparable
because its 5,000 validation rows are a different sample.

On the independently sampled validation file (**val_seed123.txt**, 5,000 rows,
same vocabulary and story split, different row shuffle) the primary fuzzy model
reaches 20.54% top-1 and 41.06% top-5, against 13.04% and 19.48% for the exact
bigram and 7.74% and 24.84% for the unigram baseline. The result is not specific
to the original validation sample. It is still not a nested holdout: the
context weights, beta, prior scale, LSH geometry and table count were chosen
while looking at the original validation file.

The recurrent Graph-GPT stage in [graph_gpt.md](graph_gpt.md) reports 29.44%
top-1 on its two-word TinyStories task (different split and window). The fuzzy
BARE K=8 primary value is 21.26%; it closes the gap from the exact bigram value
(13.74%) but remains 8.18 percentage points below that recurrent reference.

### LSH geometry sweep

The sweep fixes K=8, the word codebook, exact-cell updates, top-m 32, beta 0.02
and prior 0.01. Each row is one trained model. `cand` is the mean number of
unique cells probed by the LSH query over 500 validation contexts; `warm` is one
`bench-gen` run over 900 tokens.

| Tables | Bits | Top-1 | Top-5 | Mean cand | Pipeline ns | Warm tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15 | 19.46% | 40.66% | 38.90 | 1,063.2 | 685,244 |
| 12 | 14 | 20.52% | 42.16% | 70.39 | 1,534.0 | 540,184 |
| 16 | 15 | 21.26% | 42.38% | 72.19 | 1,483.8 | 477,834 |
| 12 | 13 | 20.82% | 42.50% | 90.96 | 1,766.8 | 438,297 |
| 16 | 14 | 21.08% | 42.90% | 89.04 | 1,730.2 | 441,479 |
| 16 | 13 | 21.00% | 43.22% | 111.88 | 2,039.0 | 407,498 |
| 8 | 13 | 20.20% | 41.22% | 64.70 | 1,410.2 | 535,906 |

The geometry tradeoff is not monotonic in table count. More tables recover
quality but increase the mean candidate count; more selected bits reduce
candidates but lower recall. The selected 16 x 15 point keeps 21.26% top-1 and
42.38% top-5 at 72 to 76 mean candidates and is faster than the 16 x 13 and
12 x 13 points on the final build. The 8 x 15 point is the fastest in this
sweep (685,244 tokens/s) but loses 1.8 points of top-1 and 1.7 points of top-5.

### Codebook LSH noise

The test flips independent bits of a copied codebook vector and decodes it with
the hash index and with a linear full-Hamming scan. The linear scan always
returns the nearest concept. `cand` is the average number of concepts examined
by the hash index. The default codebook index is 32 tables of 12 bits; the
high-noise variant is 64 tables of 10 bits. The codebook is 3,624 concepts.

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
noise. The default 32x12 codebook index raises that to 87.3% at 20% and 99.8%
at 10%. The 64x10 option raises 20% recall to 99.4% and 30% recall to 81.4%, at
the cost of 291 candidates per query. At 30% noise the 32x12 index still misses
two thirds of the true concepts; the linear scan remains exact at all tested
rates. The word and character codebooks have the same hash recall; the
character codebook produces more candidates because its vectors share n-gram
components.

Hash search for 512 exact queries takes 966 ns per query with the word 32x12
index and 3,437 ns with the 64x10 index, against 12,580 ns and 13,086 ns for the
linear scan. The character index takes 1,199 ns (32x12) and 4,198 ns (64x10),
against 12,926 ns and 13,025 ns linear. These noise tests cover the target-vector
codebook, not bit flips in the 1024-bit context key.

### Speed and latency

The component measurements are from `fuzzy-latency` on 1,000 validation contexts,
median of 7 repeats. The warmed generation value is `bench-gen` over 2,500
tokens after its warmup call. The stage split in the next table is from a
separate fenced-RDTSC instrumented build of the same query and generation path;
the tick calls add a small per-token overhead, so the stage values sum slightly
above the uninstrumented total.

| Measurement | Value |
|---|---:|
| `contextVector()` | 39.2 ns |
| LSH query, top-m 32, mean 76.0 candidates | 789.1 ns |
| Soft query including LSH, scoring and prior | 1,515.4 ns |
| Context plus soft query, no sampling | 1,591.3 ns (628,417 tokens/s) |
| Warmed `bench-gen`, link verification | 516,209 tokens/s (1.94 us/token) |
| Warmed `bench-gen`, no verification | 535,653 tokens/s |
| Cold 36-token `generate`, stops at EOS | 302,775 tokens/s |
| Training update loop, exact-cell | 843,419 pairs/s |
| 8 LSH tables (13 bits), warmed generation | 587,710 tokens/s |
| 32 LSH tables (13 bits), warmed generation | 291,739 tokens/s |
| Character codebook, warmed generation | 398,667 tokens/s |

The warmed generation path splits as follows (microseconds per token,
instrumented build):

| Stage | us/token |
|---|---:|
| Context assembly | 0.13 |
| LSH key extraction, bucket scan and dedup | 0.60 |
| Batched Hamming ranking | 0.20 |
| Top-m cutoff and output records | 0.34 |
| Soft score aggregation and prior | 0.24 |
| Target filter and top-k selection | 0.28 |
| Temperature sampling | 0.11 |
| Generation loop and emit | 0.07 |
| Instrumented total | 1.97 |

The instrumented generation total is 508,688 tokens/s. The uninstrumented
binary records 516,209 tokens/s in the same run configuration. The evaluation
path has a longer per-query soft stage because it keeps the full sorted soft
list: its fuzzy query is 0.87 us, scoring and prior 0.36 us and sort 0.38 us in
the same instrumented build.

Repeated runs of the uninstrumented binary on this machine varied between
about 450,000 and 540,000 tokens/s for the warmed primary model, depending on
background load and clock state. The 32-table model has better held-out quality
(21.56% top-1, 43.86% top-5 at 13 bits) but falls below 300,000 tokens/s. The
default 16 x 15 geometry was chosen to keep warmed generation above 450,000
tokens/s with a held-out quality margin while retaining a 4 MB requested
memory budget. The cold 36-token call stops at EOS and includes the first-call
cache and allocator state; it is not a steady-state rate.

### Before and after

The before column is the previously recorded primary configuration: 12 tables
of 13 bits with the four-neighbor sparse update, AVX2-only Hamming and a
per-token full soft sort. The after column is the current primary configuration:
16 tables of 15 bits, exact-cell updates, AVX-512 VPOPCNTDQ when available, PEXT
key extraction, contiguous LSH buckets, fixed-point scores and fused generation.
The change combines hot-path work with the geometry and update-default change.

| Metric | Before | After |
|---|---:|---:|
| Held-out top-1 / top-5 | 20.74% / 42.34% | 21.26% / 42.38% |
| Warmed `bench-gen` | 154,174 tokens/s | 516,209 tokens/s |
| Warmed us/token | 6.49 | 1.94 |
| Context assembly | 516 ns | 39.2 ns |
| LSH query | 3,680 ns | 789.1 ns |
| Soft query | 4,822 ns | 1,515.4 ns |
| Context plus soft query | 5,495 ns | 1,591.3 ns |
| Cold 40-token `generate` | 74,405 tokens/s | 302,775 tokens/s (36 tokens, EOS) |
| Training update loop | 250,490 pairs/s | 843,419 pairs/s |
| Mean LSH candidates | not reported (last-query value 35) | 76.0 |
| Held-out MRR | 0.3002 | 0.3034 |

The cold before and after rows use the same `generate` command and prompt, but
the after model stops at EOS after 36 tokens, while the before model produced
40 tokens. The warmed rows are the steady-state measurements after warmup.

## Limits

- The fuzzy path is single-threaded. It has no sharded lock or owned-shard
  scaling; the threading result in [bare.md](bare.md) applies to the exact
  table only.
- Retrieval is approximate. LSH can miss the nearest cells; the 32-table 13-bit
  run gains about 0.3 points of top-1 and 1.5 points of top-5 over the 16 x 15
  primary at roughly half the warmed generation speed.
- The 4 MB requested fuzzy memory with the default 16 x 15 index has a 10,485
  cell limit, and the primary model uses 9,889 cells. The reported fuzzy memory
  is 6,884,416 bytes including the auxiliary CSR and bitset arrays.
  A larger context set needs a larger table, and the working set leaves L3 once
  the key and index arrays grow.
- The sparse update did not improve held-out top-5 on this split. It is kept
  behind `--neighbors` and measured, but the default now uses the exact cell
  only.
- The context step reads K precomputed role vectors and runs the specialized
  bitwise majority each token. It does not keep an incremental per-bit
  accumulator across window shifts; the measured assembly cost is 39 ns, and
  the history ring is still rotated over token ids.
- The default 16 x 15 geometry reduces the cell capacity of a 4 MB fuzzy
  memory relative to the old 12 x 13 geometry. Increase `--table-mb` for tasks
  with more than about 10,000 distinct cells.
- The character codebook is not better than the word codebook on this split. It
  is a separate representation option, not an improvement claim.
- Hyperparameters, LSH geometry and the update default were tuned on the
  validation rows. The independent validation file confirms the direction of
  the gain, but a separate tuning split is needed for an unbiased estimate.
- The AVX-512 VPOPCNTDQ and BMI2 PEXT paths are runtime-selected. On a CPU
  without those features the engine falls back to the AVX2 nibble-popcount and
  scalar bit-extraction paths; the measured speed then reflects the fallback.
- The codebook noise test is not a context-noise test. The context LSH path has
  no additional error-correcting index; a noisy context will reduce table hits
  in the same way as the codebook test at high flip rates.
- The model has no recurrence, attention or backpropagation. It is a local
  associative memory plus a recency-weighted context. Its top-1 remains below
  the 29.44% recurrent Graph-GPT reference on the earlier task.
- The model file is a native little-endian dump. Version 2 adds the fuzzy
  geometry and context parameters; version 1 files still load as the exact
  word-codebook model. The optimized query path does not change the file
  format.

## Files

- **src/bare/fuzzy.h**, **src/bare/fuzzy.cpp**: fuzzy cell store, contiguous
  LSH bucket index, batched candidate query, histogram top-m cutoff, bitset
  deduplication, PEXT key groups and sparse update.
- **src/bare/model.h**, **src/bare/model.cpp**: composite context encoding,
  precomputed role codebook, character codebook, fixed-point soft scoring,
  fused generation and version 2 model file.
- **src/bare/hv.h**, **src/bare/hv.cpp**, **src/bare/hv_avx2.cpp**,
  **src/bare/hv_avx512.cpp**: scalar and AVX2 kernels, AVX-512 VPOPCNTDQ
  Hamming kernels, runtime backend selection, batched Hamming and PEXT key
  extraction.
- **src/bare/main.cpp**: train, eval, generate, probe, codebook, fuzzy-latency
  and bench-gen commands and the model options.
- **src/bare/bench.h**, **src/bare/bench.cpp**: codebook noise overrides,
  `fuzzy-latency` with mean candidate count, and generation benchmarks.
- **src/bare/build.ps1**: adds **hv_avx512.cpp** and the AVX-512 fallback
  compile path.
- **src/python/experiments/run_bare_fuzzy.py**: the full fuzzy suite and
  **results/bare_fuzzy/summary.json** writer.
- **src/python/experiments/bare_fuzzy_sweep.py**: LSH geometry sweep and
  **results/bare_fuzzy/geometry.json** writer.
- **src/python/experiments/bare_fuzzy_probe.py**: numpy comparison of context
  weights, codebooks and soft scoring.
- **src/python/experiments/bare_fuzzy_index_probe.py**: numpy comparison of
  exhaustive retrieval, postings and LSH tables.
- **src/python/experiments/bare_independent_val.py**: independent validation
  sample with the fixed vocabulary.
- **data/bare_k8/**: 8-token task files, metadata and **val_seed123.txt**.
- **results/bare_fuzzy/**: models, per-run JSON files, independent validation,
  **geometry.json** and **summary.json**.
