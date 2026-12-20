# BARE: bitwise associative RAM engine (prototype)

BARE is a CPU-only prototype that replaces the dense recurrent model with
1024-bit binary hypervectors and an associative table in RAM. Learning is a
local count update on a matching bucket. Inference reads a small number of
cache lines, unbinds a link, and decodes a target through a hash codebook. There
is no backpropagation, optimizer state, float matrix, or stored activation.

The prototype was built to test the claim that the useful unit of memory can be
a bit mask and an int16 counter, and that a small cache-resident working set can
replace the weight stream of a dense model. The measurements below support a
narrow version of that claim and also show where it stops: a 10k-pair bigram
model does not generalize like the 7.7M-parameter chat model from the previous
stage.

The next stage, [bare_fuzzy.md](bare_fuzzy.md), replaces exact context
addressing with a composite context, a character codebook, fuzzy memory and
soft resonance. On its 8-token-window split the primary fuzzy model reaches
21.26% held-out top-1 and 42.38% top-5, against 13.74% and 20.52% for the exact
bigram on the same rows. Warmed generation runs at 516,209 tokens/s and the
exact update loop at 843,419 pairs/s. The numbers on this page describe the
exact prototype. The dialogue extension with PMI+SVD semantic codebooks, a
485,000-cell BlendedSkillTalk memory, multi-step resonance and hybrid Graph-GPT
reranking is in [bare_dialog.md](bare_dialog.md).

Reference numbers for that chat stage are taken from
[chat_gpt.md](chat_gpt.md): 1,450.7 s of training on an RTX 3050, 963,096
training tokens over 14 epochs, 7,699,969 parameters, and 1,534.7 tokens/s CPU
generation. The repository README labels it stage 11; the request labels it
stage 13. The model and training task are different, so the comparison is
labeled where it appears.

## Machine and measurement setup

- CPU: Intel Core i5-11400H, 6 cores, 12 logical threads, 2.7 GHz base.
- Memory: 16 GB, two 8 GB DDR4-3200 modules; 12 MiB shared L3, 1.25 MiB L2 per
  core.
- OS and compiler: Windows 11 Pro, MSVC 19.43.34810, `/O2`.
- BARE uses AVX2 at runtime when the CPU supports it; `--scalar` forces the
  fallback. The thread benchmark pins one logical CPU per worker when the
  platform supports affinity. Other single-thread benchmarks are not pinned.
- MB below means 10^6 bytes; cache sizes are in MiB. The cache benchmark uses
  the median of three medians, where each median is over repeated passes. Its
  unknown background load still makes the absolute times vary by roughly 10 to
  20 percent.

## What is stored and what is computed

The memory unit is a 576-byte bucket with four cells. Each cell holds:

- a 32-bit context tag;
- a 16-bit target concept id;
- a 16-bit observation count;
- a 128-byte link, the binary hypervector `BIND(context, target)`.

The bucket header is 64 bytes (four tags, four target ids, four counts, and
padding); the four links are 512 bytes. A bucket therefore stores up to four
associations, or 144 bytes per cell including its share of the header. A used
cell with a nonzero count is live. A cell with a nonzero tag and a zero count is
a tombstone left by `decrement()`; its link is cleared by XOR with itself.

The concept codebook is 3,624 vectors of 128 bytes (463,872 bytes). Every
vector is generated deterministically from a seed and a concept id. The hash
codebook index adds 247,328 bytes for eight tables of 12 selected bits.

The compute unit is one operation on 1024 bits: XOR, AND, OR, rotation, or a
Hamming comparison of two vectors (16 `uint64_t` words, two cache lines). A
context is the XOR of a token window whose words are rotated by role position.
Binding is XOR; unbinding is the same XOR because `a XOR (a XOR b) = b`. The
role operation is a cyclic left rotation, and its inverse is rotation by
`1024 - r`.

## Algorithm

### Context and link

For a window of two tokens and 3624 concepts, the context is:

```text
ctx = concept[t-2] XOR ROT(concept[t-1], 389)
V   = ctx XOR concept[target]
```

`V` is the link stored in the cell. The context tag is derived from two
independent mixes of the 1024-bit context hash. A shard and a bucket are
selected from those mixes; the tag is stored in the cell. During an update,
the table probes linearly from that bucket until it finds the matching tag and
target, an empty cell, or a free tombstone. A matching cell increments its
int16 count, saturating at 65,535. A new pair computes `V` and writes it. A
delete decrements the count, or turns the cell into a tombstone and clears the
link.

The context hash is exact. Two contexts that differ by even one bit are
addressed as different keys. The codebook decode does tolerate noise in the
unbound target vector; see the noise table below.

### Sharding

The table has 64 shards by default. Each shard has one atomic flag, so a random
update locks only the shard that owns its bucket. There is no global lock and no
global counter. A batch that routes each shard to one thread avoids cross-thread
lock-line sharing; the thread benchmark reports this as `owned_prepared`. The
general random-access case (`shared_prepared` and `shared_full`) still uses the
same per-shard flag and therefore pays for lock-line movement between cores.

### Inference and sequence generation

1. Build the context vector and query the shard for cells with the matching
   tag. Read their int16 counts.
2. Sort the candidates by count. For the top-k candidates, read the link,
   compute `link XOR ctx`, and search the hash codebook. A candidate is kept
   only if the nearest concept is the stored target within a distance of 256
   bits.
3. If no candidate remains, fall back to the unigram counts collected during
   training. This fallback is what usually runs when a prompt context was never
   seen.
4. Sample with temperature `T`: weights are `count^(1/T)` over the top-k
   candidates. `T = 0` is greedy. Stop at `<eos>` unless `--ignore-eos` is set.

The hash codebook has eight tables. Each table hashes 12 selected bits of a
vector (4096 buckets), stores a linked list of concepts in the bucket, and
verifies every candidate with the full 1024-bit Hamming distance. A search
probes all eight tables. The selected bits are chosen at index build time.

## Build and run

Requirements: MSVC or g++ and Python for the data files and benchmark runner.
The interactive engine is standalone C++.

```powershell
.\src\bare\build.ps1
.\src\bare\bare.exe selftest
.\src\bare\bare.exe selftest --scalar
.\src\bare\bare.exe ops --out results\bare\ops.json
```

Prepare the 10k-pair task, train the model, and generate from it:

```powershell
.\.venv\Scripts\python.exe src\python\bare_prepare.py
.\src\bare\bare.exe train --vocab data\bare\vocab.txt --pairs data\bare\train.txt `
    --val data\bare\val.txt --model results\bare\model.bare `
    --json results\bare\train.json --window 2 --table-mb 4 --shards 64 --seed 42
.\src\bare\bare.exe generate --model results\bare\model.bare `
    --prompt "once upon a time" --tokens 40 --temperature 0.8 --top-k 5
.\src\bare\bare.exe generate --model results\bare\model.bare `
    --prompt "in and" --tokens 30 --temperature 0.0 --top-k 1 --ignore-eos
```

The full benchmark suite (selftests, operation kernels, working sets, thread
scaling, training, evaluation, codebook noise, and generation) is:

```powershell
.\.venv\Scripts\python.exe src\python\experiments\run_bare.py
```

It writes **results/bare/summary.json** and one JSON file per experiment. The
model is saved as **results/bare/model.bare**. Training takes milliseconds, so
the 4 MB save is optional if only the evaluation numbers are needed.

## Results

### Hypervector kernels

Throughput is 1024 bits per operation on L1-resident buffers. Calls include
normal function-call overhead. Latency is a dependent chain for XOR, AND, OR,
and rotation; the Hamming column is time per comparison, not a dependent chain.

| Operation | Scalar Gbit/s | AVX2 Gbit/s | Scalar latency ns | AVX2 latency ns |
|---|---:|---:|---:|---:|
| XOR | 305.0 | 569.6 | 5.77 | 2.26 |
| AND | 306.5 | 569.4 | 5.72 | 2.23 |
| OR | 305.1 | 511.8 | 5.80 | 2.23 |
| Hamming | 65.0 | 206.8 | 15.76 | 4.95 |
| Rotate | 76.9 | 98.2 | 11.94 | 10.00 |

AVX2 roughly doubles XOR, AND, and OR throughput and makes Hamming about 3.2
times faster. Hamming distance is counted with a vector nibble lookup
(`vpshufb`) in the AVX2 kernel and a SWAR popcount in the scalar fallback; the
operation is the same 1024-bit Hamming distance. Rotation is a specialised case:
the AVX2 kernel builds a
three-copy byte ring, loads rotated 256-bit chunks, and applies the remaining
zero to seven bits with 64-bit lane shifts. It is about 28 percent faster in
throughput and 16 percent lower latency than scalar on this CPU. The scalar and
AVX2 kernels are checked against each other for every shift 0 to 1023 and for
all five operations in `selftest`; the current selftest passes 45 checks on
both backends, of which 29 cover the original hypervector kernels and exact
memory and 16 cover the fuzzy stage.

### The 10k-pair task

**src/python/bare_prepare.py** reads the English TinyStories corpus, splits it
90/10 by story after a fixed shuffle, builds a 3,624-word vocabulary on the
training split, and samples 10,000 next-token training pairs and 5,000 held-out
pairs with a two-token context. There are 5,602 training contexts and 8,391
unique `(context, target)` associations. The training table is 4 MB, has 64
shards, and ends with 8,391 live cells of 28,928 capacity (29.0 percent).

Training time for the 10,000 pairs, measured around the update loop only:

- load vocabulary and pairs: 10.9 ms;
- allocate and build the codebook and index: 2.4 ms;
- online update loop: 1.41 ms, or 7.08 million pair updates per second;
- save the model: 2.6 ms;
- whole command, including evaluation and process setup: 28.0 ms in-process.

The context construction, hash, bucket update, and unigram increment are all
inside the 1.41 ms loop. There is no backward pass and no stored activation.

Quality uses the int16 counts read from the table. `top-1` and `top-5` use the
lower token id to break equal counts. Since many counts are 1, the tie-aware
columns count any target whose count is within the top-k count threshold; these
columns do not depend on the arbitrary tie-break.

| Metric | Train, 10k pairs | Held-out, 5k pairs |
|---|---:|---:|
| Context has at least one candidate | 1.000 | 0.604 |
| Exact `(context, target)` association present | 1.000 | 0.249 |
| Top-1, lower-id tie-break | 0.687 | 0.161 |
| Top-5, lower-id tie-break | 0.921 | 0.225 |
| Top-1, tie-aware | 0.819 | 0.177 |
| Top-5, tie-aware | 0.971 | 0.237 |

The 1,243 held-out pairs whose exact association was stored all passed the
UNBIND and hash-codebook decode. Held-out coverage is 60.4 percent because
39.6 percent of the held-out contexts were never seen. A unigram baseline on
the same held-out pairs reaches 0.0718 top-1 and 0.2404 top-5. The bigram memory
beats the unigram baseline on top-1 but not on top-5 (0.225 strict and 0.237
tie-aware against 0.2404). This is the main quality limit of the 10k-pair
prototype.

### Hash codebook and noise

The codebook index was measured on 256 exact concept queries. Its eight-table
probe takes 247.7 ns per query against 19,247.7 ns for a linear scan of all
3,624 concepts, a 77.7x speedup. The codebook is 463,872 bytes and the index is
247,328 bytes, so both fit in L3 and usually in the 1.25 MiB L2.

Noise is applied as independent bit flips to a copy of a codebook vector. The
linear scan always returns the nearest concept within these rates. The hash
index is approximate and loses the true bucket when every table's selected bits
are affected.

| Bit-flip rate | 0 | 1% | 2% | 5% | 10% | 20% |
|---|---:|---:|---:|---:|---:|---:|
| Hash top-1 recall | 1.000 | 1.000 | 1.000 | 0.996 | 0.930 | 0.434 |
| Average hash candidates | 15.25 | 14.30 | 13.46 | 11.64 | 9.11 | 7.42 |

The decode path in generation is exact for stored links; this noise test is a
check of the codebook stage, not a claim that BARE retrieves contexts that were
never stored.

### Sharded updates and thread scaling

This benchmark uses a 4 MB table, 64 shards, 7,232 associations at 25 percent
cell load, four million updates per thread, and the median of three runs. Each
worker is pinned to a logical CPU. All modes update the same kind of table.
`shared_full` hashes each update and reads the context. `shared_prepared`
accepts a precomputed location, so it isolates the table's lock and memory
cost. `owned_prepared` further routes each shard to one thread.

| Mode | 1 thread | 2 threads | 4 threads | 6 threads | 12 threads |
|---|---:|---:|---:|---:|---:|
| `shared_full` M updates/s | 20.36 | 23.93 | 39.76 | 53.45 | 94.41 |
| `shared_prepared` M updates/s | 63.79 | 59.08 | 84.89 | 102.04 | 164.77 |
| `owned_prepared` M updates/s | 80.18 | 175.78 | 215.82 | 344.63 | 630.53 |

The owned path reaches 7.86x at 12 workers. The shared paths reach only 4.64x
and 2.58x. The difference is not the absence of a global lock: both use the
same sharded table. Random shared access makes the per-shard atomic flags and
bucket cache lines move between cores, while owned shards keep them private.
The own path is also sublinear beyond two workers, which is expected once the
per-thread working set, shared L3, and SMT siblings are included. These numbers
describe update throughput without context encoding; the 10k-pair task above
includes context rotation and measures 7.08 million pairs/s on one thread.
Memory per bucket is 576 bytes, or 144 bytes per cell.

### Working set and cache

Three request sizes were measured. The table allocator rounds each shard up, so
the actual table and the total working set differ from the requested MB. The
working set includes the table, context vectors, precomputed locations, query
stream, codebook, and codebook index. The 12 MB table alone is 12.57 MB, just
under the 12 MiB L3, but its full working set is 16.94 MB and no longer fits.

| Requested table | Table bytes | Associations | Working set | Link random ns | Link prefetch ns | Link sorted ns |
|---|---:|---:|---:|---:|---:|---:|
| 4 MB | 4,165,632 | 7,232 | 6.31 MB | 17.06 | 17.91 | 11.66 |
| 12 MB | 12,570,624 | 21,824 | 16.94 MB | 22.99 | 20.57 | 14.34 |
| 64 MB | 67,092,480 | 116,480 | 85.85 MB | 58.74 | 42.21 | 38.24 |

`Link` is a prepared lookup: the location is already known, so the timed path
reads one bucket header and copies the 128-byte link. It does not include
hashing or the codebook search. Prepared update and decode paths in the same
run are:

| Requested table | Update random ns | Update prefetch ns | Update sorted ns | Decode random ns | Decode prefetch ns | Decode sorted ns |
|---|---:|---:|---:|---:|---:|---:|
| 4 MB | 14.35 | 16.27 | 11.48 | 325.88 | 317.73 | 228.71 |
| 12 MB | 17.35 | 17.48 | 13.54 | 375.68 | 365.01 | 272.85 |
| 64 MB | 27.44 | 21.33 | 25.97 | 504.95 | 425.26 | 403.83 |

`Decode` adds UNBIND and the hash-codebook search. It is dominated by the
codebook search at small table sizes: the index itself is about 248 ns. The
full paths that hash on every call are 47.11, 105.40, and 115.39 ns for update
and 357.51, 413.82, and 574.35 ns for lookup plus decode. The jump at 12 MB in
the full update path is the L3 transition: hashing reads the 128-byte context,
and the context array and table no longer fit together. Prepared updates do not
read the context when an existing cell is incremented, so they stay near the
cost of one bucket header.

Prefetch issues a software prefetch for the first bucket header of the next
batch of 64 operations. Sorted access pre-sorts the 65,536-query stream by
bucket address before timing. The sorted rows exclude sorting cost, which is
2.85 ms at 4 MB, 3.13 ms at 12 MB, and 3.43 ms at 64 MB per 65,536 queries
(about 43 to 52 ns per query). Sorting is therefore not a free online policy;
it is an upper bound on what locality can buy, and a production engine would
need a cheaper bucket-order data structure or an amortised batch.

The prefetch result is the practical one. At 4 MB it costs a little and hides
nothing because the table is in L3. At 64 MB it lowers a link read from 58.74 to
42.21 ns, a decode from 504.95 to 425.26 ns, and a prepared update from 27.44 to
21.33 ns. Sorted access lowers the same 64 MB link read to 38.24 ns. The cache
effect is real but bounded: prefetch and locality reduce the 64 MB penalty, they
do not remove it.

### Why DRAM is not the main limit for this prototype

A dense model must stream its weight set on every token. The reference chat
model has 7.7 million parameters and an int8 bundle of 7.6 MiB, so a 1,500
token/s run reads on the order of 11 GB/s of weights even before activations.
BARE moves a bounded number of lines per token: one bucket header, one 128-byte
link, a few candidates in the 247 KB codebook index, and a small vocabulary
vector. A 4 MB table plus its contexts, query stream, and codebook fits in the
12 MiB L3. The 64 MB result is the other side of the same statement: when the
working set leaves L3, each random lookup pays DRAM latency.

DRAM bandwidth stops being the limiting resource when the hot set is small and
each operation moves a few cache lines. DRAM latency still matters when the
table is larger than L3. The measurements support the first claim for the 4 MB
configuration and quantify the second.

### Generation

The token loop is the same in both examples: query the table, verify the
top-k candidates through UNBIND and the hash codebook, sample on counts, and
fall back to unigram counts for unseen contexts. The model was trained on the
10k pairs above.

Prompt `once upon a time` with temperature 0.8 and top-k 5 stops at `<eos>` after
12 tokens:

```text
there was a boy named tim was very happy.
```

Prompt `in and` with greedy decoding follows a context chain that is present in
the training table for 30 tokens:

```text
Started to feel sad, but she knew that he was able to share it with you, lily. She was so happy and said, thank you,
```

The first example starts from an unseen context and uses the unigram fallback
for part of the sequence. The second is a seen-context continuation and is
closer to a recall test than to open-ended generation. On a warmed model:

| Run | Tokens | Tokens/s | ms/token |
|---|---:|---:|---:|
| `once upon a time`, T=0.8, top-k 5, link verification | 2,500 | 950,426 | 0.00105 |
| `once upon a time`, T=0.8, top-k 5, no verification | 2,500 | 3,101,737 | 0.00032 |
| `in and`, greedy, seen-context chain, link verification | 600 | 2,087,683 | 0.00048 |

A single cold call of the 12-token `once upon a time` example reports 114,068
tokens/s, and the 30-token chain reports 294,406 tokens/s. The warmed table
above is the steady-state measurement after repeated calls. The no-verification
row removes UNBIND and the codebook check; it is the same model and table, not a
different run.

These numbers are far above the reference chat stage because the model is far
smaller and has no recurrence or dense layers. The 10k-pair model has 3,624
concept vectors, a 4.17 MB table, and no attention. It is not a general
language model. The reference chat stage remains the quality baseline for
dialogue, and BARE is a memory and locality prototype.

### Training time against the previous stage

| Property | Chat reference | BARE prototype |
|---|---:|---:|
| Training hardware | RTX 3050 | i5-11400H CPU |
| Training data | 963,096 tokens, 14 epochs | 10,000 pairs, one pass |
| Parameters or stored units | 7,699,969 float/int8 parameters | 3,624 concept vectors, 8,391 live cells |
| Training time | 1,450.7 s | 1.41 ms update loop, 28.0 ms total command |
| CPU generation | 1,534.7 tokens/s | 0.95 to 2.09 million tokens/s warmed |
| Held-out quality | chat top-1 24.11% | bigram top-1 16.12% on a different task |

The two training rows are not a like-for-like comparison: BARE sees 10,000
pairs once, while the reference consumes over 13 million token presentations.
The useful claim is that one BARE association update costs about 141 ns
including context encoding, and a 10k-pair prototype trains in milliseconds.
That does not make BARE a replacement for the larger model.

## Limits

- Context addressing is exact. A context vector that differs from a stored one
  misses the table; the prototype has no context LSH, multi-probe, or
  nearest-context search. The codebook tolerates bit flips in the target
  vector, but the bucket lookup does not tolerate bit flips in the context.
- The 10k-pair held-out quality is weak: 60.4 percent context coverage, 16.12
  percent top-1, and 22.46 percent strict top-5. The unigram baseline reaches
  24.04 percent top-5, so the bigram memory does not improve top-5 on this split.
  The model has no longer context, no composition, and no attention.
- A bucket is 576 bytes with four cells. High-degree contexts probe many
  buckets linearly. The table has no resizing or compaction; deletions leave
  tombstones. Counts saturate at 65,535. When a shard is full, updates are
  dropped.
- The codebook index is approximate. Its recall falls to 93.0 percent at a 10
  percent bit-flip rate and 43.4 percent at 20 percent. Linear search would
  recover the nearest concept at higher cost; no fallback is enabled in the
  measured generation path.
- Thread scaling depends on access pattern. Owned shards reach 7.86x at 12
  workers; random shared access reaches 4.64x with per-update hashing and
  2.58x with prepared locations. The shared number should be used when updates
  arrive for arbitrary shards.
- Generation speed is a cache-resident, 4 MB table measurement. The 64 MB
  working set is several times slower per access. The warmed numbers are not a
  claim about cold start or about a model with a larger vocabulary.
- The C++ model file is a native little-endian dump of the table and metadata.
  It is not a portable interchange format.
- The comparison with the 1,534.7 tokens/s chat stage is conditional. That
  stage uses a different corpus, a different model, and a much larger training
  budget. The two systems answer different questions.

## Files

- **src/bare/hv.h**, **src/bare/hv.cpp**, **src/bare/hv_avx2.cpp**: hypervector
  type, scalar operations, AVX2 kernels, runtime backend selection.
- **src/bare/memory.h**, **src/bare/memory.cpp**: hash codebook, sharded table,
  bucket layout, probing, counts, links, and location-based access.
- **src/bare/model.h**, **src/bare/model.cpp**: context encoding, update,
  generation, sampling, model save and load.
- **src/bare/data.h**, **src/bare/data.cpp**: vocabulary, pair files, tokenizer,
  detokenizer.
- **src/bare/bench.h**, **src/bare/bench.cpp**: operation, working-set, thread,
  and codebook benchmarks.
- **src/bare/main.cpp**, **src/bare/build.ps1**: command-line entry point and
  build script.
- **src/python/bare_prepare.py**: TinyStories split, 10k pairs, vocabulary,
  metadata, and baselines.
- **src/python/experiments/run_bare.py**: full suite and summary writer.
- **data/bare/**: **vocab.txt**, **train.txt**, **val.txt**, **meta.json**.
- **results/bare/**: **model.bare**, per-experiment JSON files, and
  **summary.json**.
