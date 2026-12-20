# Graph core (CPU-native AI)

The project tests one claim: reasoning structure can be represented as a sparse
graph of elementary integer operations instead of a dense weight matrix. The graph
is built, trained, and executed entirely on the CPU: no GPU, no gigabytes of
weights read from RAM on every step.

Eleven stages were completed, from a hand-written graph to semantic embeddings,
text input through a local language model, text generation with recurrent state,
and a CPU dialogue demo (chat). Each stage answers one question and ends with a
measured number.

## Results by stage

- Stage 1, hand-written graph: 4×4 multiplication on a 55-node graph, 100%
  accuracy at about 11.7 million examples per second.
- Stage 2, standardization: one structure, independent implementations
  (C++ and Python), reproducible measurements.
- Stage 3, differentiable graph: topology chosen by gradient, `parity4` 100%,
  `add8` 4.41%.
- Stage 4, probabilistic logic: nodes on `[0,1]` and a `float` executor, `maj4`
  100%; soft ops cost 1.4 to 1.6 times more time.
- Stage 5, concept space: deduction on Hadamard vectors, modus ponens and modus
  tollens at 100% with one compute node.
- Stage 6, words: 500-word lexicon and role unbinding, 100% on 45000 rows.
- Stage 7, semantics: GloVe, 2000 words, analogies; facts 100%, analogies 90.74%.
- Stage 8, Text-to-Concept: MiniLM to GloVe to codebook, executed by the C++
  graph; `queen` and `dog eat -> meat`, analogies 75.93%.
- Stage 9, Graph-GPT: 512×512 transition matrices, generation in C++; top-1
  29.44% against 1.79% for a unigram model.
- Stage 10, deep state: recurrence over 512 × 6 layers, order 1; gender
  consistency in generated text 92.6% against 57.8%.
- Stage 11, chat: the same recurrence trained on 34,537 BlendedSkillTalk and
  synthetic user/bot pairs with an 11,443-word vocabulary. Best validation
  top-1 is 24.11% on CPU reload and perplexity 81.29; the C++ int8 `--chat`
  mode answers the five fixed demo prompts exactly, and the 150-turn CPU
  benchmark runs at 1,534.7 tokens/s. Held-out free-form replies remain generic
  (token F1 0.157), so this is a minimal demo, not a general chatbot. No
  external model is used at inference.
- BARE prototype: 1024-bit binary hypervectors, a sharded
  associative table with int16 counts, and a hash codebook on CPU and RAM. A
  10k-pair TinyStories model trains its update loop in 1.4 ms and reaches
  16.12% strict held-out top-1 with a 4 MB table. Warmed generation runs at
  0.95 to 2.09 million tokens/s with link verification. The same split has
  60.4% context coverage and a unigram top-5 of 24.04%, so this is a memory and
  locality prototype, not a general language model. Details:
  [docs/bare.md](docs/bare.md).
- BARE fuzzy/VSA stage: composite context from the last 4 to 8 tokens as a
  recency-weighted majority hypervector, a character n-gram codebook option,
  LSH nearest-cell search with Hamming resonance, exact-cell updates by default
  and sliding-history generation. On the 8-token-window split the held-out
  top-1/top-5 are 21.26%/42.38% against 13.74%/20.52% for the exact bigram on
  the same rows and 8.40%/25.56% for the unigram baseline. Warmed generation is
  516,209 tokens/s with AVX-512 VPOPCNTDQ and BMI2 PEXT dispatch, and the exact
  update loop is 843,419 pairs/s. Details:
  [docs/bare_fuzzy.md](docs/bare_fuzzy.md).
- BARE dialogue stage: the same 4,819 BlendedSkillTalk dialogues and 11,443-word
  vocabulary as Graph-GPT, K = 8 to 16, 485,000 live associations. A co-occurrence
  PMI + truncated-SVD codebook (window 8, rank 512) is binarized to 1024 bits
  with centered SimHash and loaded as the token codebook. On held-out answer
  tokens the word codebook reaches 24.17% top-1 / 43.15% top-5, semantic-256
  24.62% / 43.44%, and semantic-512 24.26% / 43.51%. The stream task reaches
  25.90% / 45.95% and 47.19% top-5 with top-m 128. The 30%/50% target is not met.
  The full-memory 16 x 15 query takes about 150 us and the full semantic256
  bench-gen run reaches 4,891 tokens/s; the 8 x 16 geometry with a 64-bit
  sketch prefilter runs at 126,533 tokens/s and gives 22.51% / 41.04%. The
  hybrid `--hybrid` chat returns BARE top-16 candidates and lets the int8
  Graph-GPT recurrence rerank them below a confidence threshold: held-out
  top-1/top-5 is 25.76% / 45.64%. On the 10-turn held-out demo token F1 is
  0.1894 for Graph-GPT, 0.2549 for BARE and 0.2556 for the hybrid, at about
  1,550, 1,150 and 910 tokens/s. Multi-step resonance was added but did not
  improve held-out top-k. Details:
  [docs/bare_dialog.md](docs/bare_dialog.md).

What the numbers mean:

- Output structure can be found by gradient instead of being written by hand:
  `BIND(rule, fact)` is a training result. Modus ponens was found with one
  compute node, a two-rule chain with two, role unbinding with one or two.
- The limit of the method is measured: schemes up to 4 bits are solved, an
  8-bit adder is not (4.41% against 0.2% random guessing). Solving it needs
  eight coordinated carries, while training moves the structure one edit at a
  time.
- Binding algebra works on real embeddings: with pairwise cosines up to 0.99,
  unbinding still succeeds (100% on facts). Meaning is required only for
  analogies: `A - B + C` gives 90.74% on GloVe and 0% on random vectors.
- Cost follows structure, not task difficulty: `add8` (53 nodes) runs at the
  speed of the 55-node multiplier, about 12 against 11.7 million examples per
  second.
- Text input needs no core changes: a local MiniLM maps words into the same
  512-dimensional vectors, and C++ runs the same graph. `queen` and
  `dog eat -> meat` come from cosine search, not from a lookup table.
- Generation fits the same three operations: `tanh(e1*M1 + e2*M2 + b) * M_out`
  runs in one C++ pass, and "creativity" is the temperature at sampling time,
  not another network. The 2.7-million-parameter model predicts the next word 16
  times better than a unigram model, but it remains an order-2 model, not an
  LLM.
- Long memory matters more than window width. Replacing two words with a
  512 × 6-layer state costs 2.03 points of top-1 (27.41% against 29.44%) but
  raises gender consistency from 59% to 84% and keeps a character for 100
  sentences: 92.6% of pronouns against 57.8%. The original dense-A float
  executor took 1.81 ms per step (about 550 tokens/s). The main generator now
  uses a compact int8 copy of this stage-10 model with AVX2 kernels when the
  graph matches the state layout: 0.236 ms/token, 4,231.8 tokens/s, on the
  same machine (see below).

## Quick start

Requirements: MSVC (or `g++` in `PATH`) and a `.venv` with `torch`.

```powershell
cd src\cpp
.\run.ps1 -Train       # parity4 + add2: train, build, verify in C++
.\run.ps1 -Graphs      # run already trained graphs only
```

Multiplication and timing:

```powershell
.\run.ps1                    # 4x4, 1000 examples
.\run.ps1 --digits 9         # 9x9
.\run.ps1 --json             # also writes results/graph_cpp_results.json
```

Other task sets:

```powershell
.\run.ps1 -Structural   # add8 built structurally (ripple carry)
.\run.ps1 -Concepts     # logic on Hadamard concept vectors
.\run.ps1 -Words        # 500 words, question by role
.\run.ps1 -Semantic     # GloVe, 2000 words, analogies
```

### Text-to-Concept

The local `all-MiniLM-L6-v2` model is already in `models/minilm/`; no network
access is needed.

```powershell
.\.venv\Scripts\python.exe cli.py "king - man + woman"   # queen
.\.venv\Scripts\python.exe cli.py "dog eat"              # meat
.\.venv\Scripts\python.exe cli.py --demo                 # both demos plus timing
.\.venv\Scripts\python.exe cli.py --bench --repeat 4     # network vs graph
```

If the translation artifacts are missing they are trained once, in about 2.5
seconds: `results/translate/minilm_to_glove100.npz` and `relation_ops.npz`.
The plain `python cli.py ...` form also works: when the system interpreter has
no torch, the wrapper restarts itself through `.venv`.
Details: [docs/text_to_concept.md](docs/text_to_concept.md).

### Graph-GPT

Ready graphs live in `results/graphs/`: `graphgpt.json` is the order-2 model
(stage 9), `graphgpt-deep.json` is the 512 × 6-layer state model (stage 10). No
training is required when the artifacts already exist.

```powershell
# 20 tokens with the deep graph
.\src\cpp\graph_evolve.exe --generate results\graphs\graphgpt-deep.json `
    --prompt "once upon a time" --tokens 20 --temperature 0.8 --top-k 5

# 12-sentence demo (run.ps1 lives in src/cpp)
.\src\cpp\run.ps1 -Generate --demo

# 100 sentences with the text and metrics saved
$env:PYTHONPATH = 'src\python'
.\.venv\Scripts\python.exe -m diffgraph.graphgpt_cli demo --tokens 2600 `
    --sentences 100 --out results\graphgpt\demo-deep.json

# retrain: 1.8 MB corpus, 10 epochs, about 50 minutes on 6 cores
.\.venv\Scripts\python.exe -m diffgraph.graphgpt_cli train --arch deep

# metrics for both models (top-1, perplexity, gender consistency)
.\.venv\Scripts\python.exe -m diffgraph.graphgpt_cli eval --arch deep
.\.venv\Scripts\python.exe -m diffgraph.graphgpt_cli eval --arch trans `
    --graph results\graphs\graphgpt.json

# compare Python and C++ token by token
.\.venv\Scripts\python.exe -m diffgraph.graphgpt_cli check --tokens 32
```

The corpus is English TinyStories, so prompts are English (`dog`, not `Собака`).
Temperature does not just pick the most likely word: `T=0.8` gives varied text,
`T->0` is argmax. Details and limits: [docs/deep_state.md](docs/deep_state.md)
(stage 10) and [docs/graph_gpt.md](docs/graph_gpt.md) (stage 9).

### Graph-GPT chat

The chat model reuses the stage-10 recurrence (6 layers × 512, no attention) on
English user/bot pairs. The corpus is the first 4,819 BlendedSkillTalk train
dialogues (4,578 train, 241 validation) plus 4,320 synthetic training pairs for
greetings and simple questions. The vocabulary has 11,443 word-level tokens.
Training ran on an RTX 3050 with 4 GB of VRAM, batch 64; the best checkpoint is
epoch 7. The export in **results/graphgpt/chat/** contains int8 weights with
float32 scales, float32 copies, **vocab.json**, and metrics.

Interactive CPU chat:

```powershell
.\src\cpp\graph_evolve.exe --chat
```

Demo and speed on CPU, using the int8 AVX2 path:

```powershell
$env:PYTHONPATH = 'src\python'
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli demo
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli bench --repeat 30
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli validate
```

The fixed prompts (`Hello`, `What games do you know?`, `How are you?`,
`Tell me about yourself`, `What is your name?`) produce the expected answers.
The engine generates them token by token from the int8 recurrence. It has no
prompt-to-answer table and no Qwen, MiniLM, or GloVe dependency. Held-out
free-form dialogue is still weak: validation top-1 24.11%, perplexity 81.29,
and generated token F1 0.157 on 1,606 held-out turns. Reproduce the data,
training and checks with **src/python/diffgraph/dialog_cli.py**. Details and
limitations: [docs/chat_gpt.md](docs/chat_gpt.md).

### BARE dialogue and hybrid chat

The dialogue task and the semantic codebook are built from the Graph-GPT chat
corpus and vocabulary:

```powershell
.\.venv\Scripts\python.exe src\python\bare_dialog_prepare.py --window 16
.\.venv\Scripts\python.exe src\python\bare_semantic.py --window 8 --rank 512 --dims 256,512
.\src\bare\bare.exe train --vocab data\bare_dialog\vocab.txt `
    --pairs data\bare_dialog\train_answer_k8.txt `
    --val data\bare_dialog\val_answer_k8.txt `
    --model results\bare_dialog\model-k8-semantic256.bare `
    --json results\bare_dialog\train-k8-semantic256.json `
    --window 8 --context-mode bundle --context-window 8 `
    --codebook semantic --embeddings data\bare_dialog\semantic-256.hv `
    --memory fuzzy --table-mb 128 --shards 64 --seed 42 --decode-limit 0
.\src\bare\bare.exe eval --model results\bare_dialog\model-k8-semantic256.bare `
    --pairs data\bare_dialog\val_answer_k8.txt --decode-limit 0
```

A fast configuration uses 8 LSH tables of 16 bits and the sketch prefilter:

```powershell
.\src\bare\bare.exe eval --model results\bare_dialog\model-k8-semantic512-t8b16.bare `
    --pairs data\bare_dialog\val_answer_k8.txt --decode-limit 0 `
    --top-m 64 --sketch-top 8 --sketch-scan 64
.\src\bare\bare.exe bench-gen --model results\bare_dialog\model-k8-semantic512-t8b16.bare `
    --prompt "hello" --tokens 500 --repeats 3 --top-m 64 `
    --sketch-top 8 --sketch-scan 64
```

The hybrid chat and its held-out sweep:

```powershell
.\src\cpp\build.ps1
.\src\cpp\graph_evolve.exe --hybrid
.\src\cpp\graph_evolve.exe --hybrid-eval data\bare_dialog\val_eval.txt `
    --bare-model results\bare_dialog\model-k8-semantic256.bare `
    --bare-threshold 0.2 --bare-top 16 --bare-top-m 32 `
    --hybrid-out results\bare_dialog\hybrid-eval-semantic256.json
.\.venv\Scripts\python.exe src\python\experiments\run_hybrid_demo.py
```

The complete suite is
`src/python/experiments/run_bare_dialog.py`; it writes
**results/bare_dialog/summary.json**. Details:
[docs/bare_dialog.md](docs/bare_dialog.md).

For `run.ps1`, exit code 0 requires every task at 100% and a successful check
against the independent C++ implementation.

### Cache-resident inference, AST navigation and Code Assistant

Three experiments test assumptions behind the CPU-native architecture.

- Cache residency: the stage-10 int8 weights are 3.79 MB and fit the 12 MiB L3.
  With AVX2 kernels, evicting them before every token makes inference 1.52x
  slower (0.222 to 0.336 ms/token). The float32 model is 14.94 MB and already
  streams from RAM. With the scalar kernels both variants are compute-bound and
  cache residency changes the token time by 2 to 3 percent. The requested
  50 MiB eviction buffer costs 3.6 ms/token and dominates the Fast/Slow total.
  The int8 and AVX2 kernels now run in the main generator for the stage-10
  state layout; the generic float executor remains for other graphs.
  `graph_evolve` reaches 4,231.8 tokens/s on the deep model versus 755.3
  tokens/s with `--scalar`. The 500-token greedy sequence matches the
  cachebench binary. Details:
  [docs/cache_residency.md](docs/cache_residency.md).
- AST navigation: the parser extracted `execute` and its dependency closure
  (`Graph`, `Node`, `Op`, `arityOf`, `executeInto`) from `graph.h`. A local
  Qwen2.5-3B model produced a compiling, behavior-preserving edit from the
  compact context (2,975 prompt tokens, 42.67 s) but changed the return type to
  `void` and failed to compile from the full file (7,275 prompt tokens,
  125.47 s). Details: [docs/ast_navigation.md](docs/ast_navigation.md).
- Code Assistant: **code_assistant.py** runs AST target resolution, a smart
  prompt, a Qwen2.5-3B edit, splicing into a patched copy, and an MSVC or g++
  compile check. The three-task demo on `graph.h` compiled all three edits;
  the `Node` task was already satisfied by the current `int32_t` field. Details
  and limits: [docs/ast_navigation.md](docs/ast_navigation.md).

Build and run commands:

```powershell
.\src\cpp\build.ps1

.\src\cpp\build_cachebench.ps1 -Avx2
.\src\cpp\cachebench_avx2.exe --variant i8 --tokens 500 --warmup 32 --core 4

.\.venv\Scripts\python.exe src\python\experiments\run_cache_bench.py `
    --tag avx2 --binary cachebench_avx2.exe --repeats 7 --tokens 500 --core 4

.\.venv\Scripts\python.exe src\python\experiments\run_ast_navigation.py --repeats 1

.\.venv\Scripts\python.exe code_assistant.py --demo
```

### BARE: bitwise associative RAM engine

BARE is a prototype that removes the dense recurrence as well as the gradient.
It stores 1024-bit binary hypervectors in 576-byte buckets with four cells
(32-bit context tag, 16-bit target id, int16 count, 128-byte link), hashes a
context to a shard and bucket, and updates a count or a link locally. Binding is
XOR; roles are cyclic bit rotations. The hash codebook has eight 12-bit tables
over 3,624 concepts and verifies candidates with the full Hamming distance.

On a 10k-pair TinyStories next-token task the update loop takes 1.41 ms
(7.08 million pairs/s) and the model ends with 8,391 live cells in a 4 MB table.
Training recall is 100% for exact associations and 100% after UNBIND plus
codebook decode; strict top-1 is 68.71% on the training pairs. Held-out top-1 is
16.12% and top-5 is 22.46% (23.66% tie-aware), with 60.4% context coverage.
A unigram baseline reaches 24.04% top-5 on the same pairs, so the bigram memory
does not improve top-5 on held-out data. Warmed generation with link
verification runs at 0.95 million tokens/s; greedy continuation of a seen
context chain runs at 2.09 million tokens/s. These are cache-resident numbers
with a 4 MB table and are not comparable in quality to the 1,534.7 tokens/s
chat model.

The sharded table has one atomic flag per shard and no global lock. Owned-shard
updates scale from 80.2 million updates/s on one thread to 630.5 million on 12
workers; random shared access reaches 20.4 to 94.4 million updates/s. With 64
MB tables the working set leaves L3: a prepared link read rises from 17.1 ns at
4 MB to 58.7 ns, and header prefetch lowers it to 42.2 ns. Details, honest
limits, and the layer comparison are in [docs/bare.md](docs/bare.md).

The fuzzy/VSA stage keeps the 1024-bit unit and the local count update but
replaces exact context addressing. The context is the last K tokens with role
rotations and recency weights combined by bitwise majority. The fuzzy memory
stores the full context key, probes a 16-table, 15-bit LSH index, ranks the
nearest candidates by full Hamming distance, and scores targets with a
fixed-point distance decay plus a small unigram prior. Each update inserts or
increments the exact association by default; sparse same-target neighbor
updates remain available with `--neighbors N`. On an 8-token-window TinyStories
split with 10k training pairs, the primary model reaches 21.26% held-out top-1
and 42.38% top-5 (13.74%/20.52% for the exact bigram on the same rows,
8.40%/25.56% for unigram). Warmed generation runs at 516,209 tokens/s on the
AVX-512 VPOPCNTDQ path; the exact update loop runs at 843,419 pairs/s. A
character trigram codebook reaches 19.54% top-1 and 41.82% top-5. The codebook
LSH raises 20% noise recall from 43.4% with the old 8-table index to 87.3%
with the default 32-table index and 99.4% with the 64-table option. The top-1
result is still below the 29.44% recurrent Graph-GPT reference on its earlier
task. Full measurements and limits are in
[docs/bare_fuzzy.md](docs/bare_fuzzy.md).

Build and run the suites:

```powershell
.\src\bare\build.ps1
.\.venv\Scripts\python.exe src\python\bare_prepare.py
.\.venv\Scripts\python.exe src\python\experiments\run_bare.py
.\.venv\Scripts\python.exe src\python\experiments\run_bare_fuzzy.py
```

## Layout

- `src/cpp/main.cpp`: argument parsing, demo defaults, mode dispatch.
- `src/cpp/options.h`: the `Options` struct shared by all modes.
- `src/cpp/graph.h`: node and graph model, op table, executors (`int`, `float`,
  `float[width]`).
- `src/cpp/graph.cpp`: structural multiply graph, dataset, benchmark, cascade
  analysis.
- `src/cpp/evolve.cpp`: random start, mutation, crossover, fitness, selection.
- `src/cpp/tasks.h`, `src/cpp/tasks.cpp`: reference truth tables and concept
  deduction tables.
- `src/cpp/words.cpp`: word and semantic codebooks, row generators, cosine
  retrieval.
- `src/cpp/load.cpp`: `--load` mode, one graph at a time.
- `src/cpp/json.cpp`: JSON parser, diffgraph loading, result writers.
- `src/cpp/query.cpp`: `--query` mode, vectors to word.
- `src/cpp/generate.cpp`: `--generate` mode, Graph-GPT sampling, and the int8
  fast path for the stage-10 state layout.
- `src/cpp/chat.h`, `src/cpp/chat.cpp`: `--chat` mode, direct int8 chat loader,
  vocabulary lookup, recurrent warmup and sampling loop.
- `src/cpp/kernels.h`, `src/cpp/kernels.cpp`, `src/cpp/kernels_avx2.cpp`:
  int8 kernels, runtime AVX2 selection, and the scalar fallback.
- `src/cpp/bench.cpp`: default multiply mode.
- `src/cpp/cachebench.cpp`, `src/cpp/build_cachebench.ps1`: cache-residency
  benchmark for the stage-10 model (scalar and AVX2 builds).
- `src/cpp/print.cpp`: every console line; the only file that includes
  `<iostream>`.
- `src/bare/`: BARE hypervector kernels, sharded table, fuzzy memory, model,
  data loader, benchmarks, CLI, and build script. **fuzzy.h** and **fuzzy.cpp**
  hold the fuzzy cell store, context LSH index, 64-bit sketch prefilter and PEXT
  key groups; **hv_avx512.cpp** adds the runtime AVX-512 VPOPCNTDQ Hamming
  kernels. **model.cpp** loads semantic hypervector codebooks, scores
  resonance iterations and samples softmax top-k.
- `src/python/bare_prepare.py`: 10k-pair TinyStories task and vocabulary. The
  `--window 8` option creates the wider context task in **data/bare_k8/**.
- `src/python/bare_dialog_prepare.py`: BlendedSkillTalk answer, stream and
  full-dialogue tasks for BARE, plus the 10-turn demo rows.
- `src/python/bare_semantic.py`: PMI + truncated-SVD embeddings and centered
  SimHash 1024-bit codebooks for the dialogue vocabulary.
- `src/python/experiments/run_bare.py`: exact BARE benchmark suite and summary.
- `src/python/experiments/run_bare_fuzzy.py`: fuzzy/VSA benchmark suite and
  **results/bare_fuzzy/summary.json**.
- `src/python/experiments/run_bare_dialog.py`: dialogue BARE, semantic codebook,
  fast-index and hybrid suite; writes **results/bare_dialog/summary.json**.
- `src/python/experiments/run_hybrid_demo.py`: 10-turn Graph-GPT, BARE-only,
  hybrid and fast-hybrid comparison; writes **results/bare_dialog/demo-hybrid.json**.
- `src/python/experiments/bare_fuzzy_sweep.py`: LSH geometry sweep and
  **results/bare_fuzzy/geometry.json**.
- `src/python/experiments/bare_fuzzy_probe.py`,
  **bare_fuzzy_index_probe.py**, **bare_independent_val.py**: representation,
  retrieval and validation-sample analysis tools.
- `src/python/diffgraph/`: topology training (PyTorch), concept graphs,
  lexicon, GloVe, MiniLM, Text-to-Concept, Graph-GPT.
- `src/python/experiments/`: C++ AST parser, cache benchmark runners, and the
  AST navigation experiment.
- `src/python/diffgraph/graphgpt.py`: codebook, transition matrices, training
  and export for Graph-GPT.
- `src/python/diffgraph/statelm.py`: recurrent state, BPTT, gender metric.
- `src/python/diffgraph/dialog_data.py`: BlendedSkillTalk pairs, synthetic
  greetings/QA and the chat vocabulary.
- `src/python/diffgraph/dialoggpt.py`: chat training, evaluation and int8
  export for the stage-10 recurrence.
- `src/python/diffgraph/dialog_cli.py`: `prepare`, `train`, `eval`, `demo`,
  `bench`, and `validate` commands for the chat model.
- `cli.py`: Text-to-Concept entry point at the repository root.
- `code_assistant.py`: AST + model + compiler loop and its three-task demo.
- `data/graphgpt/corpus.txt`: TinyStories corpus (1.8 MB).
- `data/dialog/`: BlendedSkillTalk pairs, synthetic pairs, **corpus.txt**, and
  split statistics.
- `data/bare/`: 10k-pair vocabulary, train and validation files, and task
  metadata.
- `data/bare_k8/`: 8-token-window task files, metadata and the independent
  validation sample **val_seed123.txt**.
- `data/bare_dialog/`: dialogue vocabulary, K-specific answer/stream and
  full-dialogue task files, **val_eval.txt**, **demo10.jsonl**, semantic
  codebooks **semantic-256.hv** / **semantic-512.hv** and **semantic-meta.json**.
- `results/graphs/`: trained graphs plus table specifications for C++.
- `results/graphs/graphgpt-chat.json`: the chat model exported as a diffgraph.
- `results/graphgpt/`: 3693×512 codebook, matrices, biases, metrics, demo text.
- `results/graphgpt/deep/`: the same for stage 10, 13 matrices 512×512 and 6
  biases.
- `results/graphgpt/chat/`: int8 weights with float32 scales, float32 copies,
  **vocab.json**, **meta.json**, checkpoint, training history, demo, eval,
  speed and held-out generation reports.
- `results/translate/`: linear layer weights, relation operators, timing.
- `results/cachebench/`: cache-residency summaries, quality check, buffer sweep.
- `results/bare/`: exact BARE model, operation, working-set, thread, codebook,
  generation, and training results with **summary.json**.
- `results/bare_fuzzy/`: fuzzy/VSA models, generation, latency, codebook noise,
  independent validation and training results with **summary.json**.
- `results/bare_dialog/`: dialogue models, semantic fast-index models, evals,
  speed runs, hybrid sweep and demo results with **summary.json**.
- `results/ast_navigation/`: parser report, prompts, model responses, compiler checks.
- `results/code_assistant/`: prompts, responses, patched files, compiler logs, demo results.
- `results/engine_avx2.json`: main-generator timing and token-parity record.
- `results/*.json`: machine-readable results.
- `docs/`: one page per stage plus the cache-residency, AST-navigation, and
  BARE reports, including **docs/bare_fuzzy.md**.

The graph JSON is self-contained. C++ never reads the stored answers and never
calls Python: it rebuilds the table from the specification and issues its own
verdict.

## The bug that was fixed

The Python multiplication version computed the carry but did not connect it:
`DIV10` nodes were created after the column sums had been assembled. The error
affected 2000 of 2000 examples. The fix passes `carry_k` explicitly into column
`k+1`, with the carry stored as an integer rather than a digit.

## Limits

- Stage 6 vectors are pseudo-random: they carry no meaning.
- The answer must be one of the lexicon words (500 or 2000); there is no open
  vocabulary.
- Text-to-Concept accepts English words: MiniLM is English and the codebook holds
  the same 2000 words. A new word gets a vector, but the answer is still chosen
  from the lexicon.
- The MiniLM to GloVe linear layer loses part of the relations: 75.93% of
  analogies against 90.74% on native GloVe. That is the measured cost of moving
  between spaces.
- Lexicon search is linear and takes 99.6 to 99.9% of execution time.
- Strict transitivity and rules with variables cannot be expressed in the
  current scheme.
- The comparison with a 3B transformer in examples per second is conditional:
  the tasks differ.
- Graph-GPT is not an LLM: no attention, no story plan. Stage 9 did not hold even
  a character's gender (59% pair accuracy); stage 10 with a 512 × 6-layer state
  raises this to 84% and 92.6% in the 100-sentence demo, but the plot is still
  lost and roughly every third word is wrong.
- Graph-GPT was trained on an English corpus, so prompts must be English; there
  is no Russian codebook.
- Graph-GPT chat is a single-turn demo. Each user line resets the recurrent
  state, the answers are short, and held-out replies are usually generic
  (token F1 0.157 on 1,606 validation turns). The fixed demo replies come from
  the synthetic training pairs and do not show open-domain reasoning. The
  vocabulary is 11,443 word-level tokens; unknown input becomes `<unk>`.
- BARE dialogue misses the requested 30%/50% held-out target: the best single
  semantic model reaches 24.62% top-1 / 43.44% top-5, and the hybrid reaches
  25.76% / 45.64%. The best measured top-5 is 47.19% on the stream task. The
  485,000-cell 16 x 15 semantic256 model runs at 4,891 tokens/s; the 126,533
  tokens/s fast sketch configuration loses 1 to 3 points of quality.
  Multi-step resonance did not improve held-out ranking. The hybrid threshold
  and the 10-turn demo use the same validation set, so those numbers are not a
  nested holdout estimate.

## License

See [LICENSE](LICENSE).
