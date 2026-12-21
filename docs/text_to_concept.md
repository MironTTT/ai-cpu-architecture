# Text-to-Concept: Text In, Word Out

This stage connects a local language model to the stage-7 graph core. The user writes ordinary text, and C++ returns the answer by cosine in the same 2000-word codebook.

This is stage 8. It changes neither the codebook, nor the graphs, nor the executor: only the input changes. Stage 7 looked a word up in GloVe by string; here the word is produced from text by `all-MiniLM-L6-v2`, which is already present in `models/minilm/`.

## Pipeline

```text
"king - man + woman"
        |
        +-- WordPiece tokenization (vocab.txt)
        +-- MiniLM: 6 layers, 12 heads, hidden 384   [models/minilm/model.safetensors]
        +-- mean pooling + L2 normalization           -> 384 numbers
        |
        +-- linear layer 384 -> 100                   [results/translate/minilm_to_glove100.npz]
        |     (ridge regression on 2000 codebook words, no bias)
        |
        +-- centering -> JL ±1/√512 -> L2 -> √512     [same as semantic.SemanticSpace]
        |                                             -> 512 numbers in the stage-7 codebook
        |
        +-- C++: analogy.json = PLUS(MINUS(c, b), a)
        |      graph_evolve.exe --query request.json
        |
        +-- cosine over 2000 × 512 -> queen, cos = 0.638
```

Python does only what C++ does not have: the network and the linear layer. C++ does what only it can: it executes the trained graph on the vectors and finds the nearest word. MiniLM weights are not part of the core; the core still works with the sparse graph and the codebook.

## Local model: dependency status

The stage-7 task specification suggested `sentence_transformers.SentenceTransformer("models/minilm")`. This environment does not have `sentence_transformers`, `transformers`, `tokenizers` or `safetensors`, and downloading anything is not allowed. **diffgraph/minilm.py** therefore contains a minimal local implementation:

- reads **model.safetensors** without the `safetensors` library: header plus `float32` tensors, 105 tensors, 90.8 MB;
- WordPiece tokenizer driven by **vocab.txt** and **tokenizer.json** (truncation 128);
- BERT forward pass: 6 layers, 12 heads, GELU, LayerNorm, `[CLS] … [SEP]` embeddings;
- mean pooling over all tokens, including `[CLS]` and `[SEP]`, then L2 normalization. This matches the `1_Pooling` and `2_Normalize` modules listed in **modules.json**; the module folders themselves are not present in `models/minilm/`.

`MiniLMEncoder` first tries `SentenceTransformer("models/minilm")` and switches to `local-bert` only when the package is missing. On a machine with `sentence_transformers` installed the official path is used. This environment runs `local-bert`, and all numbers below come from it.

Check: `king` ↔ `queen` gives cosine 0.6807; 400 encodings take 0.17 s (about 0.4 ms per word); the model loads in 0.13 s.

## Linear layer 384 -> 100

Both spaces are already semantic, so the layer only has to align coordinate systems. A linear map is enough to preserve analogy directions, and its quality can be measured.

- Input: 2000 MiniLM word vectors of the codebook vocabulary.
- Target: the same words in GloVe-100, centered by the vocabulary mean.
- Training: closed-form ridge regression, `W = (XᵀX + λI)⁻¹ XᵀY`, `λ = 0.01`.
- No bias. With a bias, the total offset for `A − B + C` would be `b`, and the arithmetic would stop matching the codebook. Without a bias, `proj(A) − proj(B) + proj(C) = proj(A − B + C)` holds exactly.

Quality:

- Mean GloVe reconstruction cosine: 0.781.
- Stage-7 analogies through the new input: 41/54 = 75.93%.
- Stage-7 analogies on native GloVe: 49/54 = 90.74%.

The difference is the cost of translating between two spaces. The errors are semantically plausible: `son − man + woman → mother` (instead of `daughter`), `brother − man + woman → mother` (instead of `sister`), `paris − france + italy → athens` (instead of `rome`). The model holds the male-to-female axis but loses the generation relation and part of the geography. This is a property of the linear layer, not of the graph: the graph executes on these same vectors without errors.

## Relation operators

For a subject plus verb pair, one addition is not enough: `dog + eat` is not `meat`, it is a mixture of dog and food. For each verb in the stage-7 fact table this stage builds a linear operator `M_v: subject vector -> object vector`:

```text
S · M_v ≈ O,   M_v = (SᵀS + λI)⁻¹ SᵀO,   λ = 100
```

This is also a linear layer, now on the 512 codebook components. It is trained on the MiniLM projection, so on the same vectors that arrive in a query.

| Query | Answer | cos | Training pairs |
|---|---|---|---|
| `dog eat` | meat | 0.880 | 120 |
| `cat eat` | meat | 0.918 | 120 |
| `doctor work` | hospital | 0.989 | 20 |
| `paris in` | france | 0.973 | 32 |
| `table make` | wood | 0.991 | 22 |
| `puppy live` | house | 0.988 | 40 |

Limitation: with 512 components and 20 to 120 pairs, the operator can memorize the training pairs almost exactly (`cos ≈ 0.99`). It therefore has to be tested on new subjects: `kitten eat → meat 0.910` (the kitten facts include fish, milk and meat) and `puppy eat → meat 0.886`. For `cat eat` the answer is `meat` although the facts list `fish`, `milk` and `meat`: the operator returns a generalized food, not the first row of the table. This is averaging over three pairs, not answer substitution.

## `--query` mode in C++

The core has a new mode: ready vectors in, word and cosine out. Request format:

```json
{
  "codebook": "results/semantic/glove100-dense-w512.f32",
  "width": 512,
  "n_words": 2000,
  "n_roles": 8,
  "channels": [[...512 numbers...], [...], [...], [...]],
  "graph": "results/graphs/analogy.json",
  "exclude": [502, 500, 501],
  "top": 5,
  "min_ms": 20,
  "out": "results/translate/cpp_result.json"
}
```

- `channels`: vectors in graph input order. For an analogy these are `a`, `b`, `c` and the neutral channel; for a relation there is one channel.
- `graph` is optional. Without it the answer is searched from the first channel.
- `exclude`: word ids that must not be returned (the input words of an analogy).
- `min_ms`: how many milliseconds to repeat the measurement to average timer noise.
- `out`: path for the response JSON. The response contains `top` (an array of `{id, word, cos}`), `best`, `second_cos`, `margin`, `timing_us` with `graph`, `readout` and `total`, `repeats` with the same three fields, and `load_ms`, together with the response header (`ok`, `engine`, `mode`) and the echoed request fields (`codebook`, `graph`, `width`, `n_words`, `n_channels`, `exclude`).

C++ reads the codebook metadata **results/semantic/glove100-dense-w512.json**, verifies the codebook checksum when the metadata contains one, loads the graph, calls `executeConceptInto`, and computes cosines over all 2000 rows. The core gains no new dependencies.

## CLI

The root entry is **cli.py**; all logic is in **diffgraph/translate_cli.py**.

```powershell
.\.venv\Scripts\python.exe cli.py "king - man + woman"
.\.venv\Scripts\python.exe cli.py "dog eat"
.\.venv\Scripts\python.exe cli.py --demo
.\.venv\Scripts\python.exe cli.py --bench --repeat 8
.\.venv\Scripts\python.exe cli.py --fit          # refit the layer and operators
.\.venv\Scripts\python.exe cli.py "queen" --top 3
.\.venv\Scripts\python.exe cli.py "dog eat" --json
.\.venv\Scripts\python.exe cli.py --no-graph "king - man + woman"
.\.venv\Scripts\python.exe cli.py --keep-inputs "king - man + woman"
```

`+`, `-`, Unicode minus and forms without spaces (`king-man+woman`) are supported. With no operators, a two-word pair is treated as subject plus verb and a single word as a concept.

`python cli.py ...` with the system interpreter also works: when torch is missing, the wrapper restarts itself once through `.venv`. This is convenient for checks; scripts should call **.venv\Scripts\python.exe** directly.

The Python CLI prints English labels; both transcripts below are reproduced verbatim.

```text
  query:      king - man + woman
  mode:       analogy (graph)
  graph:      analogy.json
  excluded:   king, man, woman
  answer:     queen   cos=+0.6380   (margin +0.0529)
  top:
    1. queen              cos=+0.6380  <-
    2. princess           cos=+0.5850
    3. throne             cos=+0.5517
    4. empress            cos=+0.5502
    5. duchess            cos=+0.5164
  time:
    MiniLM + projection      9.98 ms
    C++ core               340.1 us   (graph 298.6 ns)
    C++ process             58.20 ms
    total                   74.28 ms
```

```text
  query:      dog eat
  mode:       relation: eat
  excluded:   dog, eat
  answer:     meat   cos=+0.8801   (margin +0.0771)
```

The demo is a single run. The benchmark section reports medians over repeated runs.

## Benchmark

Medians over 8 repeats per query, warm process, **results/translate/benchmark.json**:

| Measurement | Median |
|---|---|
| MiniLM + linear layer + projection | 5.17 ms |
| Graph in C++ (`analogy.json`) | 0.29 µs |
| Search over 2000 × 512 | 0.30-0.36 ms |
| C++ core (graph + search, no startup) | 0.303 ms |
| C++ including process startup | 44.9 ms |
| Full CLI cycle | ≈ 55 ms |

The core is faster than the neural part by a factor of 17.1. In the CLI, however, launching a process on Windows costs tens of milliseconds: that is the command-line cost, not the graph. Calling `graph_evolve.exe --query` from an already running process, or keeping the core as a library, leaves about 0.3 ms.

One-time load: `Translator` (model, codebook, weights) takes about 0.1 s; the codebook in C++ takes 27 to 38 ms per process. The first run after idle can be noticeably more expensive (file cache, antivirus); the benchmark warms the first call separately.

Why search costs more than the graph: the analogy graph has 6 nodes, while the search computes 2000 cosines over 512 numbers, about 1 million multiplications. This matches stage 7: almost all time goes to the lexicon scan, not to the structure.

Graph, search and the full cycle are measured in separate loops, so their sum can differ by ±10%: this is timer noise and CPU frequency, not different work. On a laptop the numbers themselves vary by 10 to 20% between runs; the order of magnitude is what matters.

## C++ sources

The C++ engine is split by responsibility. The executable is still **src/cpp/graph_evolve.exe**, all CLI flags are unchanged, and C++ console output is now in English.

- **src/cpp/main.cpp** and **src/cpp/options.h**: entry and argument parsing.
- **src/cpp/graph.h** and **src/cpp/graph.cpp**: op set, DAG, executors, structural multiplier, dataset and benchmark.
- **src/cpp/evolve.h** and **src/cpp/evolve.cpp**: mutation, crossover, evolution.
- **src/cpp/bench.cpp**: default multiplication benchmark flow.
- **src/cpp/json.h** and **src/cpp/json.cpp**: JSON parsing and saving, diffgraph loader.
- **src/cpp/tasks.h** and **src/cpp/tasks.cpp**: truth tables, concept table.
- **src/cpp/words.h** and **src/cpp/words.cpp**: lexicon, word and semantic rows, retrieval.
- **src/cpp/load.h** and **src/cpp/load.cpp**: loaded-graph evaluation and load mode.
- **src/cpp/query.h** and **src/cpp/query.cpp**: `--query` mode, top-k, timers.
- **src/cpp/generate.h** and **src/cpp/generate.cpp**: `--generate`.
- **src/cpp/print.h** and **src/cpp/print.cpp**: all console output.

## Files

- **cli.py**: root entry.
- **src/python/diffgraph/minilm.py**: local BERT: safetensors, WordPiece, forward, pooling.
- **src/python/diffgraph/translate.py**: linear layer, relation operators, bridge to C++, `Translator`.
- **src/python/diffgraph/translate_cli.py**: demo, benchmark, interactive mode.
- **src/cpp/query.h** and **src/cpp/query.cpp**: `--query` mode, top-k, timers.
- **src/cpp/words.h** and **src/cpp/words.cpp**: lexicon, semantic rows, retrieval.
- **src/cpp/json.h** and **src/cpp/json.cpp**: request and response JSON.
- **src/cpp/print.h** and **src/cpp/print.cpp**: console output.
- **results/translate/minilm_to_glove100.npz**: linear layer weights.
- **results/translate/minilm_to_glove100.json**: training metrics.
- **results/translate/relation_ops.npz**: operator matrices (5 × 512 × 512).
- **results/translate/benchmark.json**: raw measurements and summary.
- **results/translate/query.json**: last request to C++.
- **results/translate/cpp_result.json**: last response from C++.

## Limitations

- Closed 2000-word vocabulary. A new word gets a vector, but the answer is still selected from the codebook. For a word outside the vocabulary the CLI prints `out of vocabulary`.
- The model is English-only. Russian text for `all-MiniLM-L6-v2` becomes `[UNK]` or WordPiece pieces at best; the interface targets English words, as does all of stage 7.
- The linear layer is not a translator. 75.93% analogies versus 90.74% for GloVe: some relations are lost when the space changes. The difference is measured.
- Relation operators cover only five verbs (`eat`, `live`, `in`, `make`, `work`), exactly those in the fact table. Other pairs use concept addition.
- This is not a dialogue system. There is no grammar, no pronouns, no multi-word questions: a request is a word, word arithmetic, or a subject plus verb pair.
- `sentence_transformers` is absent. The official path is not verified in this environment; the local implementation is checked by cosine and speed, not bit for bit against the official library.
