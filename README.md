Graph core
==========

CPU-native experiments with sparse operation graphs, text generation, and a
small associative memory engine.

Welcome to the repository. The project explores how far CPU-only computation can
go when structure is represented as a sparse graph of elementary integer
operations instead of a dense weight matrix. The graphs are built, trained, and
executed on the CPU: there is no GPU and no need to stream gigabytes of weights
from RAM on every step. The code also contains a sparse associative memory
engine (BARE), a blackboard-based circuit prototype (SCC), and tools for
checking whether the results hold up under different inputs and hardware
conditions.

The stages are developed as separate experiments. Each one has a short report
with the setup, the exact commands, the measured numbers, and the known limits.
Start with the report for the stage you care about, then use this file to build
the project and run it.

> [!IMPORTANT]
> This is a research prototype, not a general-purpose AI product. Graph-GPT is
> an order-2 or recurrent language model trained on English TinyStories and
> BlendedSkillTalk data, not an instructed LLM. BARE is a memory and locality
> prototype, and SCC uses hand-written circuits. Treat the numbers in the
> reports as measurements on the listed machine and dataset, not as general
> claims about language understanding.

Documentation
-------------

*   [Graph core](docs/graph_core.md): hand-written 4x4 multiplication on a
    sparse integer graph, plus the int, float, and vector executors.
*   [Differentiable graph](docs/differentiable_graph.md): topology training
    with Gumbel-Softmax and discrete refinement.
*   [Concept space](docs/concept_space.md): deduction on Hadamard vectors with
    confidence values.
*   [Word2Concept](docs/word2concept.md): a 500-word lexicon, role binding, and
    question answering by role.
*   [Semantic concept space](docs/semantic_space.md): GloVe embeddings projected
    into the same graph representation.
*   [Text-to-Concept](docs/text_to_concept.md): a local MiniLM encoder, a linear
    bridge to the GloVe codebook, and execution in the C++ graph.
*   [Graph-GPT](docs/graph_gpt.md): transition matrices trained for text
    generation and sampled in C++.
*   [Deep state](docs/deep_state.md): a recurrent 512-wide state across six
    layers, with training, generation, and a gender-consistency check.
*   [Graph-GPT chat](docs/chat_gpt.md): the chat model, its corpus, CPU
    inference, and held-out results.
*   [BARE](docs/bare.md): a bitwise associative memory engine with a sharded
    table and a hash codebook.
*   [BARE fuzzy/VSA](docs/bare_fuzzy.md): fuzzy context addressing, LSH
    retrieval, and sequence generation.
*   [BARE dialogue](docs/bare_dialog.md): the dialogue tasks, semantic codebooks,
    and the hybrid chat mode.
*   [SCC](docs/scc.md): a typed blackboard, hand-written circuits, a priority
    router, and deterministic verifiers.
*   [Benchmarks](docs/benchmarks.md): the common benchmark setup and measured
    throughput for the main executors.
*   [Cache residency](docs/cache_residency.md): working-set size, int8 weights,
    and the effect of evicting embeddings from L3.
*   [AST navigation and Code Assistant](docs/ast_navigation.md): a parser that
    extracts a function and its dependencies, a local Qwen edit loop, and
    compiler checks.

Corpus notes live next to the data they describe:
[data/dialog/CORPUS.md](data/dialog/CORPUS.md) and
[data/graphgpt/CORPUS.md](data/graphgpt/CORPUS.md).

Getting up and running
----------------------

The build and run scripts are PowerShell scripts and are tested on Windows 10
and 11. The C++ code is standard C++17 and can also be built with `g++`; the
scripts fall back to `g++` when MSVC is not installed.

### Requirements

*   Python 3.11 or newer. The current environment was tested with Python 3.14.
*   `torch` and `numpy` in the project `.venv`. Install them with `pip`.
*   Optional: `llama-cpp-python` and `datasets` for the baseline GSM8K scripts
    and the Code Assistant, which uses a local Qwen2.5-3B model.
*   MSVC 2022 with the C++ desktop workload, or `g++` available in `PATH`.
*   PowerShell. A CPU with AVX2 is recommended; AVX-512 kernels are selected at
    runtime when the processor supports them.

The repository is designed to work without network access when the local
models and data files are already present. `models/minilm/` contains the local
`sentence-transformers/all-MiniLM-L6-v2` files used by Text-to-Concept. The
baseline and Code Assistant scripts expect
`models/qwen2.5-3b-instruct-q4_k_m.gguf`.

### Windows

1.  Open a PowerShell window in the repository root and create a virtual
    environment:

    ```powershell
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install torch numpy
    ```

    For the optional baseline and Code Assistant scripts, also run:

    ```powershell
    .\.venv\Scripts\python.exe -m pip install datasets llama-cpp-python
    ```

2.  Install Visual Studio 2022 with the **Desktop development with C++**
    workload. If MSVC is not available, install a C++17 compiler and make sure
    `g++` is in `PATH`.

3.  Build the main C++ executable. This also builds the BARE sources linked into
    the hybrid chat mode:

    ```powershell
    .\src\cpp\build.ps1
    ```

    The build script prints `[build] compiler=...` and `[build] exe=...`, and
    removes the temporary object directory when it succeeds.

4.  Run the default multiplication benchmark:

    ```powershell
    .\src\cpp\run.ps1
    ```

    The default run checks the hand-written 4x4 multiply graph and prints the
    accuracy and throughput. Results are written to `results/` as described in
    [docs/graph_core.md](docs/graph_core.md).

The BARE and SCC prototypes have their own build scripts:

```powershell
.\src\bare\build.ps1
.\src\scc\build.ps1
```

### Other platforms

The C++ sources use C++17 and no Windows-only APIs in the core graph runtime.
On Linux or macOS, compile the source files listed in the build scripts with
`g++ -std=c++17 -O2` (and the same AVX2/AVX-512 flags where available). The
PowerShell scripts are the supported entry points; the Python tools work in any
Python environment with `torch` and `numpy` installed.

Running the stages
------------------

These commands are enough to run the main experiments. Each stage report has
more options and the exact commands used for the recorded results.

### Graph structure training

The graph targets are `parity4`, `add2`, `add8`, and `maj4`. The default
`-Train` run trains `parity4` and `add2`, then loads the graphs in C++ and checks
them against an independent implementation.

```powershell
.\src\cpp\run.ps1 -Train       # train parity4 + add2, then verify in C++
.\src\cpp\run.ps1 -Graphs      # run all saved graphs without training
.\src\cpp\run.ps1 -Concepts    # logic on Hadamard concept vectors
.\src\cpp\run.ps1 -Words       # 500-word lexicon, question by role
.\src\cpp\run.ps1 -Semantic    # GloVe, 2000 words, analogies
.\src\cpp\run.ps1 -Structural  # add8 built as a ripple-carry adder
```

`run.ps1` exits with code 0 only when every selected task reaches 100% and the
C++ check agrees with the Python implementation. Training flags such as
`--task`, `--all`, `--steps`, `--restarts`, `--seed`, and `--json` are passed to
the Python trainer. See [docs/differentiable_graph.md](docs/differentiable_graph.md)
and [docs/concept_space.md](docs/concept_space.md).

### Text-to-Concept

`cli.py` at the repository root is a thin wrapper around the Text-to-Concept
pipeline. It restarts itself through `.venv` when the current interpreter does
not have `torch`.

```powershell
.\.venv\Scripts\python.exe cli.py "king - man + woman"
.\.venv\Scripts\python.exe cli.py "dog eat"
.\.venv\Scripts\python.exe cli.py --demo
.\.venv\Scripts\python.exe cli.py --bench --repeat 8
```

The queries use English words because the MiniLM model and the GloVe codebook
are English. The first run trains the missing translation artifacts in about
2.5 seconds. See [docs/text_to_concept.md](docs/text_to_concept.md).

### Graph-GPT and chat

Trained graphs are stored in `results/graphs/`. `graphgpt.json` is the order-2
model, `graphgpt-deep.json` is the 512-wide, six-layer recurrent model, and
`graphgpt-chat.json` is the chat export.

```powershell
# 20 tokens with the deep graph
.\src\cpp\graph_evolve.exe --generate results\graphs\graphgpt-deep.json `
    --prompt "once upon a time" --tokens 20 --temperature 0.8 --top-k 5

# interactive CPU chat
.\src\cpp\graph_evolve.exe --chat

# retrain and evaluate the chat model
$env:PYTHONPATH = 'src\python'
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli train
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli eval
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli demo
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli bench --repeat 30
```

The chat model uses the stage-10 recurrence with int8 weights and AVX2 kernels
when the graph matches the expected state layout. It answers the fixed demo
prompts, but held-out free-form replies remain weak. See
[docs/deep_state.md](docs/deep_state.md), [docs/graph_gpt.md](docs/graph_gpt.md),
and [docs/chat_gpt.md](docs/chat_gpt.md).

### BARE and the hybrid chat

BARE has its own CLI for training, evaluation, generation, and hybrid search.
The dialogue data is built by the Python scripts first:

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

The hybrid mode combines BARE candidates with the Graph-GPT recurrence:

```powershell
.\src\cpp\graph_evolve.exe --hybrid
.\src\cpp\graph_evolve.exe --hybrid-eval data\bare_dialog\val_eval.txt `
    --bare-model results\bare_dialog\model-k8-semantic256.bare `
    --bare-threshold 0.2 --bare-top 16 --bare-top-m 32 `
    --hybrid-out results\bare_dialog\hybrid-eval-semantic256.json
```

The complete benchmark suites are in `src/python/experiments/`. See
[docs/bare.md](docs/bare.md), [docs/bare_fuzzy.md](docs/bare_fuzzy.md), and
[docs/bare_dialog.md](docs/bare_dialog.md).

### SCC prototype

The SCC program is a standalone blackboard and circuit engine. It does not link
a neural model.

```powershell
.\src\scc\scc.exe --selftest
.\src\scc\scc.exe --circuits
.\src\scc\scc.exe --demo --trace
```

The demo writes `results/scc/summary.json` with every circuit step and per-task
metrics. The code task regenerates `results/scc/code/patched/graph.h` and runs
the same AST parser and compiler check used by `code_assistant.py`. See
[docs/scc.md](docs/scc.md).

### Benchmarks, cache residency, and AST tools

The cache-residency benchmark measures the stage-10 model with and without L3
eviction:

```powershell
.\src\cpp\build_cachebench.ps1 -Avx2
.\src\cpp\cachebench_avx2.exe --variant i8 --tokens 500 --warmup 32 --core 4
.\.venv\Scripts\python.exe src\python\experiments\run_cache_bench.py `
    --tag avx2 --binary cachebench_avx2.exe --repeats 7 --tokens 500 --core 4
```

The AST and Code Assistant experiments are run by:

```powershell
.\.venv\Scripts\python.exe src\python\experiments\run_ast_navigation.py --repeats 1
.\.venv\Scripts\python.exe code_assistant.py --demo
```

See [docs/cache_residency.md](docs/cache_residency.md) and
[docs/ast_navigation.md](docs/ast_navigation.md).

Repository layout
-----------------

*   `src/cpp/`: the C++ graph runtime, datasets, executors, generators, chat
    mode, int8 kernels, and the cache-residency benchmark. The main executable
    is `graph_evolve.exe`.
*   `src/bare/`: the BARE hypervector kernels, sharded memory table, fuzzy
    memory, model loader, data reader, benchmarks, and CLI.
*   `src/scc/`: the SCC blackboard, circuits, router, verifiers, demos, self
    tests, and the Python AST bridge.
*   `src/python/diffgraph/`: PyTorch topology training, concept graphs, lexicon,
    GloVe, MiniLM, Text-to-Concept, Graph-GPT, and chat data and model code.
*   `src/python/experiments/`: BARE benchmark suites, cache benchmark runners,
    the C++ AST parser, and the AST navigation experiment.
*   `docs/`: one report per stage and the benchmark and prototype reports linked
    above.
*   `data/`: task files, vocabularies, corpora, and codebooks. Large generated
    files are ignored by git; the scripts that rebuild them are in `src/python`.
*   `models/`: local model files, including `minilm/` and the optional Qwen
    GGUF used by the baseline and Code Assistant scripts.
*   `results/`: trained graphs, exported weights, JSON reports, demo outputs,
    and summary files. Most generated weights are ignored by git; the graphs
    and reports needed for the C++ checks are kept.
*   `cli.py`: root entry point for Text-to-Concept.
*   `code_assistant.py`: AST resolution, local model edit, patching, and compiler
    check loop with a three-task demo.

Data, models, and results
-------------------------

The repository keeps the source and the small reports together so the C++ side
can verify the Python side. Large data files, model weights, and binaries are
reproducible and are ignored by `.gitignore`. If a command fails because a
model or dataset is missing, read the corresponding stage report for the
download command or the script that regenerates the file.

The Text-to-Concept pipeline needs `models/minilm/`. The semantic stages need
GloVe; `python -m diffgraph.sem_cli build` downloads it and writes the codebook.
The Graph-GPT and chat stages use the corpus notes in `data/graphgpt/CORPUS.md`
and `data/dialog/CORPUS.md`. The BARE and dialogue stages are rebuilt by the
scripts listed in their reports.

Checks
------

Use the following checks after changing code or generated artifacts:

*   `.\src\cpp\run.ps1 -Graphs` runs the saved graphs in C++ and exits with code
    0 only when every task reaches 100% and the independent check passes.
*   `.\src\scc\scc.exe --selftest` runs the SCC self-tests.
*   The stage reports list the Python suites, benchmark commands, and expected
    result files. The main BARE, fuzzy, and dialogue suites are in
    `src/python/experiments/`.

Limitations
-----------

*   Graph-GPT is not an LLM. It has no attention mechanism and no story plan.
    The stage-9 model is order-2; the stage-10 state model improves pronoun
    consistency but still loses the plot. Prompts must be English.
*   The chat model is a single-turn demo. Each user line resets the recurrent
    state, answers are short, and held-out free-form replies are usually
    generic. The fixed demo prompts do not show open-domain reasoning.
*   BARE is a memory and locality prototype. It does not beat the requested
    dialogue target, and its recursive and hybrid modes were measured on the
    datasets listed in the reports.
*   The semantic stages use a closed vocabulary. A word outside the codebook can
    receive a vector, but the answer is still selected from the lexicon.
*   SCC is a hand-written composition prototype. Its router is a priority table,
    its dialogue chains are authored, and its logic fragment uses positive flat
    predicates. The three demos do not estimate open-domain performance.
*   Throughput and latency numbers depend on the machine, compiler, and runtime
    dispatch. Compare runs measured on the same machine and note the reported
    setup. The main benchmark machine in the reports is an Intel Core i5-11400H
    with 16 GB RAM and Windows 11.

Licensing
---------

See [LICENSE](LICENSE) for the license terms.

Contributions
-------------

Issues and pull requests are welcome. Keep changes focused, update the affected
stage report when a measurement or command changes, and mention the command or
test used to verify the change.
