# Graph-GPT: text generation by walking the graph

Stage 9 adds word-by-word text generation: the graph produces one word per execution, without a transformer, attention, or reading gigabytes of weights. One generation step is one graph execution: the next-word operator is applied to the vectors of the last words, the result is searched in the codebook, a word is selected, and the loop repeats.

This stage does not change the executor: three operations (`MAT`, `BIAS`, `TANH`) and a `--generate` mode were added.

> Stage 10 update. Order 2 is replaced by a linear state-space recurrence: a 512-wide state with 6 layers, 13 matrix multiplications per token, and gender consistency of 84% versus 59% for the order-2 model. See [`deep_state.md`](deep_state.md). The numbers below remain the baseline for comparison, and **results/graphs/graphgpt.json** still executes (the mode is selected by the `state_layers` field).

> Chat extension. [`chat_gpt.md`](chat_gpt.md) trains the same stage-10 recurrence on user/bot pairs and adds the C++ `--chat` mode with an int8 export and `vocab.json`.

## What was trained

The corpus is TinyStories (simple English stories), 1.8 MB, 2189 stories. Tokenization: lowercased words and the punctuation marks `. , ! ? ; :`; rare words are replaced with `<unk>`. The vocabulary has 3693 tokens, including `<pad> <bos> <unk> <eos>`.

The model is not an LLM. It is a linear order-2 transition with a nonlinearity:

```text
e_i = normalize(E[word_i])                  # codebook: 3693 × 512
h   = tanh(e_1 @ M1 + e_2 @ M2 + b)         # M1, M2: 512 × 512
z   = normalize(h @ M_out)                  # M_out: 512 × 512
p(next) = softmax(scale · cos(z, E[word]))  # nearest codebook word
```

In total, about 2.7 million parameters: a 3693×512 codebook, three 512×512 matrices, and a bias. Training uses PyTorch, AdamW, 8 epochs, and cross-entropy over cosine. Only numbers are moved to C++: the `.f32` codebook, three `.f32` matrices, the bias, and the logit scale.

Order 2 means the next word depends on the two previous words. That is enough for coherent sentences but not for a story plan: the model does not remember whom it called `he` and does not keep the plot.

## Graph in C++

```text
input 0: word vector t-1 ── MAT(M1) ─┐
                                     ├─ PLUS ─ BIAS ─ TANH ─ MAT(M_out) ─→ z
input 1: word vector t-2 ── MAT(M2) ─┘
```

`MAT` multiplies a vector by a 512×512 matrix, `BIAS` adds a vector, and `TANH` is the nonlinearity. The output `z` is compared by cosine with all 3693 codebook words.

## Generation and temperature

```powershell
# 20 words, as in the task
.\src\cpp\graph_evolve.exe --generate results\graphs\graphgpt.json `
    --prompt "once upon a time" --tokens 20 --temperature 0.8 --top-k 5

# demo of 5 to 10 sentences (from the project root)
.\src\cpp\run.ps1 -Generate --demo

# long text with parameters
.\src\cpp\graph_evolve.exe --generate results\graphs\graphgpt.json `
    --prompt "the little dog" --tokens 140 --sentences 8 `
    --temperature 0.9 --top-k 8 --repeat-penalty 1.15 `
    --out results\graphgpt\demo.json
```

Sampling works as follows:

1. logits are the cosine multiplied by `scale`;
2. division by `temperature`: `T < 1` sharpens the distribution, `T > 1` flattens it; as `T → 0` the result is argmax;
3. a penalty for words repeated from the last 8 tokens;
4. a choice from the `top-k` best by softmax.

Temperature is what produces variation: at `T=0.8` the model sometimes takes the second or third word instead of the most likely one. At `T=0.1` the text degenerates into a repeated construction; at `T=1.2` coherence drops and phrases become loose.

Example of real C++ output (`--demo`, seed 42, 7 sentences):

> Once upon a time there was a little girl named lily. She was so excited. He
> asked his mom and dad said, I have a new toy. One day, lily saw a small boy
> named timmy. He wanted to do something else. One day, he saw that the cat,
> and it was so surprised when he got a towel and ran away. The end.

This is a coherent children's story with a setup and an ending, but the main limitation is visible: "lily" becomes "he", and the plot changes in the middle. The model chooses a plausible next word; it does not remember a plan.

## Results

| Metric | Value |
|---|---|
| Corpus | 1.8 MB, 2189 stories, 368,420 training tokens |
| Vocabulary / width | 3693 / 512 |
| Parameters | ~2.7M (codebook + three matrices + bias) |
| Top-1 next word (val) | 29.44% (unigram 1.79%) |
| Perplexity (val) | 37.16 |
| C++ speed | ~1.1 ms/token (graph + search over 3693 words) |

Top-1 is 16 times the unigram rate: the model does use previous words, not frequencies. But 29.44% is not LLM quality: errors are visible in the text as lost pronouns and repetitions.

## Limitations

* This is not dialogue and not an LLM. There is no attention, no plan, and no memory beyond the two previous words. The model does not answer questions or follow instructions.
* English only. The corpus is English, so prompts must be English (for example `--prompt "dog"`). There is no Russian codebook at this stage.
* Word-level model. Word forms are separate tokens; there is no morphology.
* Repetitions. Long text can loop; `--repeat-penalty` helps but does not remove the cause.
* Speed. Codebook search is about 70% of the step time; this is the same cost as at stage 7, and it grows linearly with the vocabulary.
* 2.7 million parameters versus billions in LLMs: a quality comparison is meaningless; only step cost and size can be compared.

## Files

* **data/graphgpt/corpus.txt**: TinyStories corpus, 1.8 MB.
* **src/python/diffgraph/graphgpt.py**: tokenization, model, training, export.
* **src/python/diffgraph/graphgpt_cli.py**: `python -m diffgraph.graphgpt_cli train|demo`.
* **results/graphgpt/codebook-w512.f32**: codebook 3693×512, `float32`.
* **results/graphgpt/transition-{1,2}-w512.f32**: transition matrices.
* **results/graphgpt/output-w512.f32**: output projection.
* **results/graphs/graphgpt.json**: graph for C++.
* **results/graphgpt/train.json**: training history and metrics.
* **src/cpp/graph.h**, **src/cpp/graph.cpp**: `MAT`, `BIAS`, `TANH`, and DAG execution.
* **src/cpp/generate.h**, **src/cpp/generate.cpp**: generation loop, temperature, top-k, repetition penalty.
* **src/cpp/main.cpp**: entry point and flag parsing.
* **src/cpp/graph_evolve.exe**: built executable; all CLI flags are unchanged.
