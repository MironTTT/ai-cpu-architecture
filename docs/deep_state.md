# Deep state: linear recurrence instead of two words (stage 10)

Stage 10 removes the main limitation of stage 9: the model looked at exactly two previous words. The graph now has a hidden state, a 512-wide vector that updates on every word and carries the whole history.

This is not attention and not MCTS. It is a linear state-space recurrence of the kind used in Mamba and RWKV: one step is an affine transformation of the state plus the input, and the graph has 6 state layers. Stage 9 ([`graph_gpt.md`](graph_gpt.md)) remains the baseline for comparison: its graph and numbers are still available.

> Dialogue extension. [`chat_gpt.md`](chat_gpt.md) uses the same recurrence for a single-turn chat demo and adds `--chat` to the C++ engine.

## What is computed

```text
u        = e[word]                           # word vector from the 3693 × 512 codebook
for l = 1..6:
    s_l  = s_l @ A_l + u @ B_l + b_l         # A_l, B_l: 512 × 512, trainable
    u    = u + tanh(s_l)                     # residual stream into the next layer
z        = u @ M_out                         # 512 × 512
p(next)  = softmax(scale · cos(z, E[word]))  # same as stage 9
```

The input order is 1: only the current word is fed. Everything else the model has to remember itself; otherwise the gain could not be distinguished from access to the target word. For this reason top-1 is not the main metric of this stage. The main metric measures consistency over a long distance (see Results).

`A` is a trainable matrix, but not a free one: during training it is parameterized as the diagonal `sigmoid(a)` (per-channel decay, initial value 0.98). This is not a speed shortcut but a stability condition: the first version with a dense free `A` at 160 BPTT steps reached a spectral radius > 1, the state went to infinity, and val perplexity became `nan`. Mamba (diagonal `A`) and RWKV (decay) use the same construction. The graph still exports a dense 512 × 512 matrix, so each step performs a full `MAT` at the cost requested in the task.

Why 6 layers: depth is the only way the state can rewrite itself between two words. 6 is the upper bound of the requested range 4 to 6; the step cost is `2·6+1 = 13` matrix multiplications.

Cost: 13 × 512² = 3.4 million MAC per token versus 3 × 512² = 0.79 million at stage 9, exactly 4.3 times more arithmetic per token.

## Graph in C++

```text
input 0: word t ── MAT(B_1) ─┐
                             ├─ PLUS ─ BIAS(b_1) ─ TANH ─┬─ PLUS(word t) ─ input to layer 2
input 1: s_1 ──── MAT(A_1) ──┘                           └─→ output 1: new s_1
...
output of layer 6 ── MAT(M_out) ─→ output 0: z
```

Layers 2 to 6 repeat the same pattern. Nodes: 44 (7 inputs + 6 × 6 operations + 1 output), matrices: 13, bias vectors: 6. The graph is static: the same DAG executes on every word, and only the input values change. The six state layers (`s_1..s_6`) live in C++ between executions, which is the recurrence: `state_layers` in the JSON tells the executor that there are `1 + L` inputs and the same number of outputs; the first output holds the logits and the rest are the new states.

Older graphs execute as before: the mode is selected by the `state_layers` field (0 or absent means the previous order-2 model).

The prompt passes through the recurrence as a whole: prompt plus generation is one continuous history, not a seed made of the last two words. Prompt warmup time is printed separately, for example `prompt warmup: 4 words, 5.9 ms`.

## Training

* Corpus: TinyStories, 2189 stories, 371,118 tokens.
* Vocabulary: 3693 tokens (`min_count=3`), coverage 99.27%.
* BPTT window: 160 tokens, the first 32 are state warmup (masked in loss).
* Batch / epochs: 16 / 10.
* Optimizer: AdamW, lr 3e-3 (cosine to 5%), wd 1e-4, clip 1.0.
* Parameters: 3,731,969.
* Epoch time: ~300 s (6 CPU cores, no GPU).

Batch 16, not 48: the corpus fixes the number of tokens per epoch, so a smaller batch gives three times as many optimizer steps in the same time. This matters: with batch 48 the model barely reached 10% top-1 after three epochs, which looked like an architecture failure but turned out to be a lack of steps.

The best epoch is saved to **results/graphgpt/deep/model.pt** after every epoch, so the run can be interrupted without losing the result.

## Results

Both models were trained on the same corpus and evaluated on the same 109 held-out stories. Pair-accuracy is described in the first bullet below.

| Metric | Stage 9 (2 words) | Stage 10 (state) |
|---|---|---|
| Parameters | 2.68M | 3.73M |
| Top-1 next word (val) | 29.44% | 27.41% |
| Perplexity (val) | 37.16 | 50.43 |
| Unigram (for scale) | 1.79% | 1.76% |
| Gender: pair-accuracy | 59.07% | 84.33% |
| Gender: pair after a name (n=598) | 61.37% | 78.76% |
| Gender: pronoun in argmax | 42.26% | 54.01% |
| Gender: correct pronoun in argmax | 25.77% | 46.75% |

Two results stand out.

* Gender consistency rose from 59.07% to 84.33%, a gain of 25 points. Pair-accuracy means that at every position where the answer should be a pronoun, the model must score the pronoun of the correct gender above the opposite one (`she` above `he` after `Lily`). The two-word model stops at 59%: the name is outside its window, so it chooses a pronoun by overall frequency. The state model reaches 84%. After a name (the cleanest slice, 598 positions) it reaches 78.76% versus 61.37%.
* The cost appears in next-word prediction. Top-1 fell by 2.03 points (29.44 to 27.41), and perplexity rose from 37.16 to 50.43. The two-word model has two inputs of 512 numbers and 3 matrix multiplications; the deep model has one input and 13 multiplications, and it first has to learn to store the word itself in the state. The curve has not reached a plateau: 26.98%, 27.41%, 27.19% at epochs 8 to 10 with lr 3e-3, so the decline can still be recovered. The obvious next step is a second series with a lower lr through `--resume`; that is not included here, and the numbers above are the result of one 10-epoch series.

## Demo: 100 sentences

```powershell
python -m diffgraph.graphgpt_cli demo --graph results\graphs\graphgpt-deep.json `
    --tokens 2600 --sentences 100 --seed 42 --out results\graphgpt\demo-deep.json
```

The C++ engine generated 1203 tokens in 100 sentences (seed 42, `T=0.9`, `top-k=8`, `repeat-penalty=1.15`). The opening:

> Once upon a time decided it went to play on. When he was a long while, but he
> decided to try it to be extra hard. He went up with the next day, and he went
> to his park. When the sun was time he saw a big tree with his friend, but he
> had been time to play. When tom was playing with his friends, he saw a big
> tree! Tom went on a long time. He wanted to help the top, so he tried to climb
> it with his tree. The squirrel tried to reach, but it fell down and fell. The
> tree, but he heard a noise. Oh no, you! Don't worry, I can help me? The bird
> replied, I will get some honey to help? The tree, I found my leg. But the tree
> was still scared for help. His leg, he climbed up the tree and said. Then, the
> top was so happy to help.

| Demo (100 sentences) | Stage 9 | Stage 10 |
|---|---|---|
| Tokens | 1035 | 1203 |
| Pronouns in the text | 90 | 108 |
| Agreeing with the last mention | 57.8% | 92.6% |
| Gender switches | 12 | 8 |

The difference is visible in the third sentence. The two-word model:

> Once upon a time there was a little girl named lily. *She* was so excited.
> *He* asked his mom and dad said, I have a new toy.

The state model keeps the character: Tom remains `he` for a hundred sentences, including dialogue and scene changes. Its errors are of another kind: not losing the character but grammar and plot retention, such as "Don't worry, I can help me?" and repeated "They had a big day".

The remaining 7.4% of disagreements in the demo are mostly new characters appearing ("the bird ... she", "mom ... he"), where the model has no single correct answer. The full list of switches is in **results/graphgpt/eval-deep.json** (`demo.flips`).

## Speed

Same binary, one machine (i5-11400H, 6 threads), 500 tokens, two runs (difference < 1%). "Graph" is DAG execution per token; "search" is cosine over the 3693 codebook words.

| Model | Graph | Search | Total per token |
|---|---|---|---|
| Stage 9 (3 matrices) | 248 µs | 655 µs | 0.90 ms |
| Stage 10 (13 matrices) | 1151 µs | 661 µs | 1.81 ms |

The task expected the step time to rise from 1 ms into the 2 to 3 ms range. The result is 1.81 ms: the graph became exactly 4.6 times more expensive (13 matrices versus 3, as the arithmetic predicts), but codebook search is shared by both models and takes 36% of the step, so the total is 2.0× rather than 4.6×. That is about 550 tokens/s on six CPU cores.

Between steps the state is carried with `memcpy` over 512 numbers per layer: 12 copies of 2 KB per token, less than 1% of step time. Buffers are allocated once for the whole run; there are no allocations in the generation loop.

## Limitations

* This is still not an LLM. There is no attention, no story plan, no dialogue. The model predicts a word from a 512-dimensional state, and on long text it does not hold the plot, although it does hold the character's gender.
* Top-1 and perplexity are worse than at stage 9 (27.41% / 50.43 versus 29.44% / 37.16). The trade is deliberate: +25 points of pair-accuracy at a cost of 2 points of top-1. Top-1 can be recovered and surpassed with more epochs, at about 5 minutes of CPU per epoch, but that is not free.
* Diagonal `A`. A dense `A` is unstable at 160 BPTT steps (`nan` was observed). The matrix in the graph is dense, but by value it is diagonal: 512 × 512 numbers, 512 of them nonzero. The cost is 512² multiplications per token, which mathematically could be reduced to 512.
* State memory is limited by decay. At `A ≈ 0.98` the effective memory is about 50 tokens; on the 1200-token demo, distant details are lost. The fix is input selectivity (as in Mamba), not depth. That is the next stage and is not present here.
* English only. The TinyStories corpus is English, and there is no Russian codebook.
* Validation differs from stage 9. Here perplexity is computed over the whole story from a zero state (up to 1200 tokens), not over a two-word window. The numbers 37.16 and 50.43 are comparable as "how confidently the model predicts the next token", but they are not the same task.
* Training speed. About 50 minutes for 10 epochs versus about 2 minutes at stage 9: a deep step is 13 matrix multiplications × 160 time steps, and on CPU small matrices are bound by launch overhead, not arithmetic.

## Files

* **src/python/diffgraph/statelm.py**: recurrent model, BPTT, export, gender metric.
* **src/python/diffgraph/graphgpt_cli.py**: `train`, `eval`, `check`, `demo`.
* **src/cpp/generate.h**, **src/cpp/generate.cpp**: generation loop, state carry between steps, prompt warmup, `--ignore-eos`.
* **src/cpp/graph.h**, **src/cpp/graph.cpp**: DAG execution, `state_layers` inputs and outputs.
* **src/cpp/json.h**, **src/cpp/json.cpp**: graph loading, including `state_layers`.
* **src/cpp/main.cpp**: entry point and argument parsing.
* **results/graphgpt/deep/model.pt**: weights (best epoch).
* **results/graphgpt/deep/codebook-w512.f32**: codebook 3693×512.
* **results/graphgpt/deep/a-{1..6}-w512.f32**: decay matrices `A_l`.
* **results/graphgpt/deep/b-{1..6}-w512.f32**: input matrices `B_l`.
* **results/graphgpt/deep/output-w512.f32**: output projection.
* **results/graphgpt/deep/bias-{1..6}-w512.f32**: layer biases.
* **results/graphs/graphgpt-deep.json**: graph for C++ (`state_layers: 6`).
* **results/graphgpt/eval-{deep,trans}.json**: metrics for both models plus demo.
* **results/graphgpt/demo-{deep,trans}.json**: 100-sentence texts.
