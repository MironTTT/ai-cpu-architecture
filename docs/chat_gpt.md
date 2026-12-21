# Graph-GPT chat: dialogue with the stage-10 recurrence

This extension trains the stage-10 state-space model on short English conversations and adds a `--chat` mode to the C++ engine. Inference uses only the exported int8 weights, `vocab.json`, and the int8 kernels. It does not call Qwen, MiniLM, GloVe, Python, or any other model at runtime.

## Data

The source is the train split of BlendedSkillTalk (4,819 dialogues). A row contains `previous_utterance`, `free_messages`, and `guided_messages`; the three lists are concatenated into one alternating conversation, even turns are the user, odd turns are the assistant. Pairs with an empty side or more than 80 tokens on either side are skipped (14 pairs). The split is by dialogue: 4,578 train dialogues and 241 held-out dialogues. File-level notes are in **data/dialog/CORPUS.md**.

- Real training pairs: 30,217.
- Held-out validation pairs: 1,606.
- Synthetic training pairs: 4,320.
- Training tokens: 963,096; validation tokens: 52,133.
- Vocabulary: 11,443 tokens, built with `min_count=2` and `max_words=15000`; held-out coverage is 98.34%.
- Skipped pairs: 14.

The textual training file **data/dialog/corpus.txt** uses the requested format:

```text
User: <text>
Bot: <text> <EOS>
```

The model consumes the same pair as tokens:

```text
<bos> <user> user tokens <bot> answer tokens <eos>
```

The role labels are special tokens, not words. The order is `<pad>=0`, `<bos>=1`, `<unk>=2`, `<eos>=3`, `<user>=4`, `<bot>=5`. The loss is masked before `<bot>`: the user tokens still update the recurrent state, but only answer tokens and `<eos>` contribute to cross-entropy.

The synthetic groups cover the required prompts and paraphrases: greetings, `How are you?`, `What games do you know?`, `Tell me about yourself`, `What is your name?`, plus simple questions about capabilities, hobbies, location, food, and thanks. Required prompts and their paraphrases are repeated more often than the other synthetic groups. Synthetic pairs are training data only; the C++ engine contains no prompt-to-answer table.

Tokenization is word-level, the same tokenizer as stage 9: lowercase words with inner apostrophes and the punctuation marks `. , ! ? ; :`. There is no BPE.

## Model and training

The model is the stage-10 recurrence, unchanged in shape:

```text
u      = codebook[word]
for l = 1..6:
    s_l = s_l @ A_l + u @ B_l + b_l
    u   = u + tanh(s_l)
z      = u @ M_out
p(next) = softmax(scale * cos(z, codebook))
```

`A_l` is parameterized as a diagonal per-channel decay during training and exported as a dense diagonal matrix; `B_l`, `b_l`, and `M_out` are trainable. The codebook is 11,443 × 512 and is learned end to end. There is no attention and no external embedding.

The run used a batch of 64, AdamW with learning rate 3e-3 (cosine to 5%), weight decay 1e-4, gradient clipping 1.0, label smoothing 0.02, and 14 epochs. Training ran on an RTX 3050 Laptop with 4 GB of VRAM using CUDA PyTorch, at about 100 to 108 seconds per epoch (1,450.7 seconds total). The 6-layer, 512-wide model fits in that GPU; the 4-layer fallback was not needed. The model has 7,699,969 parameters.

The best validation checkpoint is epoch 7. Training loss continued to fall after that point, but validation metrics got worse, so later epochs overfit.

| Metric | Value |
|---|---|
| Best epoch | 7 / 14 |
| Validation top-1 (answer tokens and `<eos>`, CPU reload) | 24.11% |
| Validation perplexity | 81.29 |
| Unigram top-1 baseline | 1.54% |
| Held-out generated exact matches | 0 / 1,606 |
| Held-out generated token F1 | 0.157 |
| C++ CPU speed, greedy, 150 turns | 1,534.7 tokens/s |
| C++ time per token | 0.652 ms |
| Int8 chat bundle | 7,640 KiB |

The top-1 number is over response tokens and `<eos>`. The training run evaluated on the GPU with TF32 and reported 24.13%; reloading the same checkpoint on CPU gives 24.11%, a 0.02-point difference. The held-out generation numbers come from the deployed int8 C++ engine: for every validation pair, the user text was sent through `--chat` with greedy sampling and the reply was compared with the reference answer. Token F1 is the multiset F1 of unigram tokens between the generated reply and the reference. Replies are grammatical, but they are often generic and do not match the reference; `I like to read.` is a common answer. This is the main quality limitation, and the next section states it explicitly.

## C++ chat mode

Build the engine as usual, then start the interactive loop from the repository root:

```powershell
.\src\cpp\build.ps1
.\src\cpp\graph_evolve.exe --chat
```

The mode loads **results/graphgpt/chat/meta.json**, **vocab.json**, and the int8 files. It tokenizes the input through the vocabulary map, maps unknown tokens to `<unk>`, resets the recurrent state, warms it with `<bos> <user> ... <bot>`, and samples answer tokens until `<eos>`. `PAD`, `BOS`, `UNK`, `<user>`, and `<bot>` are excluded from the candidates; `<eos>` is allowed. Sampling uses `--temperature`, `--top-k`, and `--repeat-penalty`. The chat default is 48 generated tokens; `--tokens N` overrides it. `exit` and `quit` end the loop.

`--chat-dir DIR` selects another export directory. The int8 engine is selected at runtime; `--scalar` forces the scalar fallback. The route through the engine is the same int8 AVX2 kernel path used by the stage-10 generator, but the chat files are read directly instead of being quantized from float at startup.

Each reply prints timing and speed:

```text
User: Hello
Bot: Hello! How are you?
  [chat] tokens=6 steps=7 eos=1 unk=0 prompt_ms=0.60 gen_ms=5.29 speed=1322.9 tok/s

User: What games do you know?
Bot: I know chess, football, and video games.
  [chat] tokens=10 steps=11 eos=1 unk=0 prompt_ms=1.16 gen_ms=6.80 speed=1616.7 tok/s

User: How are you?
Bot: I am fine, thank you.
  [chat] tokens=7 steps=8 eos=1 unk=0 prompt_ms=0.89 gen_ms=4.61 speed=1736.6 tok/s
```

The five fixed demo prompts all produce the expected replies under greedy sampling:

```text
User: Hello
Bot: Hello! How are you?
User: What games do you know?
Bot: I know chess, football, and video games.
User: How are you?
Bot: I am fine, thank you.
User: Tell me about yourself
Bot: I am an AI assistant.
User: What is your name?
Bot: My name is GraphBot.
```

The speed measurement in the table is from 30 repetitions of those five prompts, 150 turns and 1,170 decode steps (including the final `<eos>` step). The engine reports `engine=int8-avx2`. Prompt warmup is roughly 0.6 to 1.2 ms per turn.

## Extraction and inference files

The export directory **results/graphgpt/chat/** contains both formats:

- **codebook.i8**, **codebook.scales.f32**, **codebook.norms.f32**: int8 word codebook with per-row scales and norms.
- **b-1.i8** to **b-6.i8** and **b-1.scales.f32** to **b-6.scales.f32**: input matrices and row scales.
- **a-1.diag.f32** to **a-6.diag.f32**: diagonal decay vectors.
- **bias-1.f32** to **bias-6.f32**: biases.
- **out.i8**, **out.scales.f32**: output projection and row scales.
- **meta.json**: shapes, scale, special tokens, and the file naming pattern.
- **vocab.json**: special tokens and the 11,443-word vocabulary.
- **codebook-w512.f32**, **codebook-w512.json**, **a-*-w512.f32**, **b-*-w512.f32**, **bias-*-w512.f32**, **output-w512.f32**: float32 copies for the generic generator and for inspection.
- **model.pt**: best validation checkpoint.
- **train.json**: history, best metrics, parameter count, and pair counts.
- **demo.txt**, **demo.json**, **demo-python.json**: fixed demo output from C++ and the Python reference.
- **eval.json**: CPU reload of the best checkpoint (validation top-1, perplexity, demo).
- **bench.json** and **valgen.json**: speed and held-out generation reports.
- **results/graphs/graphgpt-chat.json**: the same model as a diffgraph file (`state_layers: 6`).

Quantization is symmetric per row: `scale = max(abs(row)) / 127`, `q = clip(round(row / scale), -127, 127)`. This matches `kernels::quantizeRow`. The C++ chat engine uses the int8 files directly.

## Reproduce

Prepare the pairs and vocabulary (needs `pyarrow`; the included `.venv` is enough):

```powershell
$env:PYTHONPATH = 'src\python'
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli prepare
```

Train and export (use a Python environment with CUDA PyTorch for `--device cuda`; the included `.venv` has CPU-only torch, and `--device cpu` also works):

```powershell
$env:PYTHONPATH = 'src\python'
python -m diffgraph.dialog_cli train --epochs 14 --batch 64 --device cuda
```

Build and run the CPU demo, benchmark, and held-out generation check:

```powershell
.\src\cpp\build.ps1
$env:PYTHONPATH = 'src\python'
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli demo
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli bench --repeat 30
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli validate
```

## Limitations

- The model is not a general chatbot. The five fixed demo prompts are in the synthetic training data, so their exact replies demonstrate that the exported weights and the C++ recurrence reproduce trained behavior, not open-domain reasoning. Held-out free-form replies are usually short and generic: token F1 is 0.157 with no exact matches on 1,606 held-out turns.
- Validation top-1 is 24.11% on CPU reload and perplexity is 81.29. This is far from an LLM. The state is 512 wide with 6 layers, and there is no attention, plan, or fact lookup.
- The chat is single-turn. Every user line resets the state and starts again from `<bos> <user>`. The engine can carry state between tokens, but training examples are single exchanges, so multi-turn history is not trained or used by `--chat`. Held-out validation still scores every pair from the held-out dialogues, including later turns whose reference answer depends on earlier context. The model cannot see that context, which is one reason the held-out token F1 is low.
- The vocabulary is 11,443 word-level tokens. Held-out coverage is 98.34%; unknown input words become `<unk>`. There is no morphology and no BPE.
- Topics are limited by the BlendedSkillTalk and synthetic training pairs. English only.
- BlendedSkillTalk rows concatenate sections that were collected in different contexts. Many extracted user/bot pairs are not tightly coherent; the dataset noise is visible in the responses. Fourteen empty or over-long pairs were skipped.
- Answers are short. The model predicts `<eos>` after a few tokens in most cases, and `--tokens` caps the answer when it does not.
- The trained checkpoint overfits after epoch 7. Training loss falls to 3.39 by epoch 14, while validation top-1 falls to 23.34% and perplexity rises to 96.56%. The exported checkpoint is epoch 7.
- The int8 export loses information relative to float32. All five fixed demo replies and the speed measurements use the int8 path; the validation top-1 and perplexity are from the float32 checkpoint.
- Detokenization restores `I`, `AI`, and `GraphBot` capitalization as a display rule. It is not a response table.

## Files

- **src/python/diffgraph/dialog_data.py**: BlendedSkillTalk pair extraction, synthetic pairs, vocabulary and splits.
- **src/python/diffgraph/dialoggpt.py**: stage-10 model reuse, training, evaluation, generation and int8 export.
- **src/python/diffgraph/dialog_cli.py**: `prepare`, `train`, `eval`, `demo`, `bench`, and `validate` commands.
- **src/cpp/chat.h**, **src/cpp/chat.cpp**: `--chat` mode, int8 loader, tokenizer lookup and sampling loop.
- **src/cpp/options.h**, **src/cpp/main.cpp**, **src/cpp/print.h**, **src/cpp/print.cpp**: option parsing, dispatch, stdin handling and help text.
- **src/cpp/generate.cpp**: `detokenizeCpp`, including display capitalization.
- **src/cpp/build.ps1**, **src/cpp/Makefile**, **src/cpp/CMakeLists.txt**: `chat.cpp` added to all builds.
- **data/dialog/**: **bst-train.parquet**, **pairs_train.jsonl**, **pairs_val.jsonl**, **corpus.txt**, **stats.json**.
- **results/graphgpt/chat/**: int8 weights, float32 copies, vocab, checkpoint, metrics and demo reports.
- **results/graphs/graphgpt-chat.json**: exported diffgraph.
