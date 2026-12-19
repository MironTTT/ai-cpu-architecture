# Graph-GPT chat corpus

Source: the train split of **BlendedSkillTalk**, 4,819 dialogues. The dataset
card lists the license as unknown; check the source repository before
redistribution: <https://huggingface.co/datasets/blended_skill_talk>.

A row stores `previous_utterance`, `free_messages`, and `guided_messages`. The
three lists are concatenated into one alternating conversation; even turns are
the user and odd turns are the assistant. `prepare` splits by dialogue into
4,578 train and 241 held-out dialogues, then adds synthetic greeting and
simple-Q&A pairs to the training set only.

Files:

- **bst-train.parquet**: downloaded train parquet (git-ignored).
- **pairs_train.jsonl**: training user/bot pairs, real plus synthetic, with a
  `source` field.
- **pairs_val.jsonl**: held-out real user/bot pairs.
- **corpus.txt**: the requested textual form, `User: <text>` / `Bot: <text>
  <EOS>` per pair (git-ignored).
- **stats.json**: pair, token, vocabulary, and coverage counts.

The training token sequence is `<bos> <user> user tokens <bot> answer tokens
<eos>`. Synthetic text is only training data; the C++ chat engine has no
response table.

Rebuild:

```powershell
$env:PYTHONPATH = 'src\python'
.\.venv\Scripts\python.exe -m diffgraph.dialog_cli prepare
```
