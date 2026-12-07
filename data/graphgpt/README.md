# Graph-GPT corpus

`corpus.txt` — 1.8 MB subset of the **TinyStories** validation split, 2189
stories separated by `<|endoftext|>`.

Source: <https://huggingface.co/datasets/roneneldan/TinyStories>
(license: CDLA-Sharing-1.0).

To rebuild: download the validation split, split it on `<|endoftext|>`, and
concatenate whole stories until the file is about 1.8 MB. `load_corpus()` also
drops stories outside 16–1200 tokens, so the exact story count may vary.

`corpus.txt` is git-ignored as a reproducible download; the raw 19 MB file is
not kept.
