# Semantic concept space: real embeddings

The goal is to test whether the same algebra works when word vectors correlate by meaning rather than being nearly orthogonal.

## Why

At stage 6 the vocabulary grew to 500 words, but the vectors were pseudorandom: `dog` and `wolf` were no closer to each other than `dog` and `table`. Only the codebook changes (to GloVe), and the test is whether unbinding survives and semantics appears.

## Task

GloVe model `glove-wiki-gigaword-100` with 2000 words and 100 numbers per word. The projection to 512 components is deterministic: centering, JL `±1/√w`, normalization, scaling by `√512`. Roles and the neutral channel remain as in stage 6; only one mapping, word → vector, changes.

Four tasks: `facts1` (one fact, three questions), `facts2` (two facts in superposition), `chain` (`A > B > C`, who is in the middle), `analogy` (`A − B + C`).

## Results

| Task | Rows | Nodes | Python | C++ | Found by gradient |
|---|---|---|---|---|---|
| `facts1` | 702 | 1 | 100% | 100% | `BIND(query, fact)` |
| `facts2` | 1 404 | 2 | 100% | 100% | `BIND(q_role, BIND(q_clause, fact))` |
| `chain` | 680 | 2 | 100% | 100% | `BIND(f1, BIND(lt, fact))` |
| `analogy` | 54 | 2 | 90.74% | 90.74% | `PLUS(MINUS(c, b), a)` |

Codebook: `corr(cos) = 0.957` with GloVe; the nearest neighbour agrees for 80.5% of words. `dog → cat 0.875`, `king → throne 0.628`, `meat → chicken 0.797`.

C++ builds the table itself from the word list and matches Python on all 2 840 rows.

## Conclusion

The algebra works on real embeddings: 100% on 2 786 of 2 840 rows, with pairwise cosines up to 0.99. Unbinding remains at the theoretical level (0.584 against `1/√3 = 0.577`).

Perfect accuracy on facts comes from algebra, not from semantics: on random vectors the same tasks produce the same 100%. Meaning is required only for analogies: `A − B + C` drops from 90.74% to 0.00% on random vectors. Five of the 54 errors are semantically sensible (`brother − man + woman → daughter`); the ceiling comes from GloVe geometry, not from the graph scheme.

## Limits

There is no open vocabulary, and the answer is one of 2000 words. `chain` tests unbinding, not strict transitivity: the scheme has no variable binding.

## Files

- **src/python/diffgraph/semantic.py**: GloVe → codebook, JL projection, geometry report
- **src/python/diffgraph/semtask.py**: four tasks and row formulas
- **src/python/diffgraph/sem_cli.py**: CLI `build` / `neighbours` / `train` / `demo`
- **src/cpp/graph.h**, **src/cpp/graph.cpp**: `PLUS` and `MINUS`
- **src/cpp/words.h**, **src/cpp/words.cpp**: lexicon, word and semantic rows, retrieval
- **results/semantic_space.json**: summary of the codebook, tasks and checks
- **results/semantic/glove100-dense-w512.f32**: codebook 2009 × 512 `float32`
- **results/graphs/facts1.json**, **results/graphs/facts2.json**, **results/graphs/chain.json**, **results/graphs/analogy.json**: graphs and table specifications
