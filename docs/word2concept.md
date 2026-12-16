# Word2Concept: 500 Words, Role Unbinding

The goal is to test whether the `BIND` algebra survives vocabulary growth from 15 concepts to 500 words.

## Why

Stage 5 produced a result on 15 concepts. That is a model, not a language: the vectors there are almost automatically orthogonal, and there are 14 competitors. A real test needs 500 words, width 512, and 499 competing candidates in the answer.

## Task

A phrase is encoded as a superposition of bindings; the question is a role vector:

```text
F = S ⊗ r_who + V ⊗ r_action + O ⊗ r_what
BIND(F, r_who) = S + noise
```

The answer is one of the 500 words, selected by argmax cosine. There are three tasks: `svo1` (one clause), `svo2` (two clauses), `svo12` (a mixture; the clause switches with a neutral vector). Words are identifiers only; the graph sees `id`.

## Result

| Task | Rows | Nodes | Found by gradient | Accuracy |
|---|---|---|---|---|
| `svo1` | 15,000 | 1 | `BIND(query, fact)` | 100% |
| `svo2` | 12,000 | 2 | `BIND(q_role, BIND(q_clause, fact))` | 100% |
| `svo12` | 18,000 | 2 | `BIND(fact, BIND(q_clause, q_role))` | 100% |
| analogies `A − B + C` (stage 7) | 54 | 2 | `PLUS(MINUS(c, b), a)` | 90.74% |

The cosine of the correct word is `1/√k`, where `k` is the number of terms in the superposition: 0.5774 for one clause and 0.4084 for two. This is the ceiling, not a shortfall.

Generalization: 50 of the 500 words never appeared in training. On rows that contain them the accuracy is still 100% (4,089 / 5,658 / 7,302 rows).

## Codebook

Here the codebook needs `hash` (pseudo-random ±1), not Hadamard.

| Codebook | `svo1` | `svo12` | Answer cos |
|---|---|---|---|
| `hash` | 100% | 100% | 0.5774 |
| `hadamard` | 33.57% | 22.60% | 0.5776 |

The cosine is the same; the difference is the competitor. In a closed XOR group the unbinding noise `r_v ⊙ r_s` is again a codebook row, that is, a different word with the same norm. This creates an exact tie, and `argmax` resolves it by index. With `hash` the noise is a vector with cos ≈ 0.04, so the correct word leads every candidate.

Rule: the codebook is chosen for what is summed in the superposition. In stage 5 closure was essential; here it is harmful.

## Findings

It works: 100% on 45,000 rows, including unseen words. The structure is found by gradient and is minimal, 1 to 2 nodes.

Limits: the vectors carry no meaning (`dog` and `wolf` are no closer than `dog` and `table`), which stage 7 verified. The answer must be one of the 500 words. Speed has to be reported with two numbers: the graph takes 0.2 µs, the lexicon search about 70 µs (99.6% of the time).

## Files

The word mode still runs through **src/cpp/graph_evolve.exe**; all CLI flags are unchanged, and C++ console output is now in English.

- **src/python/diffgraph/lexicon.py**: 500 words, 6 roles, two codebooks.
- **src/python/diffgraph/word.py**: triples, clauses, distractors, row assembly.
- **src/python/diffgraph/wsgraph.py**: differentiable word graph.
- **src/python/diffgraph/wstrain.py**: training, restarts, selection by `(accuracy, -nodes, cos)`.
- **src/python/diffgraph/wsexport.py**: discrete graph, lexicon search, JSON.
- **src/python/diffgraph/word_cli.py**: CLI and demo with phrases.
- **src/cpp/words.h** and **src/cpp/words.cpp**: lexicon, word and semantic rows, retrieval; word mode row generation and argmax.
- **src/cpp/load.h** and **src/cpp/load.cpp**: loaded-graph evaluation and load mode.
- **src/cpp/print.h** and **src/cpp/print.cpp**: console output, including the word-mode verdict.
- **results/word_space.json**: training summary.
