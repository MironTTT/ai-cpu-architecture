# Concept Space: Deduction on Vectors

The goal is to verify that the binding algebra produces inference, not only arithmetic.

## Why

The CPU performs arithmetic on its own. The value of the graph is structure for inference: "all men are mortal" plus "Socrates is a man" yields "Socrates is mortal". The input here is not bits but concept vectors with confidences.

## Task

Concepts are 15 rows of a Hadamard `±1` matrix of width 16. The properties that carry the inference:

```text
h_i ⊙ h_j = h_{i xor j}          BIND: the product of two concepts is again a concept
(w_f·h_A) ⊙ (w_r·h_{A⊕B}) = w_f·w_r·h_B    Modus Ponens: one binding
```

Confidence is a multiplier; negation is the sign of the vector. Modus Tollens therefore needs no separate operation: the same `BIND` structure with a negative input. The readout is similarity to the query: `clamp(mean(x·query), 0, 1)`.

## Result

| Task | Rows | Nodes | Accuracy | Confidence error |
|---|---|---|---|---|
| `logic1` (MP, MT, distractors) | 7,560 | 1 | 100% | 1e-8 |
| `logic2` (chain of two rules) | 16,800 | 2 | 100% | 1e-8 |

The structure is found by gradient, not hand-coded:

```text
logic1:  n0 = BIND(rule, fact)
logic2:  n0 = BIND(rule1, fact);  n1 = BIND(n0, rule2)
```

## Socrates demo

The Python CLI prints English labels; the transcript is reproduced verbatim.

```text
MP             confidence 1.000   expected: Socrates is mortal (1.00)    ok
MP 0.9×0.9     confidence 0.810   expected: Socrates is mortal (0.81)    ok
MT             confidence 0.800   expected: Socrates is not a man (0.80) ok
does not follow confidence 0.000   expected: Socrates is Greek (0.00)     ok
greek -> man -> mortal: confidence 0.729  (expected 0.729)
greek -> man -> dog:    confidence 0.000  (expected 0.000)
```

## Findings

`BIND(rule, fact)` is Modus Ponens written in Hadamard algebra. Confidence passes through the structure linearly, with an error of 1e-8. The same graph serves one-step and two-step inference: the short chain is fed a neutral rule.

This works because the inference has a partial signal: a node that has bound two of the three concepts already scores better than random. The intermediate carry in `add8` has no such credit.

Limits: 15 concepts and 6 channels are a model, not a language. There are no quantifiers, variables or scopes here.

## Files

The engine entry and flag parsing are in **src/cpp/main.cpp** and **src/cpp/options.h**. The executable is still **src/cpp/graph_evolve.exe**, all CLI flags are unchanged, and C++ console output is now in English.

- **src/python/diffgraph/concept.py**: Hadamard codebook, algebra, `logic1` and `logic2` tables.
- **src/python/diffgraph/csgraph.py**: differentiable concept graph (vector nodes).
- **src/python/diffgraph/cstrain.py**: training, curriculum, refinement.
- **src/python/diffgraph/csexport.py**: discrete graph, NumPy execution, JSON.
- **src/python/diffgraph/concept_cli.py**: CLI and the `--demo` Socrates example.
- **src/cpp/graph.h** and **src/cpp/graph.cpp**: op set (`BIND`, `BLEND`, `NEG`, `GATE`), `executeConceptInto`.
- **src/cpp/tasks.h** and **src/cpp/tasks.cpp**: truth tables, concept table.
- **src/cpp/load.h** and **src/cpp/load.cpp**: loaded-graph evaluation and load mode.
- **src/cpp/print.h** and **src/cpp/print.cpp**: console output.
- **results/concept_space.json**: training summary.
