# Differentiable graph: topology from gradient

The goal is to find the structure of a computation by training instead of writing it by hand, and to establish where the method fails.

## Why

The hand-written graph showed that a sparse integer graph works. The next question is whether topology can be found rather than designed. Choosing the operation and inputs for a node is a discrete decision, so it is made soft (Gumbel-Softmax + straight-through) and hardens gradually.

## Task

Four tasks on a truth table: `parity4`, `add2`, `maj4`, `add8`. The hard basis is `AND`, `OR`, `XOR`, `NAND`, `ADD`, `MUL`, `COPY`; the probabilistic basis adds `SOFT_AND`, `SOFT_OR`, `SOFT_XOR`, `SOFT_NOT`, `AVG`, `THRESHOLD`. A discrete refinement stage follows: local search over structural edits.

## Results

| Task | Rows | Pure gradient | Final | Computed nodes |
|---|---|---|---|---|
| `parity4` (4-bit parity) | 16 | 100% | 100% | 3 |
| `add2` (2+2-bit sum) | 16 | 93.75% | 100% (after refinement) | 8 |
| `maj4` (two of four) | 16 | 81.25% | 100% (after refinement) | 4 |
| `add8` (8+8-bit sum) | 65 536 | 4.41% | 100% (built structurally) | 37 |
| `logic1` / `logic2` (stage 5) | 7 560 / 16 800 | 100% | 100% | 1 / 2 |

The check is independent: C++ builds the reference itself, and before export Python compares float and int execution bit-exactly. `add8` was checked on all 65 536 inputs.

## Conclusion

The gradient works where the answer allows partial credit. Logic and circuits up to 4 bits reach 100%, and the structure matches the known implementation (XOR tree, full adder, averaging tree).

`add8` fails: 4.41% against 0.2% for random guessing. The graph degenerated into `out8 = in7`, a copy of one input. The task requires a chain of eight coordinated carries, while both the gradient and refinement move the structure one edit at a time. Refinement does not scale either: 119 838 candidates × 9.3 ms ≈ 18.5 min per step. `add8` was built structurally (ripple-carry, 37 nodes, 100%), and the gradient result is saved in **add8.unsolved.json**.

Probabilistic nodes cost 1.4–1.6× in C++, not an order of magnitude. `maj4` must execute in `float`: `AVG` produces 0.25 / 0.5 / 0.75.

## Files

- **src/python/diffgraph/model.py**: differentiable graph, Gumbel-Softmax, DAG mask
- **src/python/diffgraph/tasks.py**: `parity4`, `add2`, `maj4`, `add8`
- **src/python/diffgraph/train.py**: restarts, temperature, soft output
- **src/python/diffgraph/refine.py**: discrete refinement (Boolean and soft)
- **src/python/diffgraph/structural.py**: ripple-carry adder
- **src/python/diffgraph/export.py**: hardening and JSON export
- **src/cpp/graph.h**, **src/cpp/graph.cpp**: op set, DAG, `int` and `float` executors, structural multiplier
- **src/cpp/tasks.h**, **src/cpp/tasks.cpp**: truth tables
- **src/cpp/load.h**, **src/cpp/load.cpp**: loaded-graph evaluation and load mode
- **src/cpp/print.h**, **src/cpp/print.cpp**: console output
- **src/cpp/json.h**, **src/cpp/json.cpp**: diffgraph loader, JSON parsing and saving
