# Graph core: multiplication on a sparse operation graph

Goal: a sparse integer graph multiplies 4-digit numbers on the CPU without
matrices, a GPU, or weights streamed from RAM.

## Why this shape

The first stage sets the base for the rest of the project. Computation is
structure, not dense weights. The graph is a flat array of nodes, every edge
points strictly backwards, and execution is one linear pass, O(N) per example.

Node values are 32-bit integers. There are no floating-point weights anywhere in
the integer path, so the whole graph plus its value buffer stays resident in L1.

## Task

Long multiplication assembled by hand: 8 input digits, 8 output digits. Carries
cascade between columns:

```
s_k = colsum[k] + carry_{k-1};  digit_k = s_k % 10;  carry_k = s_k / 10
```

A carry is an integer, not a digit. A 4×4 column sum peaks near 234, so the
carry reaches about 23, which is why `carry_k` feeds the next column as an
ordinary value rather than being clamped to a decimal digit.

## Result

- Nodes and edges: 55 / 78, 133 parameters.
- Accuracy: 100% (8000/8000 digits, 1000/1000 examples).
- Speed: about 11.7 million examples per second, 0.085 µs per example.
- Graph plus value buffer: about 880 bytes.

Generalization: 1 to 9 digits all reach 100%, with 7 to 215 nodes. Node count
grows quadratically with the digit count.

## Conclusion

The cascaded adder works: full accuracy at every width, and execution time grows
linearly with the node count. Three executors share one engine: int, float, and
the vector executor (`float[width]`) used by concept graphs.

What did not work: evolving the structure from scratch. Over 15 generations
fitness rose from 0.096 to 0.166, but the multiplication algorithm never
appeared. The structure was therefore written by hand.

## The bug that was there

The Python version computed the carry but never connected it: `DIV10` nodes were
created after the column sums were assembled. The fix passes `carry_k` explicitly
into column `k+1`.

## Files

- `src/cpp/graph.h`: node and graph model, op table, three executors.
- `src/cpp/graph.cpp`: structural multiply graph, dataset, benchmark, cascade
  analysis.
- `src/cpp/evolve.cpp`: random start, mutation, crossover, fitness, selection.
- `src/cpp/bench.cpp`: default mode that builds, benchmarks, and reports the
  graph.
- `src/cpp/print.cpp`: all console output.
- `src/cpp/build.ps1`, `src/cpp/Makefile`, `src/cpp/CMakeLists.txt`: build entry
  points.
- `src/python/graph_evolve.py`: historical (buggy) version, the "before"
  reference.
- `results/graph_cpp_results.json`: machine-readable result.
