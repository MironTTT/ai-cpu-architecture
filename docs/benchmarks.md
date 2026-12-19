# Performance benchmarks

The benchmark measures the cost of one example on the CPU and compares it with a dense model.

## Why

The project claim is that computation cost is determined by structure, not by parameter count. The numbers below are reproducible on one machine with one methodology: scalar code, one thread, no SIMD, no allocations inside the loop.

## Setup

Test machine: Intel Core i5-11400H, 16 GB, Windows 11, MSVC 19.43, `/O2`, one thread. Accuracy is measured in one pass over 1000 examples, with the reference computed in C++. The throughput measurement repeats the batch until a 250 ms window after three warmup passes. All runs use **src/cpp/graph_evolve.exe**.

## Results

4×4 multiplication (hand-written graph):

- Nodes / edges: 55 / 78
- Accuracy: 100% (8000/8000 digits)
- Throughput: ~11.7M examples/s (0.085 µs per example)
- Graph memory: ~880 bytes

Graphs found by training:

| Task | Nodes (with inputs) | Execution | Examples/s |
|---|---|---|---|
| `parity4` | 7 | `int` | ~77.8M |
| `add2` | 12 | `int` | ~45.5M |
| `maj4` | 8 | `float` | ~46.0M |
| `add8` | 53 | `int` | ~12.0M |

Cost of probabilistic nodes (same graph, `--float`):

- `parity4`: 77.8M examples/s in `int`, 56.3M examples/s in `float`, 1.38× slower
- `add8`: 12.0M examples/s in `int`, 7.5M examples/s in `float`, 1.61× slower

Vector graphs: execution cost and answer retrieval cost.

- `logic1` (width 16): 27.0M examples/s for the graph alone, retrieval n/a
- `svo1` (500 words): 5.5M examples/s for the graph alone, 14–16k examples/s for graph + retrieval, retrieval takes 99.7% of the time
- `facts1` (2000 words): 6.1M examples/s for the graph alone, 3.6k examples/s for graph + retrieval, retrieval takes 99.9% of the time

Text-to-Concept (stage 8, MiniLM → GloVe → codebook → C++), medians:

- MiniLM + linear layer + projection: 5.2 ms
- `analogy` graph in C++: 0.29 µs
- Retrieval over 2000 × 512: 0.30–0.36 ms
- C++ core (without process startup): 0.30 ms
- C++ including process startup: 44.9 ms

Details and methodology are in [text_to_concept.md](text_to_concept.md).

## Conclusion

Time is linear in node count, not in task complexity: `add8` (53 nodes, 74 edges) runs at the speed of multiplication (55 nodes, 78 edges), ~12M versus ~11.7M examples/s.

Probabilistic logic costs 1.4–1.6×, not an order of magnitude. In vector graphs the dominant cost is lexicon retrieval, not arithmetic: retrieval is linear and takes 99.6–99.9% of the time. As the vocabulary grows, this bottleneck grows linearly.

Run-to-run spread is ±10–20%: compare orders of magnitude, not the third digit. The comparison with the 3B model is conditional: the tasks differ.

A separate benchmark measures the stage-10 model's working set, int8 weight storage, and L3 residency. See [cache_residency.md](cache_residency.md).

The chat model (stage 11) uses the same 6 × 512 recurrence with an 11,443-word codebook and int8 AVX2 kernels. On the same i5-11400H, greedy chat decoding runs at 1,534.7 tokens/s (0.652 ms/token), including the final `<eos>` step; see [chat_gpt.md](chat_gpt.md).

## Files

- **src/cpp/bench.cpp**: benchmark runs, warmup passes, 250 ms window, JSON export
- **results/graph_cpp_results.json**: 4×4 multiplication
- **results/diff_graph_cpp.json**: C++ verdict for the trained graphs
- **results/baseline_results.json**: 3B model baseline on GSM8K
