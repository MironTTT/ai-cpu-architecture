# Cache-resident inference: stage-10 Graph-GPT on the CPU

This benchmark tests whether keeping the stage-10 model inside the CPU cache speeds up inference compared with reading it from RAM. It uses the trained **results/graphs/graphgpt-deep.json** model and the exported weights in **results/graphgpt/deep/**. The requested slow variant adds a 50 MiB buffer that is touched before every token to evict the weights from L3.

The useful result is narrower than the original hypothesis. On this machine cache residency helps only after the arithmetic kernel is fast enough to be limited by memory. With the scalar kernel used elsewhere in the project the model is compute-bound, and evicting it from cache changes the token time by 2 to 3 percent. With AVX2 weight kernels the same int8 model is 1.52 times slower when its weights are forced out of L3. Most of the large Fast/Slow ratio comes from the artificial 50 MiB eviction pass, not from the cache.

## Setup

- CPU: Intel Core i5-11400H, 6 cores, 12 MiB shared L3, 1.25 MiB L2 per core, 16 GB RAM.
- OS and compiler: Windows 11, MSVC 19.43.34810, one thread, pinned to logical core 4.
- Model: stage-10 Graph-GPT, 512-wide state, 6 layers, 3,693-word vocabulary.
- Tokens: prompt `once upon a time`, 32 warmup tokens, then 500 tokens.
- Sampling: greedy argmax over the codebook; PAD, BOS, UNK, and EOS are skipped.
- Timing: `steady_clock` around each token; the median is computed over 500 tokens, then the median of run medians is reported. AVX2 runs use 7 repetitions, scalar runs 5.
- Sizes: MB below means 10^6 bytes; cache sizes are in MiB.

The stage-10 `A` matrices are diagonal by construction. The training parameter set is 3,731,969 values, and the task sizes (about 3.7 MB as int8, 15 MB as float32) match that set. The exported graph stores each `A` as a dense 512x512 matrix. This benchmark keeps only its 512 diagonal values per layer, so it measures the parameter set and not the dense duplicate. The existing dense-A engine is measured separately below as a reference.

## Variants

- `f32`: float32 weights, no extra buffer.
- `f32t`: float32 weights plus a 50 MiB buffer touched before every token.
- `i8`: int8 weights, no extra buffer.
- `i8t`: int8 weights plus the same 50 MiB eviction buffer.

Float32 weights are 14,942,644 bytes. Int8 matrices and the codebook are quantized per row with a symmetric scale (`max(abs(row)) / 127`); the bias vectors, diagonal `A`, word norms, and logit scale stay float32. Activations stay float32, so i8 is weight-only quantization (W8A32), not native int8 dot products. The int8 weight set including scales and norms is 3,794,280 bytes.

The eviction buffer is a 50 MiB byte array. Before each token, one byte per 64-byte cache line is read and written. That pass costs about 3.6 ms per token and is timed separately. The "inference" number excludes it; the "total" number includes it. The active state and vectors add about 18 KB, which is included in the working set below.

## Build and run

Build the two binaries:

```powershell
.\src\cpp\build_cachebench.ps1          # scalar, cachebench.exe
.\src\cpp\build_cachebench.ps1 -Avx2    # AVX2/FMA, cachebench_avx2.exe
```

Run one variant directly:

```powershell
.\src\cpp\cachebench_avx2.exe --variant i8 --tokens 500 --warmup 32 --core 4
.\src\cpp\cachebench_avx2.exe --variant f32t --tokens 500 --warmup 32 --thrash-mb 50 --core 4
```

Run the repeated benchmark and aggregate the results:

```powershell
$env:PYTHONPATH = 'src\python'
.\.venv\Scripts\python.exe src\python\experiments\run_cache_bench.py `
    --tag avx2 --binary cachebench_avx2.exe --repeats 7 --tokens 500 --thrash-mb 50 --core 4
```

The validation token sequence for the quantization check is generated with:

```powershell
.\.venv\Scripts\python.exe src\python\experiments\make_quality_tokens.py
.\src\cpp\cachebench_avx2.exe --mode quality --quality-file results\cachebench\val_tokens.txt `
    --out results\cachebench\quality-avx2.json
```

## Results

Requested comparison, AVX2 weights:

| Variant | Weight Size | Working Set | Time/token | Tokens/sec |
|---|---:|---:|---:|---:|
| Fast (int8) | 3.79 MB | 3.81 MB | 0.222 ms | 4511 |
| Slow (float32 + 50 MiB buffer) | 14.94 MB | 67.39 MB | 4.298 ms | 233 |

The Fast/Slow ratio is 19.4x when the eviction pass is counted. Without the eviction pass, Slow inference is 0.689 ms/token (1451 tokens/s), so the inference-only Fast/Slow ratio is 3.11x. The 50 MiB pass takes 3.584 ms/token and accounts for 83.4 percent of Slow's total time.

All four cache conditions, AVX2 weights:

| Condition | Weight | Buffer | Inference ms/token | Eviction ms/token | Total ms/token | Inference tokens/s | Total tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| f32 | 14.94 MB | 0 | 0.521 | 0 | 0.521 | 1921 | 1921 |
| f32t | 14.94 MB | 50 MiB | 0.689 | 3.584 | 4.298 | 1451 | 233 |
| i8 | 3.79 MB | 0 | 0.222 | 0 | 0.222 | 4511 | 4511 |
| i8t | 3.79 MB | 50 MiB | 0.336 | 3.604 | 3.945 | 2976 | 254 |

The same model, compared with and without eviction, gives the cache effect without a format change:

- int8: 0.222 to 0.336 ms/token, 1.52x slower with eviction.
- float32: 0.521 to 0.689 ms/token, 1.32x slower with eviction. This model is 14.94 MB, already larger than the 12 MiB L3, so it was never fully cache-resident before eviction.

The int8 working set (3.79 MB) is smaller than the 12 MiB L3 but larger than one core's 1.25 MiB L2. It is L3-resident, not L2-resident. The claim that the model fits "L3/L2" should be read as L3 only.

The eviction buffer was swept from 0 to 64 MiB with the int8 model (500 tokens, 3 repetitions):

| Eviction buffer | Working set | Inference ms/token |
|---:|---:|---:|
| 0 | 3.79 MB | 0.231 |
| 4 MiB | 7.99 MB | 0.250 |
| 8 MiB | 12.18 MB | 0.331 |
| 12 MiB | 16.38 MB | 0.349 |
| 16 MiB | 20.57 MB | 0.346 |
| 32 MiB | 37.35 MB | 0.345 |
| 64 MiB | 70.90 MB | 0.342 |

The combined working set crosses the 12 MiB L3 at an 8 MiB buffer (12.18 MB). The inference time rises from 0.231 to 0.331 ms/token and then stays on a plateau near 0.35 ms/token as the buffer grows. The 4 MiB buffer already raises the time slightly, which is consistent with partial eviction; the large jump occurs when the total working set reaches the L3 capacity.

## Compute-bound versus memory-bound

The scalar build uses the same four-accumulator dot-product style as the rest of the project and has no SIMD. The AVX2 build adds explicit 8-wide FMA dot products and int8-to-float widening for the same W8A32 arithmetic. The memory footprint is identical in each pair.

| Kernel | f32 | f32 + 50 MiB | i8 | i8 + 50 MiB | Cache effect, i8 | Cache effect, f32 | Fast/Slow inference |
|---|---:|---:|---:|---:|---:|---:|---:|
| scalar | 1.262 | 1.297 | 1.311 | 1.335 | 1.02x | 1.03x | 0.99x |
| AVX2 | 0.521 | 0.689 | 0.222 | 0.336 | 1.52x | 1.32x | 3.11x |

All values in the first four columns are median inference ms/token. The scalar kernel takes about 1.3 ms per token for every variant, including the cache-resident int8 one. Scalar int8 is slightly slower than float32 because each weight is converted before the multiply. In that build, the arithmetic is the bottleneck, so the cache does not matter. AVX2 removes most of the arithmetic cost, and the int8 working set then benefits from staying in L3. The cache-residency effect is real but smaller than the gap produced by int8 compression and the dense-A reduction.

The project's existing dense-A engine, run on the same machine with float32 weights and no eviction buffer, takes 1.814 ms/token (graph 1.160 ms, search 0.654 ms), about 551 tokens/s. It stores and reads six dense copies of the diagonal `A`, 6.3 MB of extra traffic per token. The compact float32 AVX2 variant is lower (0.521 ms/token) for that reason and because of AVX2; it is not a like-for-like replacement for the existing graph.

## Quantization quality

The 500-position validation slice from the held-out TinyStories contains 492 non-special targets. On those positions:

| Model | Top-1 correct | Top-1 rate |
|---|---:|---:|
| float32 | 128 / 492 | 26.02% |
| int8 | 129 / 492 | 26.22% |

The two models choose the same top-1 token at 470 of 500 positions (94.0 percent). Weight-only int8 quantization does not degrade next-token quality on this slice. This is a 500-position check, not the full 109-story evaluation. The slice is continuous across story boundaries, so it does not reset the state at each story.

## Engine integration

The int8 and AVX2 kernels now run in the main generator. **src/cpp/kernels_avx2.cpp** contains the AVX2/FMA dot products and per-token codebook scoring. It is compiled in its own translation unit with `/arch:AVX2 /fp:fast` (MSVC) or `-mavx2 -mfma -ffast-math` (g++). **src/cpp/kernels.cpp** keeps the scalar kernels and selects the backend at runtime: AVX2 is used when it was compiled in and the CPU reports support, otherwise the scalar path runs. `--scalar` forces the scalar path for parity checks and benchmarks.

**src/cpp/generate.cpp** recognizes the stage-10 state layout (512-wide state, 6 layers, diagonal `A`, alternating `MAT`/`PLUS`/`BIAS`/`TANH` nodes) and runs a compact int8 copy of the model. Other graphs, including the order-2 model, stay on the generic float graph executor. The fast path quantizes the codebook, the six `B` matrices, and the output matrix per row with the same symmetric scheme as the benchmark. The diagonal `A`, biases, word norms, and logit scale remain float32. Generation still uses the generic sampling and repeat-penalty code.

Build and run:

```powershell
.\src\cpp\build.ps1
.\src\cpp\graph_evolve.exe --generate results\graphs\graphgpt-deep.json `
    --prompt "once upon a time" --tokens 20 --temperature 0.8 --top-k 5
.\src\cpp\graph_evolve.exe --generate results\graphs\graphgpt-deep.json `
    --prompt "once upon a time" --tokens 20 --scalar
```

Measured on the same machine with the deep model, the prompt `once upon a time`, and 532 greedy tokens (`--temperature 0.01 --top-k 1 --repeat-penalty 1.0 --ignore-eos`):

| Run | Graph µs/token | Search µs/token | Total µs/token | Tokens/sec |
|---|---:|---:|---:|---:|
| `graph_evolve`, int8-avx2 | 117.78 | 118.53 | 236.31 | 4231.8 |
| `graph_evolve`, int8-scalar (`--scalar`) | 654.74 | 669.25 | 1323.99 | 755.3 |
| `cachebench_avx2`, i8 | 110.2 | 117.7 | 227.2 | 4402.4 |

The `graph_evolve` numbers are averages over 532 generated tokens, while the cachebench number is a median over 500 tokens pinned to core 4, so the two are not identical conditions. The token sequence matched: after 32 warmup tokens, all 500 cachebench tokens were identical to the corresponding tokens from `graph_evolve` on the avx2 path. The scalar path produced the same 532-token sequence as the avx2 path. The machine-readable record is **results/engine_avx2.json**.

The integration keeps the compact memory footprint: the int8 weight set is 3,794,280 bytes, with the diagonal `A` kept as 512 floats per layer instead of six dense matrices. The generic dense-A graph engine remains available for graphs that do not match the state layout. The fast path is limited to the stage-10 state layout; it is not a general int8 executor for arbitrary graphs. AVX2 coverage is one translation unit compiled with `/fp:fast`, so sums can be reassociated relative to the scalar path, although the checked sequences were identical.

## Conclusion

Cache residency works, but it is not the main source of the requested Fast/Slow speedup.

- A 3.79 MB int8 model fits the 12 MiB L3. When the same model is forced out of L3 before every token, inference is 1.52x slower with AVX2. The RAM-resident condition costs about 0.11 ms extra per token. The buffer sweep places the capacity cliff at an 8 MiB buffer (12.18 MB working set), close to the 12 MiB L3.
- The 14.94 MB float32 model already exceeds L3. Forcing eviction adds 1.32x, but its baseline is also streamed from RAM. The extra cost is about 0.17 ms per token.
- The 50 MiB eviction pass itself costs 3.58 to 3.60 ms per token. It is 83 percent of Slow's total time. The 19.4x Fast/Slow total ratio mostly measures this artificial pass.
- With the scalar kernel the effect disappears (2 to 3 percent). Cache-resident inference only shows a clear gain when the kernel is memory-bound. The current scalar build is compute-bound; AVX2 makes the cache effect visible.
- The int8 model keeps quality on the 500-position check: 26.22 percent against 26.02 percent top-1, with 94.0 percent agreement.
- The task's size targets hold: Fast weights are 3.79 MB with an active working set of about 3.81 MB, below 5 MB; Slow weights are 14.94 MB. Fast is L3-resident, not L2-resident.

A fair way to report the hypothesis is therefore: "if a memory-bound inference kernel keeps its working set inside L3, it avoids RAM traffic; the measured saving is 1.5x for this int8 model." The 50 MiB buffer should not be part of the per-token inference cost when comparing cache policies, because it dominates the measurement.

## Limitations

- One thread, one machine, one model. CPU frequency and shared L3 state can vary; medians stayed within about 1 percent across runs, but the absolute numbers are machine-specific.
- Eviction is inferred from timings. No hardware performance counters were used to confirm the L3 miss rate.
- The benchmark stores the diagonal `A` and uses a compact retyped parameter set. It does not execute the exported dense-A graph.
- The int8 path is W8A32. Native int8 dot products (W8A8) could change the compute/memory balance but would also change quality and require calibration.
- The AVX2 build uses `/fp:fast`. It produced the same greedy tokens as the scalar build in the 20-token check, and the quality check matched, but floating-point sums are reassociated.
- Generation is greedy and always runs 500 steps. Temperature, top-k sampling, and sentence stops are not part of this measurement.
- The 500-position quality check is a small slice of the validation set.

## Files

- **src/cpp/cachebench.cpp**: model loading, float32/int8 kernels, eviction buffer, timing, quality mode.
- **src/cpp/build_cachebench.ps1**: scalar and `-Avx2` builds.
- **src/python/experiments/run_cache_bench.py**: repeated runs, interleaving, aggregation.
- **src/python/experiments/run_cache_sweep.py**: eviction-buffer size sweep.
- **src/python/experiments/make_quality_tokens.py**: validation token sequence.
- **results/cachebench/summary-avx2.json**, **results/cachebench/summary-scalar.json**: aggregated results.
- **results/cachebench/summary-sweep-i8.json**: buffer sweep results.
- **results/cachebench/quality-avx2.json**: quantization quality.
- **results/cachebench/reference-dense-f32.json**: existing dense-A engine reference.
