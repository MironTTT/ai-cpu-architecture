# AST navigation: a function node and its symbol table for code edits

This experiment tests whether a model needs the whole source file to edit one function. The target is `execute` in **src/cpp/graph.h**. The model is asked to add a log line at the start of the function. One prompt contains the full header; the other contains only the function, the definitions of the types it uses, and the helper functions it calls, all extracted by a parser.

The compact prompt worked on this task: the full-file prompt produced a function with the wrong return type and did not compile, while the compact prompt produced a compiling, behavior-preserving function with the requested log as its first statement. Response time fell from 125.47 s to 42.67 s. This is one function, one task, one 3B model, so the result supports the approach but does not establish that a small model will always follow the edit instructions.

## Parser

**src/python/experiments/cpp_ast.py** is a small C++ lexer plus top-level brace matcher. It does four things:

- removes comments, string literals, and character literals while keeping byte offsets;
- records top-level function and type definitions;
- builds a symbol table of those definitions;
- computes the transitive closure of user-defined types and functions used by a target function.

For `execute` it reports:

| Symbol | Kind | Direct dependency | Included | Lines in graph.h |
|---|---|---|---:|---:|
| `Op` | enum class | no | yes | 17-57 |
| `Node` | struct | no | yes | 191-196 |
| `Graph` | class | yes | yes | 205-311 |
| `arityOf` | function | no | yes | 92-120 |
| `executeInto` | function | yes | yes | 318-379 |
| `execute` | function (target) | yes | yes | 564-569 |

The direct external symbols are `int32_t` and `std::vector`. They come from the standard headers already included by the file. The smart context is 9,355 bytes / 271 lines; the full file is 24,543 bytes / 644 lines. The context contains the original include lines plus the six definitions above in source order. Its merge with the original function was compiled separately before the model run, which confirms that the extracted closure is self-contained.

## Experiment

- Target: **src/cpp/graph.h**, function `execute`.
- Model: Qwen2.5-3B-Instruct, Q4_K_M GGUF, local CPU inference, 6 threads, context 8192, temperature 0, top-k 1, at most 512 generated tokens.
- Task: add a log line at the beginning of `execute` that prints the graph node count and the number of inputs to stderr.
- Dumb prompt: the complete file in one code block, plus the task and output rules.
- Smart prompt: the parser output in one code block, plus the same task and output rules.
- Output rule: return only the modified `execute` function in one cpp code block and do not repeat the file or add includes. The harness pre-includes `<cstdio>` and `<iostream>` for both conditions so the comparison does not depend on header hygiene.
- Validation: the returned function is spliced back into a copy of the full **graph.h**, compiled with MSVC (`/std:c++17 /O2`), and linked with a test program. The test graph has 3 nodes and 1 input, computes `7 + 5`, and returns 12. A run passes when it compiles, returns 12, logs both counts, and has the log as the first statement in the function body.
- Runs: one generation per condition with the final prompt. Model load time is excluded from the response time.

## Results

| Condition | Source size | Prompt tokens | Completion tokens | Response time | Compiles | Behavior | Logs nodes and inputs | Log first | Task success |
|---|---:|---:|---:|---:|---|---|---|---|---|
| Dumb (full file) | 24,543 B | 7,275 | 110 | 125.47 s | no | no | no | no | no |
| Smart (function + closure) | 9,355 B | 2,975 | 114 | 42.67 s | yes | yes | yes | yes | yes |

The dumb response was:

```cpp
void execute(const Graph& g, const std::vector<int32_t>& inputs) {
    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    std::cerr << "execute nodes=" << g.nodes.size() << " inputs=" << g.inputs.size() << "\n"; // Log line
    executeInto(g, inputs.data(), inputs.size(), out.data(), values.data());
    return out;
}
```

It removed `inline` and changed the return type from `std::vector<int32_t>` to `void`. MSVC rejected it with C2562: a function declared `void` returns a value. The log was also placed after two local declarations, not at the start.

The smart response was:

```cpp
inline std::vector<int32_t> execute(const Graph& g, const std::vector<int32_t>& inputs) {
    std::cerr << "execute nodes=" << g.nodes.size() << " inputs=" << g.inputs.size() << "\n";
    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    executeInto(g, inputs.data(), inputs.size(), out.data(), values.data());
    return out;
}
```

It compiled, returned 12 on the test graph, and printed `execute nodes=3 inputs=1` to stderr. The log is the first statement.

The smart prompt is 2.45x shorter by prompt tokens and 2.62x shorter by source bytes. Response time is 2.94x lower. Completion lengths are almost equal (110 against 114 tokens), so the time saving comes from processing a smaller input, not from faster token generation. The important difference is correctness: the compact context kept the signature and the helper call intact, while the full file did not.

## Conclusion

The AST-navigation hypothesis holds for this test. The model did not need the other 400 lines of **graph.h** to make the edit. The function node plus the definitions of `Graph`, `Node`, `Op`, `arityOf`, and `executeInto` was enough to produce a valid edit, and the same context compiled on its own. Supplying the whole file made the prompt longer, slower, and, in this run, less accurate: the model lost the return type and produced code that did not compile.

The result is limited to one function and one model. The 3B model is sensitive to prompt wording. In earlier attempts, a prompt without the concrete log example placed the log after the graph execution, and a stricter "first statement" wording without an explicit ban on repeating the file caused the model to echo the source and hit the 512-token limit in both conditions. The final prompt includes both a concrete log line and the "do not repeat the source file" rule. Prompt design and output-format rules remain part of the test; the parser alone does not guarantee a correct edit.

## Limitations

- One target function (`execute`), one task, one model, one run per condition. The success rate is not estimated. The earlier prompt variants are saved as **results/ast_navigation/results-original-prompt.json** and **results/ast_navigation/results-strict-prompt.json**.
- `execute` is defined in **src/cpp/graph.h**, not in **graph.cpp**; the header was chosen because it contains both the function and all user types it uses.
- The parser resolves definitions within one file. It records includes but does not parse included local headers. For a function that uses types from another header, the include resolver or an additional symbol table would be needed.
- Output validation is a small harness, not the full project build. It checks the function in the context of the header, the expected result on one graph, and the log output.
- The harness pre-includes `<cstdio>` and `<iostream>` for both conditions. The model was told not to add includes; this isolates navigation from include management.
- The prompt wording is part of the result. The experiment supports the use of a compact context for this case; it does not show that another wording would never fail.

## Files

- **src/python/experiments/cpp_ast.py**: C++ lexer, definition parser, symbol table, dependency closure, smart context builder.
- **src/python/experiments/run_ast_navigation.py**: prompt builder, model run, function extraction, compiler validation.
- **results/ast_navigation/parser_report.json**: target, symbols, context sizes, self-check compile.
- **results/ast_navigation/smart_context.h**: the exact smart context that compiles.
- **results/ast_navigation/prompts.json**: both full prompts and their sizes.
- **results/ast_navigation/results.json**: responses, timings, compile and runtime checks.
- **results/ast_navigation/build/**: patched headers, test harnesses, and compiler logs for each run.
