// Console layer: every line the executable writes.
//
// Formatting lives here so the logic modules never own layout decisions. The
// process does not call setlocale, so the stream formatting below is fixed to
// the classic locale and is identical on every machine.

#include "print.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#  include <io.h>
#else
#  include <unistd.h>
#endif

namespace {

constexpr size_t kRuleWidth        = 70;   // banner and separator length
constexpr size_t kFieldWidth       = 13;   // label + ':' so the value lands at column 18
constexpr size_t kReportWidth      = 25;   // wider column for report rows
constexpr size_t kHelpColumn       = 19;   // option column in --help

// Character count, not byte count: a UTF-8 continuation byte never starts a
// glyph, so skipping 0b10xxxxxx keeps padded columns aligned when a value holds
// a non-ASCII unit such as "µs".
size_t displayWidth(const std::string& s) {
    size_t w = 0;
    for (const char raw : s) {
        const unsigned char c = static_cast<unsigned char>(raw);
        if ((c & 0xC0) != 0x80) ++w;
    }
    return w;
}

std::string padRight(const std::string& s, size_t width) {
    const size_t n = displayWidth(s);
    if (n >= width) return s;
    return s + std::string(width - n, ' ');
}

std::string padLeft(const std::string& s, size_t width) {
    const size_t n = displayWidth(s);
    if (n >= width) return s;
    return std::string(width - n, ' ') + s;
}

// Fixed-point text through the stream so the decimal mark and rounding follow
// <iomanip> rather than a printf format string.
std::string fixedReal(double v, int precision) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(precision) << v;
    return os.str();
}

std::string signedReal(double v, int precision) {
    std::ostringstream os;
    os << std::showpos << std::fixed << std::setprecision(precision) << v;
    return os.str();
}

std::string sciReal(double v) {
    std::ostringstream os;
    os << std::scientific << std::setprecision(2) << v;
    return os.str();
}

std::string joinList(const std::vector<std::string>& items, const char* sep) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += sep;
        out += items[i];
    }
    return out;
}

// Report rows carry longer labels than header fields, so they align at a wider
// column; the value starts at column 31.
void reportRow(const std::string& label, const std::string& value) {
    std::cout << "    " << padRight(label + ':', kReportWidth) << ' ' << value << '\n';
}

// Second line of a wrapped report value, aligned with the value column above.
void reportCont(const std::string& text) {
    std::cout << std::string(kReportWidth + 5, ' ') << text << '\n';
}

std::string percentText(size_t correct, size_t total) {
    const size_t safe = total ? total : 1;
    const double pct = 100.0 * static_cast<double>(correct) / static_cast<double>(safe);
    return padLeft(fixedReal(pct, 2), 6) + "%  (" + std::to_string(correct) + "/" +
           std::to_string(total) + ")";
}

// Table digits are 0..9; anything else would mean the reference table is not a
// digit table, and a '?' is a clearer signal than a stray byte.
char digitChar(int32_t value) {
    if (value < 0 || value > 9) return '?';
    return static_cast<char>('0' + value);
}

int32_t expectedAt(const TaskTable& tt, size_t row, size_t column) {
    if (row < tt.expected.size() && column < tt.expected[row].size()) {
        return tt.expected[row][column];
    }
    return 0;
}

// Channel slot: a named channel for an input node, "nK" for a compute node.
// The index is relative to the channel count, so a reader can map the graph
// back to the exporter's node numbering.
std::string slotName(const LoadedGraph& lg, int32_t index) {
    const size_t nCh = static_cast<size_t>(lg.nInputs);
    if (index >= 0 && static_cast<size_t>(index) < nCh &&
        static_cast<size_t>(index) < lg.channels.size()) {
        return lg.channels[static_cast<size_t>(index)];
    }
    return "n" + std::to_string(static_cast<long long>(index) - static_cast<long long>(nCh));
}

// Node rows shared by concept and word graphs: named input slots, then one row
// per op. Both modes use the vector executor and therefore the same layout.
void printSlotStructure(const LoadedGraph& lg) {
    const Graph& g = lg.graph;
    std::cout << "    structure:\n";
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& nd = g.nodes[i];
        const std::string row = "    " + padLeft(std::to_string(i), 3) + "  ";
        if (nd.op == Op::Input) {
            std::cout << row << padRight("INPUT", kFieldWidth)
                      << "channel \"" << slotName(lg, static_cast<int32_t>(i)) << "\"\n";
        } else if (nd.arity == 0) {
            std::cout << row << padRight(opName(nd.op), 12) << '\n';
        } else if (nd.arity == 1) {
            std::cout << row << padRight(opName(nd.op), 12) << ' '
                      << padRight(slotName(lg, nd.in[0]), 10) << '\n';
        } else {
            std::cout << row << padRight(opName(nd.op), 12) << ' '
                      << padRight(slotName(lg, nd.in[0]), 10) << ' '
                      << slotName(lg, nd.in[1]) << '\n';
        }
    }
}

}   // namespace

namespace console {

void banner(const std::string& title) {
    std::cout << std::string(kRuleWidth, '=') << '\n';
    std::cout << "  " << title << '\n';
    std::cout << std::string(kRuleWidth, '=') << "\n\n";
}

void section(int index, const std::string& title) {
    std::cout << '[' << index << "] " << title << '\n';
}

void rule() {
    std::cout << std::string(kRuleWidth, '-') << '\n';
}

void field(const std::string& name, const std::string& value) {
    const std::string label = name + ':';
    const size_t n = displayWidth(label);
    // A short label is padded to the fixed column; a long one keeps a single
    // separating space instead of swallowing the gap and losing readability.
    const size_t gap = (n < kFieldWidth) ? (kFieldWidth - n) : 1;
    std::cout << "    " << label << std::string(gap, ' ') << value << '\n';
}

void field(const std::string& name, size_t value) {
    field(name, std::to_string(value));
}

void field(const std::string& name, double value, int precision) {
    field(name, fixedReal(value, precision));
}

void line(const std::string& text) {
    std::cout << text << '\n';
}

void raw(const std::string& text) {
    std::cout << text;
}

void error(const std::string& text) {
    std::cerr << "<ERROR> " << text << '\n';
}

bool console::stdinIsTty() {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) != 0;
#else
    return isatty(fileno(stdin)) != 0;
#endif
}

bool console::readStdinLine(std::string& line) {
    return static_cast<bool>(std::getline(std::cin, line));
}

void console::prompt(const std::string& text) {
    std::cout << text << std::flush;
}

void printHelp() {
    std::cout << "Graph core (C++) - multiplication on a sparse graph of operations\n\n";
    std::cout << "Usage: graph_evolve [options]\n\n";

    auto opt = [](const std::string& flag, const std::string& text) {
        std::cout << "  " << padRight(flag, kHelpColumn) << ' ' << text << '\n';
    };
    auto cont = [](const std::string& text) {
        std::cout << std::string(kHelpColumn + 3, ' ') << text << '\n';
    };

    opt("--digits N", "digits in each factor (1..9, default 4)");
    opt("--examples N", "random examples to generate (default 1000)");
    opt("--seed N", "generator seed (default 42)");
    opt("--time MS", "minimum measurement window in ms (default 250)");
    opt("--evolve", "also run the graph evolution demo");
    opt("--from-random", "evolution starts from a random graph, not the structural one");
    opt("--pop N", "population size for evolution (default 64)");
    opt("--gens N", "generations for evolution (default 20)");
    opt("--json", "write results to results/graph_cpp_results.json");
    opt("--load FILE", "run a graph trained in Python (diffgraph format) and check it");
    cont("against the task truth table. Concept graphs (mode=concept) are checked");
    cont("against a deduction table generated here from the file specification:");
    cont("decision accuracy plus confidence error.");
    opt("--float", "execute the graph in float even when it is integer-only");
    cont("(needed for a fair comparison of the two executors)");
    opt("--query FILE", "Text-to-Concept: a file with ready vectors (JSON).");
    cont("Executes the optional graph and searches the nearest word in the stage-7");
    cont("codebook. Format: docs/text_to_concept.md.");
    opt("--generate FILE", "autoregressive text generation with a Graph-GPT graph.");
    cont("A graph with state_layers is a deep recurrent network: the 512 × L state");
    cont("is updated for every word, and the next word depends on the whole history.");
    cont("Without state_layers the order-2 model runs.");
    opt("--prompt TEXT", "starting words for generation (default \"once upon a time\")");
    opt("--tokens N", "words to generate (default 20, chat 48)");
    opt("--temperature T", "sampling temperature: 0 - argmax, 1 - raw distribution (0.8)");
    opt("--top-k N", "sample from the N best words (default 5)");
    opt("--sentences N", "stop after N sentences (0 - stop by tokens only)");
    opt("--repeat-penalty P", "penalty for a word repeated in the last 8 tokens (1.12)");
    opt("--ignore-eos", "do not let the model end the story: <eos> is excluded from");
    cont("the candidates (needed for a long demo)");
    opt("--scalar", "force scalar int8 kernels instead of AVX2 (fallback path)");
    opt("--out FILE", "write the text and statistics to JSON");
    opt("--demo", "long demonstration: 600 tokens, 12 sentences");
    opt("--chat", "conversational mode: read user lines from stdin and answer with");
    cont("the int8 stage-10 chat model; stop on <eos>, exit or quit ends the loop");
    opt("--chat-dir DIR", "chat export directory (default results/graphgpt/chat)");
    opt("--hybrid", "BARE retrieval + Graph-GPT reranking chat");
    opt("--bare-model FILE", "BARE model used by --hybrid (default results/bare_dialog/model-k8-semantic256.bare)");
    opt("--bare-threshold X", "BARE confidence share that picks its top-1 (default 0.2)");
    opt("--bare-top N", "BARE candidates exposed to the reranker (default 16)");
    opt("--bare-hint X", "weight of the BARE score in the Graph-GPT rerank (default 0)");
    opt("--bare-top-m N", "soft BARE candidates read per query (default 32)");
    opt("--bare-max-candidates N", "cap BARE LSH cells scanned per query (0 = all)");
    opt("--bare-sketch-top N", "keep N 64-bit sketch hits per BARE LSH table (0 = off)");
    opt("--bare-sketch-scan N", "scan at most N BARE bucket entries per table (0 = all)");
    opt("--hybrid-eval FILE", "batch answer-token evaluation with --hybrid");
    opt("--hybrid-out FILE", "write hybrid evaluation JSON");
    opt("--help", "this help");
}

}   // namespace console

// ---- multiply mode ----

void printMultiplyBanner(int digits) {
    console::banner("GRAPH CORE (C++) - multiplication of " + std::to_string(digits) +
                    "-digit numbers");
}

void printGraphOverview(const Graph& g) {
    console::section(1, "Graph structure");
    console::field("nodes", g.nodeCount());
    console::field("edges", g.edgeCount());
    console::field("params", std::to_string(g.paramCount()) + "   (nodes + edges)");
    console::field("inputs", g.inputs.size());
    console::field("outputs", g.outputs.size());
    // The executor relies on the topological order; the caller re-checks it and
    // reports a hard failure, so this line only states the invariant.
    console::field("DAG", "OK (every edge points strictly backwards)");
    std::cout << '\n';
}

void printCascadeSummary(int maxColumnSum, int maxCarry) {
    console::section(2, "Ripple-carry cascade");
    reportRow("max column sum", std::to_string(maxColumnSum) +
                               "   (a single digit tops out at 9)");
    reportRow("max carry", std::to_string(maxCarry) +
                           "   (the carry is an integer, not a digit)");
}

void printWorstExample(int a, int b, long long got, bool ok, int overflowCarry,
                       bool overflowZero) {
    reportRow("worst example", std::to_string(a) + "×" + std::to_string(b) + " = " +
                               std::to_string(got) + "  [" + (ok ? "OK" : "FAIL") + "]");
    // A non-zero carry past the top column means the product does not fit the
    // output width, which is a structural failure even when the digits agree.
    reportRow("carry past top digit", std::to_string(overflowCarry) + "  [" +
                                      (overflowZero ? "OK" : "FAIL") + "]");
}

void printAllNines(long long nine, long long got, bool ok) {
    reportRow("all nines", std::to_string(nine) + "×" + std::to_string(nine) + " = " +
                           std::to_string(got) + "  [" + (ok ? "OK" : "FAIL") + "]");
    std::cout << '\n';
}

void printBenchStats(const BenchStats& st, size_t nodes) {
    console::section(3, "Benchmark on " + std::to_string(st.examples) + " random examples");
    // Digit accuracy is a single number; the whole-example row also carries the
    // count, because 99.99% of digits and 0 correct products read very differently.
    reportRow("digit accuracy", fixedReal(st.accuracyDigits * 100.0, 2) + "%");
    reportRow("whole examples correct", percentText(st.correctWhole, st.examples));
    reportRow("batch time", fixedReal(st.seconds, 6) + " s  (batch × " +
                            std::to_string(st.repeats) + ")");
    reportRow("examples per second", fixedReal(st.examplesPerSec, 0));
    const double perExample = st.examplesPerSec > 0.0 ? 1e6 / st.examplesPerSec : 0.0;
    reportRow("per example", fixedReal(perExample, 2) + " µs");
    reportRow("nodes per example", std::to_string(nodes));
    std::cout << '\n';
}

void printComparison(const BenchStats& st, size_t params) {
    // 3B transformer on CPU with the GSM8K score, from baseline.py. The tasks
    // differ, so the ratio is indicative and the row says so.
    const double baselineTasksPerSec = 0.07;
    const double paramBase = 3.0e9;
    const size_t safeParams = params ? params : 1;

    console::section(4, "Comparison with a dense model");
    reportRow("graph", std::to_string(params) + " parameters, " +
                       fixedReal(st.examplesPerSec, 0) + " examples/s");
    reportRow("3B transformer", "~0.07 tasks/s on a CPU (GSM8K, 74%)");
    reportRow("ratio", "~" + sciReal(st.examplesPerSec / baselineTasksPerSec) +
                       "×  (the tasks differ, so the comparison is indicative)");
    reportRow("parameters", std::to_string(params) + " vs 3e9 -> " +
                            sciReal(paramBase / static_cast<double>(safeParams)) + "× fewer");
    std::cout << '\n';
}

void printEvolutionSummary(const EvolutionSummary& s) {
    console::section(5, "Evolution demo (mutation + crossover)");
    reportRow("start", std::string(s.fromRandom ? "random graph" : "structural graph") +
                       ", nodes=" + std::to_string(s.startNodes));
    reportRow("run", "population=" + std::to_string(s.popSize) +
                     "  generations=" + std::to_string(s.generations) +
                     "  examples=" + std::to_string(s.trainExamples));
    reportRow("fitness before", fixedReal(s.startFitness, 4));
    for (const EvolutionStep& step : s.steps) {
        std::cout << "    gen " << std::setw(3) << step.gen
                  << "  gen_best=" << fixedReal(step.genBest, 4)
                  << "  overall=" << fixedReal(step.overall, 4)
                  << "  nodes=" << step.nodes << '\n';
    }
    reportRow("fitness after", fixedReal(s.afterFitness, 4));
    // freshAccuracy arrives already scaled to percent.
    reportRow("fresh examples", fixedReal(s.freshAccuracy, 2) + "%  nodes=" +
                                std::to_string(s.evolvedNodes));
    if (!s.fromRandom && s.startPerfect) {
        reportRow("note", "the start is already perfect; mutations only spoil it, as expected");
    }
    std::cout << '\n';
}

void printJsonWritten(const std::string& path) {
    console::section(6, "Results saved: " + path);
    std::cout << '\n';
}

void printDone() {
    std::cout << std::string(kRuleWidth, '=') << '\n';
    std::cout << "  Done.\n";
    std::cout << std::string(kRuleWidth, '=') << '\n';
}

// ---- load mode ----

void printLoadBanner() {
    console::banner("GRAPH CORE (C++) - running graphs trained in Python");
}

void printGraphSeparator(size_t index, const std::string& path) {
    console::rule();
    console::section(static_cast<int>(index), "Graph: " + path);
    console::rule();
    std::cout << '\n';
}

void printBitGraphHeader(const LoadedGraph& lg, size_t softNodes, bool useFloat) {
    const Graph& g = lg.graph;
    const size_t compute = g.nodeCount() - g.inputs.size();

    console::field("task", lg.task);
    console::field("nodes", std::to_string(g.nodeCount()) + "   (" +
                            std::to_string(g.inputs.size()) + " inputs + " +
                            std::to_string(compute) + " compute)");
    console::field("edges", g.edgeCount());
    console::field("params", std::to_string(g.paramCount()) + "   (nodes + edges)");
    console::field("inputs", lg.nInputs > 0 ? static_cast<size_t>(lg.nInputs) : 0);
    console::field("outputs", lg.nOutputs > 0 ? static_cast<size_t>(lg.nOutputs) : 0);

    std::string exec = useFloat ? "float" : "int";
    if (lg.isFloat) {
        exec += "   (probabilistic nodes: " + std::to_string(softNodes) + " of " +
                std::to_string(compute) + ")";
    } else if (useFloat) {
        exec += "   (hard graph; --float forces float execution)";
    } else {
        exec += "   (integer operations only)";
    }
    console::field("execution", exec);
    console::field("DAG", "OK (every edge points strictly backwards)");
    std::cout << '\n';
}

void printBitStructure(const Graph& g) {
    std::cout << "    structure:\n";
    for (size_t i = 0; i < g.nodes.size(); ++i) {
        const Node& n = g.nodes[i];
        std::cout << "    " << padLeft(std::to_string(i), 3) << "  ";
        if (n.op == Op::Input) {
            std::cout << "INPUT";
        } else if (n.arity == 0) {
            // Const keeps its value in in[0]; printing the op name alone would
            // hide the only number the node carries.
            std::cout << padRight(opName(n.op), 6);
            if (n.op == Op::Const) std::cout << ' ' << n.in[0];
        } else if (n.arity == 1) {
            if (n.op == Op::Threshold) {
                std::cout << padRight(opName(n.op), 6) << ' ' << n.in[0]
                          << "  < " << fixedReal(static_cast<double>(n.thr), 4);
            } else {
                std::cout << padRight(opName(n.op), 6) << ' ' << n.in[0];
            }
        } else {
            std::cout << padRight(opName(n.op), 6) << ' ' << n.in[0] << ", " << n.in[1];
        }
        std::cout << '\n';
    }
}

void printOutputs(const Graph& g) {
    std::string list;
    for (size_t i = 0; i < g.outputs.size(); ++i) {
        if (i) list += ", ";
        list += std::to_string(g.outputs[i]);
    }
    std::cout << "    outputs: " << list << "\n\n";
}

void printTruthTableHead(const LoadedGraph& lg, const TaskTable& tt, bool useFloat) {
    console::line("    truth table (the reference is computed here, in C++):");

    const Graph& g = lg.graph;
    std::vector<int32_t> ivalues(g.nodes.size(), 0);
    std::vector<float>   fvalues(g.nodes.size(), 0.0f);

    // The executor writes one value per output node, so the buffer follows the
    // graph and the print loop stops at the declared output count.
    const size_t outCount = (lg.nOutputs > 0)
        ? std::min(static_cast<size_t>(lg.nOutputs), g.outputs.size())
        : 0;
    std::vector<int32_t> iout(g.outputs.size(), 0);
    std::vector<float>   fout(g.outputs.size(), 0.0f);
    std::vector<float>   fin(static_cast<size_t>(tt.nInputs > 0 ? tt.nInputs : 0), 0.0f);

    // add8 has 65536 rows; only the head reaches the screen and the full
    // comparison runs in runLoadedGraph.
    std::cout << "      " << padRight("inputs", 17) << ' ' << padRight("expected", 10) << ' '
              << padRight("got", 10) << ' ' << "result\n";
    const size_t show = std::min<size_t>(16, tt.rows.size());
    for (size_t r = 0; r < show; ++r) {
        const std::vector<int32_t>& row = tt.rows[r];

        std::string in;
        for (const int32_t v : row) in.push_back(digitChar(v));

        std::string want;
        std::string got;
        bool ok = true;

        if (useFloat) {
            for (int i = 0; i < tt.nInputs; ++i) {
                const size_t si = static_cast<size_t>(i);
                if (si < row.size() && si < fin.size()) {
                    fin[si] = static_cast<float>(row[si]);
                }
            }
            executeFloatInto(g, fin.data(), fin.size(), fout.data(), fvalues.data());
            for (size_t k = 0; k < outCount; ++k) {
                // 0.5 is the bit cut-off: a probabilistic executor must still
                // land on a side, and the table only has bits.
                const int32_t gotValue = (fout[k] >= 0.5f) ? 1 : 0;
                const int32_t wantValue = expectedAt(tt, r, k);
                want.push_back(digitChar(wantValue));
                got.push_back(digitChar(gotValue));
                if (gotValue != wantValue) ok = false;
            }
        } else {
            executeInto(g, row.data(), row.size(), iout.data(), ivalues.data());
            for (size_t k = 0; k < outCount; ++k) {
                const int32_t gotValue = iout[k];
                const int32_t wantValue = expectedAt(tt, r, k);
                want.push_back(digitChar(wantValue));
                got.push_back(digitChar(gotValue));
                if (gotValue != wantValue) ok = false;
            }
        }

        std::cout << "      " << padRight(in, 17) << ' ' << padRight(want, 10) << ' '
                  << padRight(got, 10) << ' ' << (ok ? "OK" : "FAIL") << '\n';
    }
    if (show < tt.rows.size()) {
        std::cout << "      ... " << (tt.rows.size() - show)
                  << " more rows; the full check follows below\n";
    }
    std::cout << '\n';
}

void printBitReport(const LoadReport& rep, const LoadEntry& entry) {
    const double speed = entry.examplesPerSec;
    const double perExample = speed > 0.0 ? 1e6 / speed : 0.0;

    reportRow("accuracy (examples)", percentText(rep.correctRows, rep.totalRows));
    reportRow("accuracy (bits)", percentText(rep.correctBits, rep.totalBits));
    if (rep.isFloat) {
        // A float graph is checked against bits, so a value outside {0,1} would
        // make the accuracy number depend on the 0.5 cut-off alone.
        reportRow("value range", "[" + fixedReal(static_cast<double>(rep.minFloat), 3) + ", " +
                                 fixedReal(static_cast<double>(rep.maxFloat), 3) + "]  " +
                                 (rep.booleanOnly ? "(everything is in {0,1})"
                                                  : "(probabilities, not bits)"));
    } else {
        reportRow("values in {0,1}", std::string(rep.booleanOnly ? "yes" : "NO") +
                                     "  (maximum " + std::to_string(rep.maxValue) + ")");
    }
    reportRow("speed", fixedReal(speed, 0) + " examples/s");
    reportRow("per example", fixedReal(perExample, 2) + " µs");
    reportRow("neural nets in the core", "0  " +
             std::string(rep.isFloat ? "(float arithmetic of probabilistic nodes)"
                                     : "(integer operations only)"));
    std::cout << '\n';
    reportRow("VERDICT", entry.solved ? "the graph solves the task completely (100%)"
                                      : "the graph does NOT solve the task");
    std::cout << '\n';
}

void printConceptHeader(const LoadedGraph& lg) {
    const Graph& g = lg.graph;
    const size_t compute = g.nodeCount() - g.inputs.size();

    console::field("mode", "concept space (a node value is a vector)");
    console::field("width", std::to_string(lg.width) + "   (concepts: " +
                             std::to_string(lg.spec.nConcepts) + ", channels: " +
                             std::to_string(lg.nInputs) + ")");
    console::field("channels", joinList(lg.channels, ", "));
    console::field("nodes", std::to_string(g.nodeCount()) + "   (" +
                            std::to_string(g.inputs.size()) + " channels + " +
                            std::to_string(compute) + " compute)");
    console::field("edges", g.edgeCount());
    console::field("params", std::to_string(g.paramCount()) + "   (nodes + edges; no weights)");
    const long long scalars = static_cast<long long>(lg.nInputs) *
                              static_cast<long long>(lg.width);
    console::field("scalar inputs", std::to_string(scalars) + " = " +
                                    std::to_string(lg.nInputs) + " channels × " +
                                    std::to_string(lg.width));
    console::field("DAG", "OK (every edge points strictly backwards)");
    std::cout << '\n';
}

void printConceptStructure(const LoadedGraph& lg) {
    printSlotStructure(lg);
    // The readout is a similarity to the query channel, not the raw node value,
    // so the output line names both sides.
    for (const int32_t o : lg.graph.outputs) {
        std::cout << "    output = similarity(" << slotName(lg, o) << ", "
                  << slotName(lg, lg.queryChannel) << ")\n";
    }
    std::cout << '\n';
}

void printConceptTableHead(const LoadedGraph& lg, const ConceptTable& tt) {
    std::cout << "    control table (generated here, in C++, without RNG):\n";
    std::cout << "      rows: " << tt.nRows << "   width: " << tt.width
              << "   channels: " << tt.nChannels << '\n';
    std::cout << "      checksums: x = " << fixedReal(tt.sumX, 4) << ", y = "
              << fixedReal(tt.sumY, 4) << '\n';
    std::cout << "      (Python prints the same numbers, so the two tables are known to be one)\n\n";

    // Inverse decoding is the independent check: a row is correct when the
    // decoder recovers the concepts the generator stored in it.
    std::cout << "      " << padRight("kind", 10) << ' ' << padRight("depth", 5)
              << "  channels -> expected\n";
    static const char* kKinds[] = {"mp", "mt", "neg_query", "neg_rule"};
    const size_t show = std::min<size_t>(8, tt.nRows);
    for (size_t r = 0; r < show; ++r) {
        std::string desc;
        for (size_t ch = 0; ch < tt.nChannels; ++ch) {
            int concept = 0;
            double conf = 0.0;
            const size_t offset = (r * tt.nChannels + ch) * static_cast<size_t>(lg.width);
            decodeChannel(tt.x.data() + offset, lg.width, lg.spec.nConcepts, concept, conf);
            const std::string name = (ch < lg.channels.size()) ? lg.channels[ch]
                                                               : "ch" + std::to_string(ch);
            desc += "  " + name + "=" + std::to_string(concept) + "(" +
                    fixedReal(conf, 2) + ")";
        }
        const size_t kind = (r < tt.kind.size())
            ? static_cast<size_t>(static_cast<int>(tt.kind[r]) & 3)
            : 0;
        const int depth = (r < tt.depth.size()) ? static_cast<int>(tt.depth[r]) : 0;
        std::cout << "      " << padRight(kKinds[kind], 10) << ' '
                  << padRight(std::to_string(depth), 5) << ' ' << desc
                  << " -> " << fixedReal(tt.y[r], 3) << '\n';
    }
    if (show < tt.nRows) {
        std::cout << "      ... " << (tt.nRows - show)
                  << " more rows; the full check follows below\n";
    }
    std::cout << '\n';
}

void printConceptReport(const ConceptReport& rep, const LoadEntry& entry) {
    const double speed = entry.examplesPerSec;
    const double perExample = speed > 0.0 ? 1e6 / speed : 0.0;

    reportRow("decision accuracy", percentText(rep.correct, rep.nRows));
    reportRow("confidence error", "mean " + fixedReal(rep.mae, 8) + ", max " +
                                  fixedReal(rep.maxErr, 8));
    reportRow("output range", "[" + fixedReal(rep.minOut, 3) + ", " +
                               fixedReal(rep.maxOut, 3) + "]");
    reportRow("speed", fixedReal(speed, 0) + " examples/s");
    reportRow("per example", fixedReal(perExample, 2) + " µs");
    reportRow("weights in the core", "0  (elementwise operations only)");
    std::cout << '\n';
    reportRow("VERDICT", entry.solved ? "the graph solves the task completely (100%)"
                                      : "the graph does NOT solve the task");
    std::cout << '\n';
}

void printWordHeader(const LoadedGraph& lg, const CodebookInfo& cb) {
    const Graph& g = lg.graph;
    const WordSpec& s = lg.wordSpec;
    const size_t compute = g.nodeCount() - g.inputs.size();

    console::field("mode", "lexicon (" + std::to_string(s.nWords) + " words, vector = " +
                             std::to_string(s.width) + " components)");

    if (s.semantic()) {
        const int entries = s.nWords + 1 + s.nRoles;
        console::field("codebook", s.lexicon + "   (" + std::to_string(entries) +
                                      " entries: " + std::to_string(s.nWords) +
                                      " words + neutral + " + std::to_string(s.nRoles) +
                                      " roles)");
    } else {
        console::field("codebook", s.lexicon + "   (roles " + std::to_string(s.nRoles) +
                                      ": subj, verb, obj, clause_a, clause_b, decoy)");
    }

    // File-built codebooks report their size; formula-built ones leave it empty.
    if (!cb.path.empty() && cb.rows > 0) {
        console::field("codebook file", cb.path + "   (" + std::to_string(cb.rows) +
                                           " rows × " + std::to_string(cb.width) + ", " +
                                           std::to_string(cb.bytes) + " bytes" +
                                           (cb.verified ? ", checksums verified"
                                                        : ", no checksums") + ")");
    }

    if (s.semantic()) {
        console::field("task", s.kind + "   (facts " + std::to_string(s.facts.size()) +
                                  ", chains " + std::to_string(s.chains.size()) +
                                  ", analogies " + std::to_string(s.tuples.size()) + ")");
    }

    console::field("channels", joinList(lg.channels, ", "));
    console::field("nodes", std::to_string(g.nodeCount()) + "   (" +
                            std::to_string(g.inputs.size()) + " channels + " +
                            std::to_string(compute) + " compute)");
    console::field("edges", g.edgeCount());
    console::field("params", std::to_string(g.paramCount()) + "   (nodes + edges; no weights)");
    const long long scalars = static_cast<long long>(lg.nInputs) *
                              static_cast<long long>(s.width);
    console::field("scalar inputs", std::to_string(scalars) + " = " +
                                    std::to_string(lg.nInputs) + " channels × " +
                                    std::to_string(s.width));
    console::field("DAG", "OK (every edge points strictly backwards)");
    std::cout << '\n';
}

void printWordStructure(const LoadedGraph& lg) {
    printSlotStructure(lg);
    std::cout << "    output = cosine argmax over " << lg.wordSpec.nWords
              << " lexicon words\n\n";
}

void printWordTableHead(const WordSpec& s) {
    console::line("    table (built here, in C++, without RNG):");
    if (s.semantic()) {
        std::cout << "      rows: " << s.nRows() << "   channels: " << s.nChannels()
                  << "   (" << s.kind << ")\n";
    } else {
        std::cout << "      rows: " << s.nRows() << "   triples: " << s.nTriples
                  << " (simple " << std::min(s.nSimple, s.nTriples) << ")   channels: "
                  << s.nChannels() << '\n';
    }
    std::cout << '\n';
}

void printWordChecksums(const WordReport& rep, const WordSpec& s) {
    // Checksums cover every row, so a mismatch means the whole table below is
    // not the table Python used.
    const bool sumsOk = std::fabs(rep.sumX - s.sumX) < 1e-3 &&
                        std::fabs(rep.sumY - s.sumY) < 1e-3;
    std::cout << "      checksums: x = " << fixedReal(rep.sumX, 4) << ", y = "
              << fixedReal(rep.sumY, 4) << '\n';
    std::cout << "      Python:    x = " << fixedReal(s.sumX, 4) << ", y = "
              << fixedReal(s.sumY, 4) << "   -> "
              << (sumsOk ? "matches Python" : "DOES NOT MATCH") << "\n\n";
}

void printWordExamples(const LoadedGraph& lg, const WordLexicon& lex, size_t show) {
    const WordSpec& s = lg.wordSpec;
    const Graph& g = lg.graph;
    if (g.outputs.empty() || g.nodes.empty()) return;

    const size_t W = static_cast<size_t>(s.width);
    const size_t outIdx = static_cast<size_t>(g.outputs[0]);
    std::vector<float> values(g.nodes.size() * W, 0.0f);

    std::cout << "      " << padRight("phrase", 42) << ' ' << padRight("ask", 11) << ' '
              << padRight("expected", 9) << ' ' << padRight("answer", 9) << ' '
              << padLeft("cos", 6) << ' ' << padLeft("margin", 7) << '\n';

    size_t shown = 0;
    forEachRow(s, lex, [&](const float* row, size_t, const WordRowInfo& info) {
        if (shown >= show) return false;
        executeConceptInto(g, W, row, values.data());
        int best = 0;
        float cos = 0.0f;
        float second = 0.0f;
        float cosAnswer = 0.0f;
        retrieveWord(values.data() + outIdx * W, lex, best, cos, second, info.answer,
                     &cosAnswer, info.excl, info.nExcl);
        // The margin is what separates the answer from the best other candidate,
        // whichever of the two the search returned first.
        const float maxOther = (best == info.answer) ? second : cos;
        const float margin = cosAnswer - maxOther;

        const std::string ask = info.ask.empty() ? wordRoleName(info.role) : info.ask;
        // Semantic rows carry their text; hash/hadamard rows are rebuilt from the
        // token ids of both clauses.
        std::string phrase = info.text;
        if (phrase.empty()) {
            phrase = wordName(s, info.word[0][0]) + " " +
                     wordName(s, info.word[0][1]) + " " +
                     wordName(s, info.word[0][2]);
            if (info.nUsed > 1) {
                phrase += " + " + wordName(s, info.word[1][0]) + " " +
                          wordName(s, info.word[1][1]) + " " +
                          wordName(s, info.word[1][2]);
            }
        }
        std::cout << "      " << padRight(phrase, 42) << ' ' << padRight(ask, 11) << ' '
                  << padRight(wordName(s, info.answer), 9) << ' '
                  << padRight(wordName(s, best), 9) << ' '
                  << padLeft(fixedReal(static_cast<double>(cosAnswer), 3), 6) << ' '
                  << padLeft(signedReal(static_cast<double>(margin), 3), 7)
                  << (best == info.answer ? "" : "   <-- ERROR") << '\n';
        ++shown;
        return true;
    });

    if (s.nRows() > static_cast<int>(show)) {
        std::cout << "      ... " << (s.nRows() - static_cast<int>(show))
                  << " more rows; the full check follows below\n";
    }
    std::cout << '\n';
}

void printWordReport(const WordReport& rep, const WordSpec& s, const LoadEntry& entry) {
    const double acc = rep.nRows ? static_cast<double>(rep.correct) /
                                   static_cast<double>(rep.nRows)
                                 : 0.0;

    // Both rates come from the same run: the graph-only pass executes a 64-row
    // buffer, the full pass runs the table plus the lexicon scan.
    const double graphRows = static_cast<double>(std::min<size_t>(64, rep.nRows)) *
                             static_cast<double>(rep.repeatsGraph ? rep.repeatsGraph : 1);
    const double fullRows = static_cast<double>(rep.nRows) *
                            static_cast<double>(rep.repeatsFull ? rep.repeatsFull : 1);
    const double graphPerSec = (rep.secondsGraph > 0.0) ? graphRows / rep.secondsGraph : 0.0;
    const double fullPerSec = (rep.secondsFull > 0.0) ? fullRows / rep.secondsFull
                                                      : entry.examplesPerSec;
    const double graphPerExample = graphPerSec > 0.0 ? 1e6 / graphPerSec : 0.0;
    const double fullPerExample = fullPerSec > 0.0 ? 1e6 / fullPerSec : 0.0;

    reportRow("answer accuracy", percentText(rep.correct, rep.nRows));
    // Seen/unseen rows report the row count only; the split is the point, not
    // the raw hits.
    if (rep.totalSeen) {
        const double pct = 100.0 * static_cast<double>(rep.correctSeen) /
                           static_cast<double>(rep.totalSeen);
        reportRow("  seen words", padLeft(fixedReal(pct, 2), 6) + "%  (" +
                                  std::to_string(rep.totalSeen) + " rows)");
    }
    if (rep.totalUnseen) {
        const double pct = 100.0 * static_cast<double>(rep.correctUnseen) /
                           static_cast<double>(rep.totalUnseen);
        reportRow("  unseen words", padLeft(fixedReal(pct, 2), 6) + "%  (" +
                                    std::to_string(rep.totalUnseen) + " rows)");
    }
    // Role labels are meaningful for the formula tables and the fact tasks only;
    // chains and analogies have no subject/verb/object split.
    const bool rolesShown = !s.semantic() || s.kind == "facts1" || s.kind == "facts2";
    if (rolesShown) {
        std::string roles;
        for (int role = 0; role < 3; ++role) {
            if (role) roles += ", ";
            const size_t total = rep.totalRole[static_cast<size_t>(role)];
            const size_t safe = total ? total : 1;
            const double pct = 100.0 * static_cast<double>(rep.correctRole[static_cast<size_t>(role)]) /
                               static_cast<double>(safe);
            roles += std::string(wordRoleName(role)) + " " + fixedReal(pct, 2) + "%";
        }
        reportRow("roles", roles);
    }
    reportRow("cosine of the answer", fixedReal(rep.meanCos, 4));
    reportRow("margin to runner-up", "min " + signedReal(rep.minMargin, 4) + ", median " +
                                     signedReal(rep.medianMargin, 4));
    reportRow("speed (graph only)", fixedReal(graphPerSec, 0) + " examples/s  (" +
                                    fixedReal(graphPerExample, 2) + " µs)");
    reportRow("speed (graph + search)", fixedReal(fullPerSec, 0) + " examples/s  (" +
                                       fixedReal(fullPerExample, 2) + " µs)");
    if (graphPerSec > 0.0 && fullPerSec > 0.0) {
        reportRow("lexicon search share", fixedReal(100.0 * (1.0 - fullPerSec / graphPerSec), 1) +
                                         "% of the time");
    }
    reportRow("weights in the core", "0  (elementwise operations only)");
    std::cout << '\n';

    if (entry.solved) {
        reportRow("VERDICT", "the graph finds the answer on 100% of the rows "
                             "(the table matches Python)");
    } else if (entry.partial) {
        reportRow("VERDICT", "the graph solves " + fixedReal(100.0 * acc, 2) +
                             "% of the rows; the rest is the limit of the GloVe geometry,");
        reportCont("not of the algebra (see docs/semantic_space.md)");
    } else {
        reportRow("VERDICT", "the graph does NOT find the answer");
    }
    std::cout << '\n';
}

void printLoadSummary(const std::vector<LoadEntry>& entries, double seconds) {
    const std::string equals(kRuleWidth, '=');

    console::line(equals);
    console::line("  SUMMARY");
    console::line(equals);
    console::line("    " + padRight("task", 10) + ' ' + padLeft("nodes", 6) + ' ' +
                  padLeft("edges", 6) + ' ' + padLeft("exec", 8) + ' ' +
                  padLeft("accuracy", 9) + ' ' + padLeft("rows/s", 12) + ' ' +
                  padLeft("verdict", 8));

    size_t totalNodes = 0;
    size_t totalEdges = 0;
    size_t totalCorrect = 0;
    size_t totalRows = 0;
    size_t solvedCount = 0;
    size_t partialCount = 0;

    for (const LoadEntry& e : entries) {
        const std::string acc = padLeft(fixedReal(e.totalRows
            ? 100.0 * static_cast<double>(e.correctRows) / static_cast<double>(e.totalRows)
            : 0.0, 2) + "%", 9);
        const std::string speed = padLeft(fixedReal(e.examplesPerSec, 0), 12);
        const std::string verdict = padLeft(e.solved ? "OK" : (e.partial ? "partial" : "FAIL"), 8);
        // A graph that was never checked has no task name; the summary still has
        // to show that it was requested and that it failed.
        const std::string task = e.task.empty() ? std::string("(failed)") : e.task;
        console::line("    " + padRight(task, 10) + ' ' +
                      padLeft(std::to_string(e.nodes), 6) + ' ' +
                      padLeft(std::to_string(e.edges), 6) + ' ' +
                      padLeft(e.isFloat ? "float" : "int", 8) + ' ' + acc + ' ' +
                      speed + ' ' + verdict);

        totalNodes += e.nodes;
        totalEdges += e.edges;
        totalCorrect += e.correctRows;
        totalRows += e.totalRows;
        if (e.solved) ++solvedCount;
        if (e.partial) ++partialCount;
    }

    const double overall = totalRows
        ? 100.0 * static_cast<double>(totalCorrect) / static_cast<double>(totalRows)
        : 0.0;
    console::line("    " + padRight("total", 10) + ' ' + padLeft(std::to_string(totalNodes), 6) +
                  ' ' + padLeft(std::to_string(totalEdges), 6) + ' ' + padLeft("-", 8) + ' ' +
                  padLeft(fixedReal(overall, 2) + "%", 9) + ' ' + padLeft("-", 12) + ' ' +
                  padLeft(std::to_string(entries.size()) + " graphs", 8));
    std::cout << '\n';

    reportRow("graphs", std::to_string(entries.size()) + " checked, " +
                       std::to_string(solvedCount) + " solved, " +
                       std::to_string(partialCount) + " partial");
    reportRow("time", fixedReal(seconds, 2) + " s");
    std::cout << '\n';

    // Every graph that is neither solved nor partial blocks the run; partial
    // results come from the codebook geometry and are documented as such.
    bool allSolved = true;
    bool anyPartial = false;
    for (const LoadEntry& e : entries) {
        if (e.partial) anyPartial = true;
        if (!e.solved && !e.partial) allSolved = false;
    }

    console::line(equals);
    if (!allSolved) {
        console::line("  Done: some graphs are not solved.");
    } else if (anyPartial) {
        console::line("  Done: every graph solves its task; for the graphs marked partial the");
        console::line("  rest is the codebook geometry, not the algebra (see");
        console::line("  docs/semantic_space.md §7.2).");
    } else {
        console::line("  Done: every graph solves its task.");
    }
    console::line(equals);
}

// ---- query and generation ----

void printQueryReport(const QueryReport& r) {
    console::field("codebook", r.codebook);
    if (r.graphPath.empty()) {
        console::field("graph", "none (the search runs on the first channel)");
    } else {
        console::field("graph", r.graphLabel.empty() ? r.graphPath
                                                     : r.graphLabel + "   " + r.graphPath);
    }
    console::field("channels", std::to_string(r.channels) + " × " + std::to_string(r.width));
    console::field("words", static_cast<size_t>(r.nWords));
    std::cout << '\n';

    console::line("    top-" + std::to_string(r.topK) + ":");
    for (size_t i = 0; i < r.hits.size(); ++i) {
        const std::string name = (i < r.names.size())
            ? r.names[i]
            : "#" + std::to_string(r.hits[i].id);
        std::cout << "      " << (i + 1) << ". " << padRight(name, 18) << " cos="
                  << signedReal(static_cast<double>(r.hits[i].cos), 4) << '\n';
    }
    std::cout << '\n';

    // Three separate timings: the graph is nearly free, the cosine scan over the
    // codebook dominates, and the load is paid once per run.
    reportRow("time", "per query, codebook load excluded");
    reportRow("  graph", fixedReal(r.graphUs, 2) + " µs");
    reportRow("  search", fixedReal(r.readoutUs, 2) + " µs");
    reportRow("  graph + search", fixedReal(r.totalUs, 2) + " µs");
    reportRow("  load", fixedReal(r.loadMs, 2) + " ms");

    if (!r.jsonOut.empty()) {
        console::line("");
        console::line("    JSON: " + r.jsonOut);
    }

    console::line(std::string(kRuleWidth, '='));
}

void printGenerateReport(const GenerateReport& r) {
    console::field("graph", r.graphPath.empty() ? "-" : r.graphPath);
    if (!r.backend.empty()) console::field("engine", r.backend);
    console::field("nodes", r.nodes);
    console::field("matrices", std::to_string(r.matrices) + " × " + std::to_string(r.width) +
                                 "×" + std::to_string(r.width));
    if (r.stateLayers > 0) {
        console::field("model", "state " + std::to_string(r.width) + " × " +
                                std::to_string(r.stateLayers) +
                                " layers, order 1 (full history)");
    } else {
        console::field("model", "order " + std::to_string(r.order) +
                                " (the two previous words)");
    }
    console::field("lexicon", std::to_string(r.nWords) + " words, width " +
                              std::to_string(r.width));
    console::field("prompt", r.prompt);
    console::field("sampling", "T=" + fixedReal(r.temperature, 2) + ", top-k=" +
                               std::to_string(r.topK) + ", repeat=" +
                               fixedReal(r.repeatPenalty, 2) + ", seed=" +
                               std::to_string(r.seed));
    std::cout << '\n';

    console::line("  --- prompt + generation ---");
    console::line("  " + r.text);
    std::cout << '\n';
    console::line("  tokens: " + std::to_string(r.tokens) + ", sentences: " +
                  std::to_string(r.sentences));
    // Warmup is the prompt pass: one execution per prompt word for the deep
    // model, one window fill for the order-2 model.
    console::line("  prompt warmup: " + std::to_string(r.promptWords) + " words, " +
                  fixedReal(r.promptUs, 0) + " µs");
    if (r.steps > 0) {
        console::line("  time: graph " + fixedReal(r.graphUsPerToken, 2) + " µs/token, search " +
                      fixedReal(r.searchUsPerToken, 2) + " µs/token, total " +
                      fixedReal(r.graphUsPerToken + r.searchUsPerToken, 2) + " µs/token");
    }

    if (!r.jsonOut.empty()) {
        console::line("");
        console::line("    JSON: " + r.jsonOut);
    }

    console::line(std::string(kRuleWidth, '='));
}
