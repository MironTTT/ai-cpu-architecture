// Default mode: structural multiply graph, cascade diagnostics, benchmark,
// optional evolution demo, and the results/ JSON export.

#include "bench.h"

#include "evolve.h"
#include "json.h"
#include "print.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

// Decimal value of a digit vector, least significant digit first.
long long digitsToInt(const std::vector<int32_t>& out) {
    long long got = 0;
    long long mul = 1;
    for (size_t k = 0; k < out.size(); ++k) {
        got += static_cast<long long>(out[k]) * mul;
        mul *= 10;
    }
    return got;
}

}   // namespace

int runMultiplyMode(const Options& opt) {
    const int digits = opt.digits;
    printMultiplyBanner(digits);

    const MulGraph mg = buildMulGraph(digits);
    const Graph& graph = mg.graph;

    printGraphOverview(graph);

    // The executor reads node values in array order with no recursion, so one
    // edge pointing forwards would silently read a stale slot.
    if (!graph.isValidDag()) {
        console::error("graph is not a valid DAG");
        return 1;
    }

    const Dataset ds = genExamples(opt.examples, digits, opt.seed);
    const CascadeInfo ci = analyzeCascade(ds);
    printCascadeSummary(ci.maxColumnSum, ci.maxCarry);

    {
        std::vector<int32_t> values(graph.nodes.size(), 0);
        std::vector<int32_t> out(graph.outputs.size(), 0);
        executeInto(graph, ds.in(ci.worst), static_cast<size_t>(2 * digits),
                    out.data(), values.data());

        const long long got = digitsToInt(out);
        const long long want = static_cast<long long>(ds.a[ci.worst]) * ds.b[ci.worst];
        const int overflowCarry = values[static_cast<size_t>(mg.overflowCarry)];
        const bool overflowZero = overflowCarry == 0;
        printWorstExample(static_cast<int>(ds.a[ci.worst]),
                          static_cast<int>(ds.b[ci.worst]),
                          got, got == want, overflowCarry, overflowZero);
    }

    // All-nines operands make the middle column sum maximal and far above 99, so
    // multi-digit carries must stay exact across every column.
    {
        const int64_t nine = ipow10(digits) - 1;
        const int64_t want = nine * nine;

        std::vector<int32_t> in(static_cast<size_t>(2 * digits), 9);
        const std::vector<int32_t> out = execute(graph, in);

        const long long got = digitsToInt(out);
        printAllNines(static_cast<long long>(nine), got, got == want);
    }

    const BenchStats st = runBenchmark(graph, ds, opt.minSeconds);
    printBenchStats(st, graph.nodeCount());

    // A zero rate means the batch never completed a pass; the comparison would
    // divide by it.
    if (st.examplesPerSec > 0.0) printComparison(st, graph.paramCount());

    if (opt.doEvolve) {
        // The demo shows the trend, not a converged run, so training stays small
        // and its seed differs from the benchmark seed to keep the sets disjoint.
        const Dataset train = genExamples(std::min<size_t>(ds.n, 200), digits, opt.seed + 1);
        const Graph start = opt.fromRandom
            ? buildRandomGraph(digits, 200, opt.seed + 11)
            : graph;

        const double startFit = fitness(start, train);
        const size_t startNodes = start.nodeCount();

        // Progress is buffered rather than printed from the evolution loop: the
        // console layer owns the final order of the whole demo block.
        std::vector<EvolutionStep> steps;
        const Graph evolved = evolve(start, train, opt.popSize, opt.generations,
                                     0.10, opt.seed + 7, true,
                                     [&steps](int gen, double genBest, double overall, size_t nodes) {
                                         steps.push_back({gen, genBest, overall, nodes});
                                     });
        const BenchStats est = runBenchmark(evolved, ds, 0.05);

        EvolutionSummary s;
        s.fromRandom    = opt.fromRandom;
        s.startNodes    = startNodes;
        s.startFitness  = startFit;
        s.popSize       = opt.popSize;
        s.generations   = opt.generations;
        s.trainExamples = train.n;
        s.afterFitness  = fitness(evolved, train);
        s.freshAccuracy = est.accuracyDigits * 100.0;
        s.evolvedNodes  = evolved.nodeCount();
        s.startPerfect  = !opt.fromRandom;
        s.steps         = std::move(steps);
        printEvolutionSummary(s);
    }

    if (opt.writeJson) {
        const std::filesystem::path dir  = findResultsDir();
        const std::filesystem::path path = dir / "graph_cpp_results.json";

        // The writer records the overflow flag, and the diagnostics block above
        // keeps only the printed copy, so the worst example runs again here.
        std::vector<int32_t> values(graph.nodes.size(), 0);
        std::vector<int32_t> out(graph.outputs.size(), 0);
        executeInto(graph, ds.in(ci.worst), static_cast<size_t>(2 * digits),
                    out.data(), values.data());
        const bool overflowZero = values[static_cast<size_t>(mg.overflowCarry)] == 0;

        if (writeGraphResults(path, digits, ds.n, opt.seed, graph, st, ci, overflowZero)) {
            printJsonWritten(path.string());
        } else {
            console::error("could not write " + path.string());
        }
    }

    printDone();
    return 0;
}
