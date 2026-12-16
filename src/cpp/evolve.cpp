// Evolution operators over flat graphs.

#include "evolve.h"

#include <algorithm>
#include <random>
#include <utility>
#include <vector>

Graph buildRandomGraph(int digits, int internalNodes, uint64_t seed) {
    static const Op kOps[] = {Op::Add, Op::Mul, Op::Mod10, Op::Div10, Op::Copy};
    constexpr int kNumOps = static_cast<int>(sizeof(kOps) / sizeof(kOps[0]));

    Graph g;
    g.addConst(0);                                     // node 0 = guaranteed zero
    for (int i = 0; i < 2 * digits; ++i) g.addInput();

    Rng rng(seed);
    for (int k = 0; k < internalNodes; ++k) {
        const Op op = kOps[rng.range(0, kNumOps - 1)];
        const int32_t hi = static_cast<int32_t>(g.nodes.size()) - 1;
        const int32_t a = rng.range(0, hi);
        const int32_t b = (arityOf(op) == 2) ? rng.range(0, hi) : 0;
        g.addNode(op, a, b);
    }

    // Outputs: the last 2*digits nodes.
    const int32_t n = static_cast<int32_t>(g.nodes.size());
    for (int i = 0; i < 2 * digits; ++i) {
        g.outputs.push_back(n - 2 * digits + i);
    }
    g.repair();
    return g;
}

void mutate(Graph& g, double rate, Rng& rng) {
    static const Op kMutableOps[] = {Op::Add, Op::Mul, Op::Mod10, Op::Div10, Op::Copy};
    constexpr int kNumMutable = static_cast<int>(sizeof(kMutableOps) / sizeof(kMutableOps[0]));

    const int32_t n = static_cast<int32_t>(g.nodes.size());
    for (int32_t i = 1; i < n; ++i) {          // 0 is reserved for Const 0
        Node& node = g.nodes[static_cast<size_t>(i)];
        if (isLeafOp(node.op)) continue;
        if (!rng.chance(rate)) continue;

        if (rng.chance(0.35)) {
            node.op    = kMutableOps[rng.range(0, kNumMutable - 1)];
            node.arity = arityOf(node.op);
        } else {
            const uint8_t slot = static_cast<uint8_t>(rng.range(0, node.arity - 1));
            node.in[slot] = rng.range(0, i - 1);
        }
    }
    g.repair();
}

Graph crossover(const Graph& a, const Graph& b, Rng& rng) {
    const size_t n = std::min(a.nodes.size(), b.nodes.size());
    if (n < 3) return a;

    const size_t cut = 1 + static_cast<size_t>(rng.range(0, static_cast<int32_t>(n) - 2));

    Graph child;
    child.nodes.reserve(a.nodes.size() + b.nodes.size());
    for (size_t i = 0; i < cut; ++i) child.nodes.push_back(a.nodes[i]);
    for (size_t i = cut; i < b.nodes.size(); ++i) child.nodes.push_back(b.nodes[i]);

    child.inputs  = rng.chance(0.5) ? a.inputs  : b.inputs;
    child.outputs = rng.chance(0.5) ? a.outputs : b.outputs;
    child.repair();
    return child;
}

double fitness(const Graph& g, const Dataset& ds) {
    std::vector<int32_t> values(g.nodes.size(), 0);
    std::vector<int32_t> out(g.outputs.size(), 0);
    const int cols = 2 * ds.digits;

    size_t ok = 0, total = 0;
    for (size_t e = 0; e < ds.n; ++e) {
        executeInto(g, ds.in(e), static_cast<size_t>(2 * ds.digits),
                    out.data(), values.data());
        for (int k = 0; k < cols; ++k) {
            ++total;
            if (out[static_cast<size_t>(k)] == ds.tg(e)[k]) ++ok;
        }
    }
    return total ? static_cast<double>(ok) / static_cast<double>(total) : 0.0;
}

Graph evolve(const Graph& seedGraph, const Dataset& train,
             int popSize, int generations, double rate,
             uint64_t seed, bool verbose, const EvolveProgress& progress) {
    Rng rng(seed);

    std::vector<Graph> pop;
    pop.reserve(static_cast<size_t>(popSize));
    pop.push_back(seedGraph);
    for (int i = 1; i < popSize; ++i) {
        Graph child = seedGraph;
        mutate(child, rate, rng);
        pop.push_back(std::move(child));
    }

    std::vector<double> fit(static_cast<size_t>(popSize), 0.0);
    for (int i = 0; i < popSize; ++i) fit[static_cast<size_t>(i)] = fitness(pop[static_cast<size_t>(i)], train);

    size_t bestIdx = 0;
    for (int i = 1; i < popSize; ++i) {
        if (fit[static_cast<size_t>(i)] > fit[bestIdx]) bestIdx = static_cast<size_t>(i);
    }
    double bestFit = fit[bestIdx];
    Graph  best    = pop[bestIdx];

    for (int gen = 0; gen < generations; ++gen) {
        std::vector<Graph> next;
        next.reserve(static_cast<size_t>(popSize));
        next.push_back(best);                       // elitism: keep the best

        while (static_cast<int>(next.size()) < popSize) {
            const int32_t i1 = rng.range(0, popSize - 1);
            const int32_t i2 = rng.range(0, popSize - 1);
            const int32_t i3 = rng.range(0, popSize - 1);
            const int32_t winner =
                (fit[static_cast<size_t>(i1)] >= fit[static_cast<size_t>(i2)])
                    ? ((fit[static_cast<size_t>(i1)] >= fit[static_cast<size_t>(i3)]) ? i1 : i3)
                    : ((fit[static_cast<size_t>(i2)] >= fit[static_cast<size_t>(i3)]) ? i2 : i3);

            Graph child = pop[static_cast<size_t>(winner)];
            if (rng.chance(0.25) && popSize > 2) {
                const int32_t other = rng.range(0, popSize - 1);
                child = crossover(child, pop[static_cast<size_t>(other)], rng);
            }
            mutate(child, rate, rng);
            next.push_back(std::move(child));
        }

        pop.swap(next);
        for (int i = 0; i < popSize; ++i) fit[static_cast<size_t>(i)] = fitness(pop[static_cast<size_t>(i)], train);

        const size_t genBest = static_cast<size_t>(std::max_element(fit.begin(), fit.end()) - fit.begin());
        if (fit[genBest] > bestFit) {
            bestFit = fit[genBest];
            best    = pop[genBest];
        }

        if (verbose && (gen % 5 == 0 || gen == generations - 1) && progress) {
            progress(gen, fit[genBest], bestFit, best.nodeCount());
        }
    }
    return best;
}
