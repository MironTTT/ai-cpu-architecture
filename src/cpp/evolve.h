#pragma once
// Evolution operators: random start, mutation, crossover, fitness, selection.
//
// The operators know nothing about the task. A graph is data, so the same
// mutate/crossover pair works for any table of examples.

#include "graph.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>

// Deterministic RNG, shared by every operator so a run depends only on --seed.
struct Rng {
    std::mt19937_64 gen;
    explicit Rng(uint64_t seed) : gen(seed) {}

    double unit() { return static_cast<double>(gen() >> 11) * (1.0 / 9007199254740992.0); }
    bool   chance(double p) { return unit() < p; }
    int32_t range(int32_t lo, int32_t hi) {
        return lo + static_cast<int32_t>(gen() % (static_cast<uint64_t>(hi - lo) + 1ULL));
    }
};

// Start point for pure evolution: noise assembled from ops, with no structural
// knowledge of the task.
Graph buildRandomGraph(int digits, int internalNodes, uint64_t seed);

// Change an op type or redirect one edge. Inputs and consts are left alone,
// otherwise the graph loses its interface.
void mutate(Graph& g, double rate, Rng& rng);

// Node prefix from one parent, tail from the other. Tail edges keep their
// indices, so the structure splices without reindexing; repair() resolves
// conflicts.
Graph crossover(const Graph& a, const Graph& b, Rng& rng);

double fitness(const Graph& g, const Dataset& ds);

// Called once per reported generation; empty disables progress output.
using EvolveProgress = std::function<void(int gen, double genBest, double overall, size_t nodes)>;

// Tournament selection plus elitism.
Graph evolve(const Graph& seedGraph, const Dataset& train,
             int popSize, int generations, double rate,
             uint64_t seed, bool verbose, const EvolveProgress& progress);
