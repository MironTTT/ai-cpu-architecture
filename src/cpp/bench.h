#pragma once
// Default mode: build the structural multiply graph, benchmark it, optionally
// run a short evolution demo, and write results/ JSON.

#include "graph.h"
#include "options.h"

#include <cstddef>
#include <vector>

// One reported evolution generation, buffered while the run is in progress so
// the console layer can print the whole block in order.
struct EvolutionStep {
    int    gen     = 0;
    double genBest = 0.0;
    double overall = 0.0;
    size_t nodes   = 0;
};

// Summary of the optional evolution demo.
struct EvolutionSummary {
    bool     fromRandom    = false;
    size_t   startNodes    = 0;
    double   startFitness  = 0.0;
    int      popSize       = 0;
    int      generations   = 0;
    size_t   trainExamples = 0;
    double   afterFitness  = 0.0;
    double   freshAccuracy = 0.0;
    size_t   evolvedNodes  = 0;
    bool     startPerfect  = false;
    std::vector<EvolutionStep> steps;
};

int runMultiplyMode(const Options& opt);
