#pragma once
// Command-line options shared by every mode. Defaults match the historical
// binary so scripts that pass no flags keep the same behaviour.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct Options {
    int      digits      = 4;
    size_t   examples    = 1000;
    uint64_t seed        = 42;
    double   minSeconds  = 0.25;
    bool     doEvolve    = false;
    bool     fromRandom  = false;
    int      popSize     = 64;
    int      generations = 20;
    bool     writeJson   = false;
    bool     forceFloat  = false;         // --float: run even a hard graph in float
    bool     help        = false;
    std::vector<std::string> loadPaths;   // --load <file>: run trained graphs
    std::string queryPath;                // --query <file>: arbitrary vectors -> word

    // Autoregressive generation.
    std::string generatePath;
    std::string prompt          = "once upon a time";
    int         genTokens       = 20;
    bool        genTokensSet    = false;
    int         sentences       = 0;
    int         topK            = 5;
    double      temperature     = 0.8;
    double      repeatPenalty   = 1.12;
    bool        ignoreEos       = false;
    std::string generateOut;
    bool        scalarKernels   = false;   // --scalar: force scalar int8 kernels
    bool        demo            = false;

    // Conversational inference from the int8 chat export.
    bool        chat            = false;
    std::string chatDir         = "results/graphgpt/chat";

    // Hybrid BARE retrieval + Graph-GPT reranking.
    bool        hybrid          = false;
    std::string bareModel       = "results/bare_dialog/model-k8-semantic256.bare";
    double      bareThreshold   = 0.2;
    int         bareTop         = 16;
    double      bareHint        = 0.0;
    int         bareMaxCandidates = 0;
    int         bareSketchTop   = 0;
    int         bareSketchScan  = 0;
    int         bareTopM        = 32;
    std::string hybridEvalPath;
    std::string hybridOut;
};
