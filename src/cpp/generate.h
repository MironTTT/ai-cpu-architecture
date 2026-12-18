#pragma once
// Graph-GPT: one graph execution per token.
//
// The last `order` words (or the recurrent state of `state_layers` layers) are
// transitioned, biased, tanh-ed and matched by cosine; sampling happens after
// the readout, so temperature never changes the graph.

#include "options.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Reserved vocabulary indices, fixed by the Python tokenizer.
constexpr int kPadId = 0;
constexpr int kBosId = 1;
constexpr int kUnkId = 2;
constexpr int kEosId = 3;

struct GenerateReport {
    std::string graphPath;
    std::string backend;          // int8-avx2 | int8-scalar | float-graph
    size_t      nodes        = 0;
    size_t      matrices     = 0;
    int         width        = 0;
    int         stateLayers  = 0;
    int         order        = 0;
    int         nWords       = 0;
    std::string prompt;
    std::string text;
    std::string continuation;
    std::vector<int> ids;
    int         tokens       = 0;
    int         sentences    = 0;
    size_t      promptWords  = 0;
    double      promptUs     = 0.0;
    double      graphUsPerToken  = 0.0;
    double      searchUsPerToken = 0.0;
    int         steps        = 0;
    double      temperature  = 0.0;
    int         topK         = 0;
    double      repeatPenalty = 0.0;
    uint64_t    seed         = 0;
    std::string jsonOut;
    int         exitCode     = 0;
};

GenerateReport runGenerateMode(const Options& opt);

// Same tokenization as the Python trainer: words (with inner apostrophes) and
// sentence punctuation.
std::vector<std::string> promptTokens(const std::string& text);

// Join tokens back into text, capitalizing sentence starts.
std::string detokenizeCpp(const std::vector<std::string>& tokens);
