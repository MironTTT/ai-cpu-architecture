#pragma once
// Text-to-Concept: ready vectors in, one word out.
//
// A request file carries one or more channels of `width` floats, an optional
// word-mode graph, and search settings. The graph is optional: without one the
// search runs on the first channel directly.

#include "options.h"
#include "words.h"

#include <cstddef>
#include <string>
#include <vector>

struct QueryReport {
    std::string codebook;
    std::string graphPath;      // empty when the search runs without a graph
    std::string graphLabel;
    size_t      channels   = 0;
    int         width      = 0;
    int         nWords     = 0;
    int         topK       = 0;
    std::vector<QueryHit> hits;
    std::vector<std::string> names;
    double      graphUs    = 0.0;
    double      readoutUs  = 0.0;
    double      totalUs    = 0.0;
    double      loadMs     = 0.0;
    std::string jsonOut;        // empty when no JSON was requested
    int         exitCode   = 0;
};

QueryReport runQueryMode(const Options& opt);
