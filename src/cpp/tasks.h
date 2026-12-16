#pragma once
// Reference truth tables and concept-space tables, both built in C++.
//
// The checks are independent of Python on purpose: a graph is compared against a
// table computed here, so "the graph solves the task" is not circular.

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct TaskTable {
    std::string name;
    int nInputs  = 0;
    int nOutputs = 0;
    std::vector<std::vector<int32_t>> rows;      // inputs
    std::vector<std::vector<int32_t>> expected;  // expected outputs
};

bool buildTaskTable(const std::string& name, TaskTable& t, std::string& err);

struct LoadReport {
    size_t  correctRows  = 0;
    size_t  totalRows    = 0;
    size_t  correctBits  = 0;
    size_t  totalBits    = 0;
    bool    booleanOnly  = true;
    bool    isFloat      = false;
    int32_t maxValue     = 0;
    float   minFloat     = 0.0f;
    float   maxFloat     = 0.0f;
    double  seconds      = 0.0;
    size_t  repeats      = 0;
};

LoadReport runLoadedGraph(const LoadedGraph& lg, const TaskTable& tt,
                          double minSeconds, bool forceFloat);

// Population count, SWAR: no <bitset> and no intrinsics.
int popcount32(uint32_t v) noexcept;

// Hadamard row: h_c[j] = (-1)^popcount(c & j). Exactly orthogonal, so binding
// concepts is an index xor and distinct concepts have similarity exactly 0.
float hadamardBit(int c, int j) noexcept;

struct ConceptTable {
    size_t  nChannels = 0;
    size_t  nRows     = 0;
    int     width     = 16;
    std::vector<float>  x;    // nRows * nChannels * width
    std::vector<float>  y;    // expected confidence
    std::vector<int8_t> kind; // 0 mp, 1 mt, 2 neg_query, 3 neg_rule
    std::vector<int8_t> depth;
    double sumX = 0.0;
    double sumY = 0.0;
};

bool buildConceptTable(const ConceptSpec& spec, ConceptTable& t, std::string& err);

// Inverse channel decoding: which concept is stored and with what confidence.
void decodeChannel(const float* ch, int width, int nConcepts,
                   int& concept, double& conf);

struct ConceptReport {
    size_t nRows    = 0;
    size_t correct  = 0;
    double mae      = 0.0;
    double maxErr   = 0.0;
    double minOut   = 1e9;
    double maxOut   = -1e9;
    double seconds  = 0.0;
    size_t repeats  = 0;
};

ConceptReport runConceptGraph(const LoadedGraph& lg, const ConceptTable& tt,
                              double minSeconds);
