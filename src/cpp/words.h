#pragma once
// Word mode: codebook, table rows, and cosine retrieval.
//
// The table is never stored. Rows are rebuilt from formulas identical to the
// Python generator, so equal checksums mean every row matches, not just average
// agreement.

#include "json.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Codebook layout: 0 = neutral (all ones), 1..nWords = words, then the roles.
struct WordLexicon {
    int width  = 0;
    int nWords = 0;
    std::vector<float> vec;      // (nWords + 1 + nRoles) * width
    std::vector<float> wordMat;  // nWords * width, the search matrix
    std::vector<float> wordNorm; // nWords norms

    const float* at(int idx) const noexcept { return vec.data() + static_cast<size_t>(idx) * static_cast<size_t>(width); }
    const float* word(int i) const noexcept { return wordMat.data() + static_cast<size_t>(i) * static_cast<size_t>(width); }
};

// Facts about a codebook file, reported by the console layer.
struct CodebookInfo {
    std::string path;
    size_t      bytes    = 0;
    size_t      rows     = 0;
    int         width    = 0;
    double      sum      = 0.0;
    double      sumAbs   = 0.0;
    bool        verified = false;
    bool        matched  = true;
};

// Deterministic codebook built from the lexicon kind (hash or hadamard).
void buildWordLexicon(const WordSpec& s, WordLexicon& lex);

// Load a raw float32 codebook written by Python and verify its checksums.
bool loadSemanticLexicon(const WordSpec& s, WordLexicon& lex, std::string& err,
                         CodebookInfo* info = nullptr);

// Role vector index: 0 subj, 1 verb, 2 obj, 3 clause_a, 4 clause_b, 5 decoy.
int wordRoleIndex(const WordSpec& s, int which) noexcept;
std::string wordName(const WordSpec& s, int id);
const char* wordRoleName(int role) noexcept;

// Per-row metadata beyond the vectors: answer and labels.
struct WordRowInfo {
    int  answer = 0;
    int  role   = 0;    // 0 subj, 1 verb, 2 obj
    int  clause = 0;
    int  nUsed  = 1;
    int  word[2][3] = {{0, 0, 0}, {0, 0, 0}};
    bool simple = true;
    bool seen   = true;

    int  nChannels = 4;
    int  nExcl     = 0;              // input words excluded from answers
    int  excl[4]   = {0, 0, 0, 0};
    std::string text;                // human-readable row
    std::string ask;                 // what is asked
};

// Emit receives the row (channels * width floats), the channel count, and the
// labels; returning false stops the enumeration.
using RowEmitter = std::function<bool(const float* row, size_t channels, const WordRowInfo& info)>;

void forEachRow(const WordSpec& s, const WordLexicon& lex, const RowEmitter& emit);

// Cosine argmax over the whole lexicon; `second` is the runner-up.
void retrieveWord(const float* __restrict out, const WordLexicon& lex,
                  int& bestWord, float& bestCos, float& secondCos,
                  int target = -1, float* targetCos = nullptr,
                  const int* excl = nullptr, int nExcl = 0);

// Top-k variant used by the query mode.
void retrieveTopK(const float* __restrict out, const WordLexicon& lex, int k,
                  const std::vector<int>& excl, std::vector<QueryHit>& hits);

struct WordReport {
    size_t nRows = 0, correct = 0;
    size_t correctSeen = 0, totalSeen = 0;
    size_t correctUnseen = 0, totalUnseen = 0;
    size_t correctSimple = 0, totalSimple = 0;
    size_t correctCompound = 0, totalCompound = 0;
    size_t correctRole[3] = {0, 0, 0};
    size_t totalRole[3] = {0, 0, 0};
    double meanCos = 0.0;
    double minMargin = 1e9, medianMargin = 0.0;
    double sumX = 0.0, sumY = 0.0;
    double secondsGraph = 0.0;   // graph execution only
    double secondsFull = 0.0;    // graph + lexicon search
    size_t repeatsGraph = 0, repeatsFull = 0;
};

// Run the word graph over the full table and time both phases.
WordReport runWordGraph(const LoadedGraph& lg, double minSeconds, const WordLexicon& lex);
