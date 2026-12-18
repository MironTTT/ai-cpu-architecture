#pragma once
// JSON: the parser, the diffgraph format (version 1), and every result writer.
//
// The parser is hand-written because the format is small and stable, and the
// project does not take third-party dependencies for the core. Writers keep the
// key names and value formats that the Python tools already read.

#include "graph.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type        type    = Type::Null;
    bool        boolean = false;
    double      number  = 0.0;
    std::string text;
    std::vector<JsonValue> items;                          // Array items
    std::vector<std::pair<std::string, JsonValue>> fields; // Object fields

    const JsonValue* find(const std::string& key) const;
};

// Minimal recursive JSON parser; the error carries a byte offset so a
// hand-edited file can be located.
class JsonParser {
public:
    explicit JsonParser(const std::string& src);

    bool parse(JsonValue& out);
    const std::string& error() const { return err_; }

private:
    const char* begin_;
    const char* p_;
    const char* end_;
    std::string err_;

    bool fail(const char* msg);
    void skipWs();
    bool literal(const char* s);
    bool parseValue(JsonValue& v);
    bool parseNumber(JsonValue& v);
    bool parseString(std::string& out);
    bool parseArray(JsonValue& v);
    bool parseObject(JsonValue& v);
};

// ---- file and path helpers ----

bool readTextFile(const std::filesystem::path& path, std::string& out);

// Raw float32 reader; false when the file size does not match `expect` floats.
bool readFloatFile(const std::filesystem::path& path, size_t expect, std::vector<float>& out);

// Resolve `rel` first against the working directory, then next to `baseFile`.
bool findRelative(const std::string& rel, const std::string& baseFile,
                  std::filesystem::path& found);

// results/ near the working directory, created when missing.
std::filesystem::path findResultsDir();

std::string nowIso();

// Quote and escape a string for JSON output.
std::string jsonQuoted(const std::string& s);

// ---- task specifications carried inside a diffgraph file ----

struct ConceptSpec {
    std::string         task;
    int                 width         = 16;
    int                 nConcepts     = 15;
    int                 continuations = 2;   // C candidates per (A,B) pair
    std::vector<double> confGrid;
};

// Parameters of the word task. The table is never stored: it is defined by
// formulas, so C++ rebuilds it with the same expressions as Python.
struct WordSpec {
    std::string lexicon = "hash";   // hash | hadamard | glove100-dense | ...
    int      width      = 512;
    int      nWords     = 500;
    int      nNouns     = 400;
    int      nVerbs     = 100;
    int      nClauses   = 1;        // 1 or 2 clauses in the superposition
    int      nTriples   = 5000;
    int      nSimple    = 0;        // triples that ask the simple question
    uint32_t strideA    = 682803u;
    uint32_t strideB    = 1165207u;
    int      heldOutEvery = 10;
    double   sumX       = 0.0;      // checksums recorded by Python
    double   sumY       = 0.0;
    std::vector<std::string> words; // word names, only used for examples

    // Semantic mode: the codebook is a file written by Python, and the table is
    // defined by facts/chains/analogies lists.
    std::string vectors;
    double   vectorsSum    = 0.0;
    double   vectorsSumAbs = 0.0;
    bool     verifyVectors = true;
    int      nRoles        = 6;
    std::string kind;                            // facts1 | facts2 | chain | analogy
    std::vector<std::array<int, 3>> facts;
    std::vector<std::array<int, 3>> chains;
    std::vector<std::array<int, 4>> tuples;
    std::vector<int> excludeChannels;
    std::string path;               // path of this JSON, used to find the .f32

    // Graph-GPT.
    std::vector<std::string> matrixPaths;
    std::vector<std::string> biasPaths;
    double logitScale = 20.0;
    int    order      = 2;

    bool semantic() const { return !vectors.empty(); }

    int nRows() const;
    int nChannels() const;
};

// A diffgraph file turned into an engine graph plus its metadata.
struct LoadedGraph {
    Graph       graph;
    std::string task;
    int         nInputs  = 0;
    int         nOutputs = 0;
    bool        isFloat  = false;

    // Concept mode.
    bool        isConcept    = false;
    int         width        = 1;
    int         queryChannel = 0;
    std::vector<std::string> channels;
    ConceptSpec spec;

    // Word mode: same vector executor, but the answer is a word.
    bool        isWord = false;
    WordSpec    wordSpec;

    // Autoregressive generation.
    bool        isGenerate  = false;
    int         stateLayers = 0;
    ParamStore  params;
};

bool loadDiffGraph(const std::filesystem::path& path, LoadedGraph& out, std::string& err);

// Metadata sidecar next to a codebook: glove-dense-w512.f32 -> ...-w512.json.
bool readCodebookMeta(const std::string& codebook, WordSpec& s, std::string& err);

// Matrices are stored [in][out] by Python; the executor needs [out][in] rows.
bool loadGenerateParams(const WordSpec& ws, const std::filesystem::path& graphPath,
                        ParamStore& ps, std::string& err);

// ---- result records written to results/ ----

struct LoadEntry {
    std::string task;
    std::string file;
    size_t      nodes       = 0;
    size_t      edges       = 0;
    size_t      correctRows = 0;
    size_t      totalRows   = 0;
    size_t      correctBits = 0;
    size_t      totalBits   = 0;
    bool        booleanOnly = true;
    bool        isFloat     = false;
    double      examplesPerSec = 0.0;
    bool        solved      = false;

    bool        isConcept   = false;
    int         width       = 0;
    double      mae         = 0.0;
    double      maxErr      = 0.0;
    double      tableSumX   = 0.0;
    double      tableSumY   = 0.0;

    bool        isWord      = false;
    int         nWords      = 0;
    std::string lexiconKind;
    double      meanCos     = 0.0;
    double      minMargin   = 0.0;

    // Partial success: not 100% and not a failure. Only analogies hit this,
    // where GloVe geometry sets the ceiling.
    bool        partial     = false;
};

struct QueryResultJson {
    std::string codebook;
    std::string graph;                  // empty -> null
    int         width      = 0;
    int         nWords     = 0;
    int         nChannels  = 0;
    std::vector<int> exclude;
    std::vector<QueryHit> top;
    std::vector<std::string> names;     // word text per top entry
    double      graphUs    = 0.0;
    double      readoutUs  = 0.0;
    double      totalUs    = 0.0;
    double      loadMs     = 0.0;
    size_t      repsGraph  = 0;
    size_t      repsReadout = 0;
    size_t      repsTotal  = 0;
};

struct GenerateResultJson {
    std::string graph;
    std::string backend;
    std::string prompt;
    double      temperature = 0.0;
    int         topK        = 0;
    uint64_t    seed        = 0;
    size_t      tokens      = 0;
    int         sentences   = 0;
    std::string text;
    std::string continuation;
    std::vector<int> ids;
    bool        hasTiming   = false;
    double      graphUsPerToken  = 0.0;
    double      searchUsPerToken = 0.0;
    int         width        = 0;
    int         order        = 0;
    int         stateLayers  = 0;
    int         nWords       = 0;
};

bool writeGraphResults(const std::filesystem::path& path,
                       int digits, size_t nExamples, uint64_t seed,
                       const Graph& g, const BenchStats& st,
                       const CascadeInfo& ci, bool overflowZero);

bool writeLoadResults(const std::filesystem::path& path,
                      const std::vector<LoadEntry>& entries);

bool writeQueryResult(const std::filesystem::path& path, const QueryResultJson& r);

bool writeGenerateResult(const std::filesystem::path& path, const GenerateResultJson& r);
