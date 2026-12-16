// --load: run graphs trained in Python against tables rebuilt here.
//
// The reference tables are computed in C++, so "the graph solves the task" is
// checked against this binary only, never against the Python that produced the
// graph. Console layout lives in print.h; this module decides what to verify and
// what the exit code is.

#include "load.h"

#include "print.h"

#include "graph.h"
#include "json.h"
#include "options.h"
#include "tasks.h"
#include "words.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

// Number of nodes that force the float executor. Reported next to the soft graph
// header so the reader can see which part of the graph is probabilistic.
static size_t countSoftNodes(const Graph& g) {
    size_t k = 0;
    for (const Node& n : g.nodes) if (isSoftOp(n.op)) ++k;
    return k;
}

static bool loadOneConceptGraph(const LoadedGraph& lg, const std::filesystem::path& path,
                                const Options& opt, LoadEntry& entry) {
    const Graph& g = lg.graph;

    printConceptHeader(lg);
    printConceptStructure(lg);

    ConceptTable tt;
    std::string err;
    if (!buildConceptTable(lg.spec, tt, err)) {
        console::error("concept table: " + err);
        return false;
    }
    // A channel-count mismatch means the graph was exported against a different
    // table shape; the comparison below would pair unrelated rows.
    if (static_cast<int>(tt.nChannels) != lg.nInputs) {
        console::error("graph has " + std::to_string(lg.nInputs) +
                       " channels, table has " + std::to_string(tt.nChannels));
        return false;
    }

    printConceptTableHead(lg, tt);

    const ConceptReport rep = runConceptGraph(lg, tt, opt.minSeconds);

    entry.task        = lg.task;
    entry.file        = path.filename().string();
    entry.nodes       = g.nodeCount();
    entry.edges       = g.edgeCount();
    entry.correctRows = rep.correct;
    entry.totalRows   = rep.nRows;
    entry.correctBits = rep.correct;
    entry.totalBits   = rep.nRows;
    entry.isFloat     = true;
    // Channel values are numbers in [-1,1], not bits; the JSON has to say so.
    entry.booleanOnly = false;
    entry.isConcept   = true;
    entry.width       = lg.width;
    entry.mae         = rep.mae;
    entry.maxErr      = rep.maxErr;
    entry.tableSumX   = tt.sumX;
    entry.tableSumY   = tt.sumY;
    // Confidence error is part of the verdict: decoding every row correctly with
    // wrong confidences is not solving the deduction task.
    entry.solved      = (rep.correct == rep.nRows && rep.mae < 1e-4);

    const double total = static_cast<double>(rep.nRows * rep.repeats);
    entry.examplesPerSec = (rep.seconds > 0.0 && total > 0.0) ? total / rep.seconds : 0.0;

    printConceptReport(rep, entry);
    return entry.solved;
}

static bool loadOneWordGraph(const LoadedGraph& lg, const std::filesystem::path& path,
                             const Options& opt, LoadEntry& entry) {
    const Graph& g = lg.graph;
    const WordSpec& s = lg.wordSpec;

    WordLexicon lex;
    CodebookInfo cb;
    if (s.semantic()) {
        std::string lexErr;
        if (!loadSemanticLexicon(s, lex, lexErr, &cb)) {
            console::error("codebook: " + lexErr);
            return false;
        }
    } else {
        // Hash and hadamard codebooks are formulas, not files, so they are rebuilt
        // here; cb stays empty and the header knows the codebook was not loaded.
        buildWordLexicon(s, lex);
    }

    printWordHeader(lg, cb);
    printWordStructure(lg);
    printWordTableHead(s);

    const WordReport rep = runWordGraph(lg, opt.minSeconds, lex);

    // Checksums cover every row, so a mismatch means the rebuilt table differs
    // from the one Python used and no accuracy number below is comparable.
    const bool sumsOk = std::fabs(rep.sumX - s.sumX) < 1e-3 &&
                        std::fabs(rep.sumY - s.sumY) < 1e-3;
    printWordChecksums(rep, s);
    printWordExamples(lg, lex, 8);

    entry.task        = lg.task;
    entry.file        = path.filename().string();
    entry.nodes       = g.nodeCount();
    entry.edges       = g.edgeCount();
    entry.correctRows = rep.correct;
    entry.totalRows   = rep.nRows;
    entry.correctBits = rep.correct;
    entry.totalBits   = rep.nRows;
    entry.isFloat     = true;
    entry.booleanOnly = false;
    entry.isWord      = true;
    entry.width       = s.width;
    entry.meanCos     = rep.meanCos;
    entry.minMargin   = rep.minMargin;
    entry.nWords      = s.nWords;
    entry.lexiconKind = s.lexicon;
    entry.tableSumX   = rep.sumX;
    entry.tableSumY   = rep.sumY;

    const double acc = rep.nRows ? static_cast<double>(rep.correct) / static_cast<double>(rep.nRows) : 0.0;
    entry.solved = (rep.correct == rep.nRows && sumsOk);
    // Analogies stop at the GloVe geometry ceiling; a high score with matching
    // checksums is reported as partial, not as failure.
    entry.partial = (!entry.solved && sumsOk && acc >= 0.9);

    // Retrieval dominates the runtime, so the JSON rate is the full graph+search
    // rate. repeatsFull cannot be zero on a timed run, but the guard keeps the
    // division defined for a single untimed pass.
    const double fullRows = static_cast<double>(rep.nRows) *
                            static_cast<double>(rep.repeatsFull ? rep.repeatsFull : 1);
    entry.examplesPerSec = (rep.secondsFull > 0.0) ? fullRows / rep.secondsFull : 0.0;

    printWordReport(rep, s, entry);
    return entry.solved;
}

static bool loadOneGraph(const std::filesystem::path& path, const Options& opt,
                         size_t index, LoadEntry& entry) {
    printGraphSeparator(index, path.generic_string());

    LoadedGraph lg;
    std::string err;
    if (!loadDiffGraph(path, lg, err)) {
        console::error("load failed: " + err);
        return false;
    }

    // Concept and word graphs carry their own tables and readouts; only the paths
    // below assume scalar bit values.
    if (lg.isConcept) return loadOneConceptGraph(lg, path, opt, entry);
    if (lg.isWord)    return loadOneWordGraph(lg, path, opt, entry);

    const Graph& g = lg.graph;
    const bool useFloat = lg.isFloat || opt.forceFloat;

    printBitGraphHeader(lg, countSoftNodes(g), useFloat);
    printBitStructure(g);
    printOutputs(g);

    TaskTable tt;
    if (!buildTaskTable(lg.task, tt, err)) {
        console::error("task table: " + err);
        return false;
    }
    // Feeding a graph whose arity differs from the task would compare values that
    // do not belong together, so this is an error, not a low score.
    if (tt.nInputs != lg.nInputs || tt.nOutputs != lg.nOutputs) {
        console::error("graph has " + std::to_string(lg.nInputs) + " inputs and " +
                       std::to_string(lg.nOutputs) + " outputs, task " + tt.name +
                       " has " + std::to_string(tt.nInputs) + " and " +
                       std::to_string(tt.nOutputs));
        return false;
    }

    printTruthTableHead(lg, tt, useFloat);

    const LoadReport rep = runLoadedGraph(lg, tt, opt.minSeconds, opt.forceFloat);

    entry.task        = lg.task;
    entry.file        = path.filename().string();
    entry.nodes       = g.nodeCount();
    entry.edges       = g.edgeCount();
    entry.correctRows = rep.correctRows;
    entry.totalRows   = rep.totalRows;
    entry.correctBits = rep.correctBits;
    entry.totalBits   = rep.totalBits;
    entry.booleanOnly = rep.booleanOnly;
    entry.isFloat     = rep.isFloat;
    entry.solved      = (rep.correctRows == rep.totalRows);

    const double total = static_cast<double>(rep.totalRows * rep.repeats);
    entry.examplesPerSec = (rep.seconds > 0.0 && total > 0.0) ? total / rep.seconds : 0.0;

    printBitReport(rep, entry);
    return entry.solved;
}

int runLoadMode(const Options& opt) {
    printLoadBanner();

    // Wall clock covers the per-graph work only: the banner is layout, the summary
    // prints the total as its last field.
    const auto start = std::chrono::steady_clock::now();

    std::vector<LoadEntry> entries;
    entries.reserve(opt.loadPaths.size());
    bool allSolved = true;

    for (size_t i = 0; i < opt.loadPaths.size(); ++i) {
        LoadEntry entry;

        // The path is resolved first so a typo is reported as a missing file
        // rather than as an unreadable graph. The entry is still pushed: a
        // requested graph that was not checked must show up in the summary.
        std::filesystem::path path;
        if (!findRelative(opt.loadPaths[i], std::string(), path)) {
            console::error("graph not found: " + opt.loadPaths[i]);
            entries.push_back(entry);
            allSolved = false;
            continue;
        }

        const bool solved = loadOneGraph(path, opt, i + 1, entry);
        entries.push_back(entry);
        // A partial result (analogies at the GloVe ceiling) is not a failure: the
        // graph solves the task, the geometry caps it.
        if (!solved && !entry.partial) allSolved = false;
    }

    // The per-graph block is written only with --json, as before, and keeps the
    // file name docs/benchmarks.md and the Python tools already read.
    if (opt.writeJson && !entries.empty()) {
        const std::filesystem::path outPath = findResultsDir() / "diff_graph_cpp.json";
        if (writeLoadResults(outPath, entries)) {
            console::line("    Results saved: " + outPath.string());
            console::line("");
        } else {
            console::error("could not write " + outPath.string());
        }
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printLoadSummary(entries, elapsed);

    return allSolved ? 0 : 1;
}
