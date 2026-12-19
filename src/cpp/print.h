#pragma once
// Every console line the executable writes. No other module includes <iostream>.
//
// Report functions take records instead of loose numbers so formatting stays in
// one place and the logic modules stay free of layout decisions.

#include "bench.h"
#include "generate.h"
#include "graph.h"
#include "json.h"
#include "options.h"
#include "query.h"
#include "tasks.h"
#include "words.h"

#include <cstddef>
#include <string>
#include <vector>

namespace console {

// Banner: a rule of '=' with the title between two of them.
void banner(const std::string& title);

// "[index] title" for numbered sections.
void section(int index, const std::string& title);

// Dashed separator.
void rule();

// "    name: value" with the label padded to a fixed column.
void field(const std::string& name, const std::string& value);

void field(const std::string& name, size_t value);
void field(const std::string& name, double value, int precision = 4);

// Raw line; used for rows and free text.
void line(const std::string& text);

// Raw line without a trailing newline.
void raw(const std::string& text);

// Error message on stderr, prefixed with the tag.
void error(const std::string& text);

// Stdin access for the interactive chat mode. Only this translation unit
// includes <iostream>, so line reading and the prompt stay here.
bool stdinIsTty();
bool readStdinLine(std::string& line);
void prompt(const std::string& text);

void printHelp();

}   // namespace console

// ---- multiply mode ----

void printMultiplyBanner(int digits);
void printGraphOverview(const Graph& g);
void printCascadeSummary(int maxColumnSum, int maxCarry);
void printWorstExample(int a, int b, long long got, bool ok, int overflowCarry, bool overflowZero);
void printAllNines(long long nine, long long got, bool ok);
void printBenchStats(const BenchStats& st, size_t nodes);
void printComparison(const BenchStats& st, size_t params);
void printEvolutionSummary(const EvolutionSummary& s);
void printJsonWritten(const std::string& path);
void printDone();

// ---- load mode ----

void printLoadBanner();
void printGraphSeparator(size_t index, const std::string& path);

void printBitGraphHeader(const LoadedGraph& lg, size_t softNodes, bool useFloat);
void printBitStructure(const Graph& g);
void printOutputs(const Graph& g);
void printTruthTableHead(const LoadedGraph& lg, const TaskTable& tt, bool useFloat);
void printBitReport(const LoadReport& rep, const LoadEntry& entry);

void printConceptHeader(const LoadedGraph& lg);
void printConceptStructure(const LoadedGraph& lg);
void printConceptTableHead(const LoadedGraph& lg, const ConceptTable& tt);
void printConceptReport(const ConceptReport& rep, const LoadEntry& entry);

void printWordHeader(const LoadedGraph& lg, const CodebookInfo& cb);
void printWordStructure(const LoadedGraph& lg);
void printWordTableHead(const WordSpec& s);
void printWordChecksums(const WordReport& rep, const WordSpec& s);
void printWordExamples(const LoadedGraph& lg, const WordLexicon& lex, size_t show);
void printWordReport(const WordReport& rep, const WordSpec& s, const LoadEntry& entry);

void printLoadSummary(const std::vector<LoadEntry>& entries, double seconds);

// ---- query and generation ----

void printQueryReport(const QueryReport& r);
void printGenerateReport(const GenerateReport& r);
