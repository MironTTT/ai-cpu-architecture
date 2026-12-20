// Entry point: console setup, argument parsing, mode dispatch.

#include "bench.h"
#include "chat.h"
#include "generate.h"
#include "load.h"
#include "options.h"
#include "print.h"
#include "query.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#  define NOMINMAX
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

namespace {

// The option index advances only when a value follows, so a failed read leaves
// the parsed Options untouched and the caller aborts on the same word.
bool takeInt(int argc, char** argv, int& i, const char* flag, int& out) {
    if (i + 1 >= argc) {
        console::error(std::string("expected an integer after ") + flag);
        return false;
    }
    out = std::atoi(argv[++i]);
    return true;
}

bool takeNumber(int argc, char** argv, int& i, const char* flag, double& out) {
    if (i + 1 >= argc) {
        console::error(std::string("expected a number after ") + flag);
        return false;
    }
    out = std::atof(argv[++i]);
    return true;
}

bool takeValue(int argc, char** argv, int& i, const char* flag, const char* what,
               std::string& out) {
    if (i + 1 >= argc) {
        console::error(std::string("expected ") + what + " after " + flag);
        return false;
    }
    out = argv[++i];
    return true;
}

// Flag names, clamps and defaults are the historical ones: scripts that pass no
// flags keep the same behaviour, including the silent abort on a bad number.
bool parseArgs(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            opt.help = true;
        } else if (arg == "--digits") {
            if (!takeInt(argc, argv, i, "--digits", opt.digits)) return false;
            if (opt.digits < 1) opt.digits = 1;
            if (opt.digits > 9) opt.digits = 9;
        } else if (arg == "--examples") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--examples", v) || v <= 0) return false;
            opt.examples = static_cast<size_t>(v);
        } else if (arg == "--seed") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--seed", v)) return false;
            opt.seed = static_cast<uint64_t>(static_cast<uint32_t>(v));
        } else if (arg == "--time") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--time", v) || v <= 0) return false;
            opt.minSeconds = static_cast<double>(v) / 1000.0;
        } else if (arg == "--pop") {
            if (!takeInt(argc, argv, i, "--pop", opt.popSize) || opt.popSize < 2) return false;
        } else if (arg == "--gens") {
            if (!takeInt(argc, argv, i, "--gens", opt.generations) || opt.generations < 1) {
                return false;
            }
        } else if (arg == "--evolve") {
            opt.doEvolve = true;
        } else if (arg == "--from-random") {
            opt.fromRandom = true;
        } else if (arg == "--json") {
            opt.writeJson = true;
        } else if (arg == "--float") {
            opt.forceFloat = true;
        } else if (arg == "--load") {
            std::string path;
            if (!takeValue(argc, argv, i, "--load", "a file path", path)) return false;
            opt.loadPaths.push_back(path);
        } else if (arg == "--query") {
            if (!takeValue(argc, argv, i, "--query", "a file path", opt.queryPath)) {
                return false;
            }
        } else if (arg == "--generate") {
            if (!takeValue(argc, argv, i, "--generate", "a file path", opt.generatePath)) {
                return false;
            }
        } else if (arg == "--prompt") {
            if (!takeValue(argc, argv, i, "--prompt", "a value", opt.prompt)) return false;
        } else if (arg == "--tokens") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--tokens", v) || v < 1) return false;
            opt.genTokens = std::min(v, 4000);
            opt.genTokensSet = true;
        } else if (arg == "--sentences") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--sentences", v) || v < 0) return false;
            opt.sentences = v;
        } else if (arg == "--top-k" || arg == "--topk") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--top-k", v) || v < 1) return false;
            opt.topK = v;
        } else if (arg == "--temperature") {
            if (!takeNumber(argc, argv, i, "--temperature", opt.temperature)) return false;
            if (!(opt.temperature > 0.0)) opt.temperature = 0.01;
        } else if (arg == "--repeat-penalty") {
            if (!takeNumber(argc, argv, i, "--repeat-penalty", opt.repeatPenalty)) return false;
            if (opt.repeatPenalty < 1.0) opt.repeatPenalty = 1.0;
        } else if (arg == "--ignore-eos") {
            opt.ignoreEos = true;
        } else if (arg == "--scalar") {
            opt.scalarKernels = true;
        } else if (arg == "--out") {
            if (!takeValue(argc, argv, i, "--out", "a value", opt.generateOut)) return false;
        } else if (arg == "--demo") {
            opt.demo = true;
        } else if (arg == "--chat") {
            opt.chat = true;
        } else if (arg == "--chat-dir") {
            if (!takeValue(argc, argv, i, "--chat-dir", "a directory", opt.chatDir)) {
                return false;
            }
        } else if (arg == "--hybrid") {
            opt.hybrid = true;
        } else if (arg == "--bare-model") {
            if (!takeValue(argc, argv, i, "--bare-model", "a file path", opt.bareModel)) {
                return false;
            }
        } else if (arg == "--bare-threshold") {
            if (!takeNumber(argc, argv, i, "--bare-threshold", opt.bareThreshold)) return false;
            opt.bareThreshold = std::max(0.0, std::min(1.0, opt.bareThreshold));
        } else if (arg == "--bare-top") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--bare-top", v) || v < 1) return false;
            opt.bareTop = std::min(v, 64);
        } else if (arg == "--bare-hint") {
            if (!takeNumber(argc, argv, i, "--bare-hint", opt.bareHint)) return false;
            opt.bareHint = std::max(0.0, opt.bareHint);
        } else if (arg == "--bare-max-candidates") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--bare-max-candidates", v) || v < 0) return false;
            opt.bareMaxCandidates = v;
        } else if (arg == "--bare-sketch-top") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--bare-sketch-top", v) || v < 0) return false;
            opt.bareSketchTop = std::min(v, 64);
        } else if (arg == "--bare-sketch-scan") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--bare-sketch-scan", v) || v < 0) return false;
            opt.bareSketchScan = v;
        } else if (arg == "--bare-top-m") {
            int v = 0;
            if (!takeInt(argc, argv, i, "--bare-top-m", v) || v < 1) return false;
            opt.bareTopM = std::min(v, 256);
        } else if (arg == "--hybrid-eval") {
            if (!takeValue(argc, argv, i, "--hybrid-eval", "a file path", opt.hybridEvalPath)) {
                return false;
            }
            opt.hybrid = true;
        } else if (arg == "--hybrid-out") {
            if (!takeValue(argc, argv, i, "--hybrid-out", "a file path", opt.hybridOut)) {
                return false;
            }
        } else {
            console::error("unknown option: " + arg + " (see --help)");
            return false;
        }
    }
    return true;
}

}   // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    Options opt;
    if (!parseArgs(argc, argv, opt)) return 2;
    if (opt.help) {
        console::printHelp();
        return 0;
    }

    // Graph-GPT demo: the exported deep graph plus a story-length token budget.
    if (opt.demo && opt.generatePath.empty()) {
        opt.generatePath = "results/graphs/graphgpt-deep.json";
    }
    if (opt.demo) {
        opt.genTokens = 600;
        if (opt.sentences == 0) opt.sentences = 12;
        if (opt.temperature == 0.8) opt.temperature = 0.9;
        if (opt.topK == 5) opt.topK = 8;
        if (opt.repeatPenalty == 1.12) opt.repeatPenalty = 1.15;
    }

    if (opt.chat || opt.hybrid) {
        // Answers can be longer than a story prompt, so chat gets a larger
        // default unless --tokens was given explicitly.
        if (!opt.genTokensSet) opt.genTokens = 48;
        const ChatReport rep = runChatMode(opt);
        return rep.exitCode;
    }

    if (!opt.generatePath.empty()) {
        const GenerateReport rep = runGenerateMode(opt);
        return rep.exitCode;
    }

    // Text-to-Concept: ready vectors in, one word out; the graph is optional.
    if (!opt.queryPath.empty()) {
        const QueryReport rep = runQueryMode(opt);
        return rep.exitCode;
    }

    // Trained graphs: no multiply benchmark, just load and check.
    if (!opt.loadPaths.empty()) return runLoadMode(opt);

    return runMultiplyMode(opt);
}
