#include "bench.h"
#include "data.h"
#include "hv.h"
#include "memory.h"
#include "model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bare {
namespace {

using Clock = std::chrono::steady_clock;

struct Parsed {
    std::unordered_map<std::string, std::string> values;
    std::unordered_set<std::string> flags;
};

bool isBooleanFlag(const std::string& name) {
    return name == "--no-verify" || name == "--ignore-eos" || name == "--softmax" ||
           name == "--no-train-eval";
}

Parsed parseOptions(const std::vector<std::string>& args, size_t start) {
    Parsed p;
    for (size_t i = start; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a.size() < 2 || a[0] != '-' || a[1] != '-') {
            throw std::runtime_error("unexpected argument: " + a);
        }
        if (isBooleanFlag(a)) {
            p.flags.insert(a);
            continue;
        }
        if (i + 1 >= args.size()) throw std::runtime_error("missing value for " + a);
        p.values[a] = args[++i];
    }
    return p;
}

std::string value(const Parsed& p, const std::string& name, const std::string& def) {
    const auto it = p.values.find(name);
    return it == p.values.end() ? def : it->second;
}

int intValue(const Parsed& p, const std::string& name, int def) {
    const auto it = p.values.find(name);
    if (it == p.values.end()) return def;
    size_t used = 0;
    const int v = std::stoi(it->second, &used);
    if (used != it->second.size()) throw std::runtime_error("invalid integer for " + name);
    return v;
}

uint64_t u64Value(const Parsed& p, const std::string& name, uint64_t def) {
    const auto it = p.values.find(name);
    if (it == p.values.end()) return def;
    size_t used = 0;
    const uint64_t v = std::stoull(it->second, &used);
    if (used != it->second.size()) throw std::runtime_error("invalid integer for " + name);
    return v;
}

double doubleValue(const Parsed& p, const std::string& name, double def) {
    const auto it = p.values.find(name);
    if (it == p.values.end()) return def;
    size_t used = 0;
    const double v = std::stod(it->second, &used);
    if (used != it->second.size()) throw std::runtime_error("invalid number for " + name);
    return v;
}

bool hasFlag(const Parsed& p, const std::string& name) { return p.flags.count(name) != 0; }

std::vector<int> intList(const Parsed& p, const std::string& name, const std::string& def) {
    std::vector<int> out;
    std::string text = value(p, name, def);
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        out.push_back(std::stoi(item));
    }
    return out;
}

ContextMode parseContextMode(const std::string& text) {
    if (text == "exact" || text == "bigram") return ContextMode::Exact;
    if (text == "bundle" || text == "vsa") return ContextMode::Bundle;
    if (text == "xor") return ContextMode::Xor;
    throw std::runtime_error("invalid --context-mode: " + text);
}

CodebookKind parseCodebookKind(const std::string& text) {
    if (text == "word") return CodebookKind::Word;
    if (text == "char" || text == "subword") return CodebookKind::Char;
    if (text == "semantic") return CodebookKind::Semantic;
    throw std::runtime_error("invalid --codebook: " + text);
}

const char* contextModeName(ContextMode mode) {
    switch (mode) {
        case ContextMode::Exact: return "exact";
        case ContextMode::Bundle: return "bundle";
        case ContextMode::Xor: return "xor";
    }
    return "unknown";
}

const char* codebookKindName(CodebookKind kind) {
    switch (kind) {
        case CodebookKind::Word: return "word";
        case CodebookKind::Char: return "char";
        case CodebookKind::Semantic: return "semantic";
    }
    return "word";
}

std::vector<uint16_t> parseWeights(const std::string& text) {
    std::vector<uint16_t> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        size_t used = 0;
        const int value = std::stoi(item, &used);
        if (used != item.size() || value < 1 || value > 65535) {
            throw std::runtime_error("invalid context weight: " + item);
        }
        out.push_back(static_cast<uint16_t>(value));
    }
    return out;
}

void applyRuntimeOverrides(BareModel& model, const Parsed& p) {
    const int resonance = intValue(p, "--resonance", -1);
    const double weight = doubleValue(p, "--resonance-weight", -1.0);
    if (resonance >= 1 || weight >= 0.0) {
        model.setResonance(resonance >= 1 ? resonance : model.resonanceIterations(),
                           weight >= 0.0 ? weight : model.resonanceWeight());
    }
    if (hasFlag(p, "--softmax")) model.setSoftmaxSampling(true);
    const double beta = doubleValue(p, "--beta", -1.0);
    const double prior = doubleValue(p, "--prior", -1.0);
    const int priorTop = intValue(p, "--prior-top", -1);
    const int topM = intValue(p, "--top-m", -1);
    if (beta >= 0.0 || prior >= 0.0 || priorTop >= 0 || topM >= 1) {
        model.setScoring(beta >= 0.0 ? beta : model.beta(),
                         prior >= 0.0 ? prior : model.priorScale(),
                         priorTop >= 0 ? priorTop : model.priorTop(),
                         topM >= 1 ? topM : model.topM());
    }
    const int maxCandidates = intValue(p, "--max-candidates", -1);
    if (maxCandidates >= 0 && model.fuzzyMode()) {
        model.fuzzy().setMaxCandidates(static_cast<size_t>(maxCandidates));
    }
    const int sketchTop = intValue(p, "--sketch-top", -1);
    if (sketchTop >= 0 && model.fuzzyMode()) {
        model.fuzzy().setSketchTop(sketchTop);
    }
    const int sketchScan = intValue(p, "--sketch-scan", -1);
    if (sketchScan >= 0 && model.fuzzyMode()) {
        model.fuzzy().setSketchScan(sketchScan);
    }
}

ModelOptions parseModelOptions(const Parsed& p) {
    ModelOptions o;
    o.window = intValue(p, "--window", 2);
    o.seed = u64Value(p, "--seed", 42);
    o.tableMB = intValue(p, "--table-mb", 4);
    o.shards = intValue(p, "--shards", 64);
    o.contextMode = parseContextMode(value(p, "--context-mode", "exact"));
    o.codebookKind = parseCodebookKind(value(p, "--codebook", "word"));
    o.contextWindow = intValue(p, "--context-window", o.window);
    const std::string weights = value(p, "--weights", "");
    if (!weights.empty()) o.weights = parseWeights(weights);
    const std::string memory = value(p, "--memory", "auto");
    if (memory == "auto") o.fuzzy = o.contextMode != ContextMode::Exact;
    else if (memory == "fuzzy") o.fuzzy = true;
    else if (memory == "exact") o.fuzzy = false;
    else throw std::runtime_error("invalid --memory: " + memory);
    o.lshTables = intValue(p, "--lsh-tables", 16);
    o.lshKeyBits = intValue(p, "--lsh-key-bits", 15);
    o.neighbors = intValue(p, "--neighbors", 1);
    o.radiusBits = intValue(p, "--radius", 384);
    o.topM = intValue(p, "--top-m", 32);
    o.beta = doubleValue(p, "--beta", 0.02);
    o.priorScale = doubleValue(p, "--prior", 0.01);
    o.priorTop = intValue(p, "--prior-top", 16);
    o.maxDist = intValue(p, "--max-dist", o.fuzzy ? 512 : kDecodeMaxDist);
    const int defaultCodebookTables = o.fuzzy ? kDefaultCodebookTables : kCodebookTables;
    o.codebookTables = intValue(p, "--codebook-tables", defaultCodebookTables);
    o.codebookKeyBits = intValue(p, "--codebook-key-bits", kDefaultCodebookKeyBits);
    o.charN = intValue(p, "--char-n", 3);
    if (o.codebookKind == CodebookKind::Semantic) {
        o.embeddingsPath = value(p, "--embeddings", "");
    }
    o.resonanceIterations = intValue(p, "--resonance", 1);
    o.resonanceWeight = doubleValue(p, "--resonance-weight", 0.35);
    o.softmaxSampling = hasFlag(p, "--softmax");
    return o;
}

std::string jsonEscape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream ss;
                    ss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<int>(c);
                    out += ss.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct EvalMetrics {
    size_t pairs = 0;
    size_t withCandidates = 0;
    size_t top1 = 0;
    size_t top5 = 0;
    size_t top1Tie = 0;
    size_t top5Tie = 0;
    double mrr = 0.0;
    size_t associationFound = 0;
    size_t decodeEvaluated = 0;
    size_t decodeLinkFound = 0;
    size_t decodeCorrect = 0;
};

// Ranking uses the int16 counts read from memory cells. Links are verified
// separately through UNBIND and the hash codebook. The fuzzy path ranks soft
// candidates that already include the recency-weighted resonance score.
EvalMetrics evaluate(BareModel& model, const PairSet& pairs, size_t decodeLimit) {
    EvalMetrics m;
    m.pairs = pairs.count;
    std::vector<Candidate> raw;
    std::vector<SoftCandidate> soft;
    std::vector<std::pair<uint16_t, uint32_t>> aggregated;
    HV ctx;
    for (size_t i = 0; i < pairs.count; ++i) {
        model.contextVector(pairs.context(i), ctx);
        const uint16_t target = pairs.target(i);
        if (model.fuzzyMode()) {
            model.querySoft(ctx, soft);
            size_t rank = soft.size();
            size_t allowedCount = 0;
            bool evidence = false;
            for (const SoftCandidate& c : soft) {
                if (c.target < kEos || c.target >= model.vocabSize()) continue;
                if (c.support > 0) evidence = true;
                if (c.target == target && rank == soft.size()) rank = allowedCount;
                ++allowedCount;
            }
            if (evidence) ++m.withCandidates;
            if (rank < allowedCount) {
                m.mrr += 1.0 / static_cast<double>(rank + 1);
                if (rank == 0) {
                    ++m.top1;
                    ++m.top1Tie;
                }
                if (rank < 5) {
                    ++m.top5;
                    ++m.top5Tie;
                }
            }
            if (model.exactAssociation(ctx, target)) ++m.associationFound;
        } else {
            raw.clear();
            model.query(ctx, raw);
            aggregated.clear();
            for (const Candidate& c : raw) {
                if (c.target < kEos || c.target >= model.vocabSize()) continue;
                aggregated.emplace_back(c.target, c.count);
            }
            std::sort(aggregated.begin(), aggregated.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<std::pair<uint16_t, uint32_t>> merged;
            for (const auto& entry : aggregated) {
                if (!merged.empty() && merged.back().first == entry.first) {
                    merged.back().second += entry.second;
                } else {
                    merged.push_back(entry);
                }
            }
            std::sort(merged.begin(), merged.end(), [](const auto& a, const auto& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first;
            });
            size_t rank = merged.size();
            for (size_t r = 0; r < merged.size(); ++r) {
                if (merged[r].first == target) {
                    rank = r;
                    break;
                }
            }
            if (!merged.empty()) ++m.withCandidates;
            if (rank < merged.size()) {
                m.mrr += 1.0 / static_cast<double>(rank + 1);
                if (rank == 0) ++m.top1;
                if (rank < 5) ++m.top5;
                const uint32_t targetCount = merged[rank].second;
                size_t higher = 0;
                for (const auto& entry : merged) {
                    if (entry.second > targetCount) ++higher;
                    else break;
                }
                if (higher == 0) ++m.top1Tie;
                if (higher < 5) ++m.top5Tie;
            }
            if (model.memory().lookup(ctx, target)) ++m.associationFound;
        }
        if (decodeLimit == 0 || m.decodeEvaluated < decodeLimit) {
            DecodeResult dr;
            const bool linkFound = model.decode(ctx, target, dr);
            ++m.decodeEvaluated;
            if (linkFound) ++m.decodeLinkFound;
            if (linkFound && dr.found && dr.id == static_cast<int>(target)) ++m.decodeCorrect;
        }
    }
    return m;
}

void writeEvalJson(std::ostream& os, const EvalMetrics& m, int indent) {
    const std::string pad(static_cast<size_t>(indent), ' ');
    os << std::setprecision(9);
    os << "{\n"
       << pad << "  \"pairs\": " << m.pairs << ",\n"
       << pad << "  \"with_candidates\": " << m.withCandidates << ",\n"
       << pad << "  \"coverage\": " << (m.pairs ? static_cast<double>(m.withCandidates) / m.pairs : 0.0) << ",\n"
       << pad << "  \"top1\": " << m.top1 << ",\n"
       << pad << "  \"top1_rate\": " << (m.pairs ? static_cast<double>(m.top1) / m.pairs : 0.0) << ",\n"
       << pad << "  \"top5\": " << m.top5 << ",\n"
       << pad << "  \"top5_rate\": " << (m.pairs ? static_cast<double>(m.top5) / m.pairs : 0.0) << ",\n"
       << pad << "  \"top1_on_seen\": " << (m.withCandidates ? static_cast<double>(m.top1) / m.withCandidates : 0.0) << ",\n"
       << pad << "  \"top5_on_seen\": " << (m.withCandidates ? static_cast<double>(m.top5) / m.withCandidates : 0.0) << ",\n"
       << pad << "  \"top1_tie_aware\": " << m.top1Tie << ",\n"
       << pad << "  \"top1_tie_aware_rate\": " << (m.pairs ? static_cast<double>(m.top1Tie) / m.pairs : 0.0) << ",\n"
       << pad << "  \"top5_tie_aware\": " << m.top5Tie << ",\n"
       << pad << "  \"top5_tie_aware_rate\": " << (m.pairs ? static_cast<double>(m.top5Tie) / m.pairs : 0.0) << ",\n"
       << pad << "  \"mrr\": " << (m.pairs ? m.mrr / m.pairs : 0.0) << ",\n"
       << pad << "  \"mrr_on_seen\": " << (m.withCandidates ? m.mrr / m.withCandidates : 0.0) << ",\n"
       << pad << "  \"association_found\": " << m.associationFound << ",\n"
       << pad << "  \"association_recall\": " << (m.pairs ? static_cast<double>(m.associationFound) / m.pairs : 0.0) << ",\n"
       << pad << "  \"decode_evaluated\": " << m.decodeEvaluated << ",\n"
       << pad << "  \"decode_link_found\": " << m.decodeLinkFound << ",\n"
       << pad << "  \"decode_correct\": " << m.decodeCorrect << ",\n"
       << pad << "  \"decode_recall\": " << (m.decodeEvaluated ? static_cast<double>(m.decodeCorrect) / m.decodeEvaluated : 0.0) << "\n"
       << pad << "}";
}

void printEval(const std::string& name, const EvalMetrics& m) {
    std::cout << "[eval] split=" << name << " pairs=" << m.pairs
              << " coverage=" << (m.pairs ? static_cast<double>(m.withCandidates) / m.pairs : 0.0)
              << " top1=" << (m.pairs ? static_cast<double>(m.top1) / m.pairs : 0.0)
              << " top5=" << (m.pairs ? static_cast<double>(m.top5) / m.pairs : 0.0)
              << " top1_tie=" << (m.pairs ? static_cast<double>(m.top1Tie) / m.pairs : 0.0)
              << " top5_tie=" << (m.pairs ? static_cast<double>(m.top5Tie) / m.pairs : 0.0)
              << " assoc_recall=" << (m.pairs ? static_cast<double>(m.associationFound) / m.pairs : 0.0)
              << " decode_recall=" << (m.decodeEvaluated ? static_cast<double>(m.decodeCorrect) / m.decodeEvaluated : 0.0)
              << "\n";
}

int runSelfTest(const std::string& outPath) {
    int checks = 0;
    int failures = 0;
    std::vector<std::string> failed;
    auto check = [&](bool ok, const std::string& name) {
        ++checks;
        if (!ok) {
            ++failures;
            failed.push_back(name);
        }
    };
    auto same = [](const HV& a, const HV& b) { return std::memcmp(&a, &b, sizeof(HV)) == 0; };

    HV zero;
    hv::zero(zero);
    HV ones;
    for (int i = 0; i < kWords; ++i) ones.w[i] = ~0ULL;
    check(hv::hamming(zero, zero) == 0, "hamming_zero");
    check(hv::hamming(zero, ones) == kBits, "hamming_all_ones");

    uint64_t state = 0x13579bdf2468ace0ULL;
    std::vector<HV> randomA(16);
    std::vector<HV> randomB(16);
    for (int i = 0; i < 16; ++i) {
        hv::random(randomA[static_cast<size_t>(i)], state);
        hv::random(randomB[static_cast<size_t>(i)], state);
    }
    bool bindOk = true;
    for (int i = 0; i < 16; ++i) {
        HV link, plain;
        hv::xorScalar(link, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
        hv::xorScalar(plain, link, randomA[static_cast<size_t>(i)]);
        if (!same(plain, randomB[static_cast<size_t>(i)])) bindOk = false;
    }
    check(bindOk, "bind_unbind");

    bool rotateInverse = true;
    for (int i = 0; i < 16; ++i) {
        for (int r = 0; r < kBits; ++r) {
            HV turned, back;
            hv::rotateLeft(randomA[static_cast<size_t>(i)], r, turned);
            hv::rotateLeft(turned, kBits - r, back);
            if (!same(back, randomA[static_cast<size_t>(i)])) rotateInverse = false;
        }
    }
    check(rotateInverse, "rotate_inverse_all_shifts");

    const bool haveAvx2 = hv::avx2Compiled() && hv::cpuSupportsAvx2();
    if (haveAvx2) {
        bool xorParity = true, andParity = true, orParity = true, hamParity = true, rotParity = true;
        for (int i = 0; i < 16; ++i) {
            HV xs, xa, as, aa, os, oa;
            hv::xorScalar(xs, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
            hv::xorAvx2(xa, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
            hv::andScalar(as, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
            hv::andAvx2(aa, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
            hv::orScalar(os, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
            hv::orAvx2(oa, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
            if (!same(xs, xa)) xorParity = false;
            if (!same(as, aa)) andParity = false;
            if (!same(os, oa)) orParity = false;
            if (hv::hammingScalar(randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]) !=
                hv::hammingAvx2(randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)])) {
                hamParity = false;
            }
            for (int r = 0; r < kBits; ++r) {
                HV rs, ra;
                hv::rotateLeftScalar(randomA[static_cast<size_t>(i)], r, rs);
                hv::rotateLeftAvx2(randomA[static_cast<size_t>(i)], r, ra);
                if (!same(rs, ra)) rotParity = false;
            }
        }
        check(xorParity, "avx2_xor_parity");
        check(andParity, "avx2_and_parity");
        check(orParity, "avx2_or_parity");
        check(hamParity, "avx2_hamming_parity");
        check(rotParity, "avx2_rotate_parity");
    }
    if (hv::avx512Linked() && hv::cpuSupportsAvx512()) {
        bool ham512Parity = true;
        for (int i = 0; i < 16; ++i) {
            if (hv::hammingAvx512(randomA[static_cast<size_t>(i)],
                                  randomB[static_cast<size_t>(i)]) !=
                hv::hammingScalar(randomA[static_cast<size_t>(i)],
                                  randomB[static_cast<size_t>(i)])) {
                ham512Parity = false;
            }
        }
        check(ham512Parity, "avx512_hamming_parity");
    }
    {
        const int32_t cells[5] = {1, 4, 7, 10, 15};
        uint16_t out[5] = {};
        hv::hammingBatch(randomA[0], randomA.data(), cells, 5, out);
        bool batchParity = true;
        for (int i = 0; i < 5; ++i) {
            if (out[i] != hv::hammingScalar(randomA[0],
                                            randomA[static_cast<size_t>(cells[i])])) {
                batchParity = false;
            }
        }
        check(batchParity, "hamming_batch_parity");
    }

    bool dispatchParity = true;
    for (int i = 0; i < 16; ++i) {
        HV s, d;
        hv::xorScalar(s, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
        hv::xorInto(d, randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]);
        if (!same(s, d)) dispatchParity = false;
        hv::rotateLeftScalar(randomA[static_cast<size_t>(i)], 389, s);
        hv::rotateLeft(randomA[static_cast<size_t>(i)], 389, d);
        if (!same(s, d)) dispatchParity = false;
        if (hv::hammingScalar(randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)]) !=
            hv::hamming(randomA[static_cast<size_t>(i)], randomB[static_cast<size_t>(i)])) {
            dispatchParity = false;
        }
    }
    check(dispatchParity, "dispatch_parity");

    {
        std::vector<HV> codebook(512);
        for (int i = 0; i < 512; ++i) {
            hv::makeConcept(codebook[static_cast<size_t>(i)], 0x5eedULL, static_cast<uint32_t>(i));
        }
        HashCodebook index;
        index.build(codebook, 0xC0FFEEULL, 8, 12);
        bool exact = true;
        for (int i = 0; i < 512; ++i) {
            const HashCodebook::Result r = index.search(codebook[static_cast<size_t>(i)]);
            if (r.id != i || r.dist != 0) exact = false;
        }
        check(exact, "hash_codebook_exact");
        bool noisy = true;
        for (int i = 0; i < 32; ++i) {
            HV q = codebook[static_cast<size_t>(i)];
            uint64_t s = 0xfeedULL ^ static_cast<uint64_t>(i);
            for (int f = 0; f < 10; ++f) {
                s = hv::mix64(s);
                const int pos = static_cast<int>(s & (kBits - 1));
                q.w[pos >> 6] ^= 1ULL << (pos & 63);
            }
            const HashCodebook::Result r = index.search(q);
            if (r.id != i) noisy = false;
        }
        check(noisy, "hash_codebook_noisy");
    }

    Vocabulary vocab;
    vocab.words = {"<pad>", "<bos>", "<unk>", "<eos>", "the", "cat", "sat", "on", "mat", "dog"};
    vocab.buildIndex();
    BareModel model;
    std::string error;
    const bool init = model.init(vocab, 2, 0xB0A5EULL, 1, 16, error);
    check(init, "model_init");
    if (init) {
        const uint16_t c1[2] = {4, 5};
        const uint16_t c2[2] = {5, 6};
        check(model.updatePair(c1, 6), "update_pair_1");
        check(model.updatePair(c1, 6), "update_pair_1_again");
        check(model.updatePair(c1, 7), "update_pair_1_alt");
        check(model.updatePair(c2, 7), "update_pair_2");
        HV ctx;
        model.contextVector(c1, ctx);
        uint16_t count = 0;
        check(model.memory().lookup(ctx, 6, &count) && count == 2, "count_increment");
        check(model.memory().lookup(ctx, 7, &count) && count == 1, "second_target");
        std::vector<Candidate> raw;
        model.query(ctx, raw);
        int count6 = 0, count7 = 0;
        for (const Candidate& c : raw) {
            if (c.target == 6) count6 += c.count;
            if (c.target == 7) count7 += c.count;
        }
        check(count6 == 2 && count7 == 1, "query_candidates");
        DecodeResult dr;
        const bool link = model.decode(ctx, 6, dr);
        check(link && dr.found && dr.id == 6 && dr.dist == 0, "decode_link");
        const Generation gen = model.generate(std::vector<uint16_t>{4, 5}, 1, 0.0, 1, 42, true, true);
        check(gen.steps == 1 && gen.tokens[0] == 6, "generate_greedy");
        const BareMemory::Location loc = model.memory().location(ctx);
        check(model.memory().lookupAt(loc, 6, &count) && count == 2, "lookup_at");
        check(model.memory().updateAt(loc, ctx, 8, model.codebook()[8]), "update_at");
        check(model.memory().lookupAt(loc, 8, &count) && count == 1, "lookup_at_new");
        check(model.memory().decrement(ctx, 7), "decrement");
        check(!model.memory().lookup(ctx, 7), "decrement_removed");
        check(model.memory().decrement(ctx, 6), "decrement_kept");
        check(model.memory().lookup(ctx, 6, &count) && count == 1, "count_after_decrement");
    }

    {
        Vocabulary fv;
        fv.words = {"<pad>", "<bos>", "<unk>", "<eos>", "the", "cat", "sat", "on",
                    "mat", "dog", "there", "theater"};
        fv.buildIndex();
        ModelOptions fo;
        fo.window = 4;
        fo.contextWindow = 4;
        fo.contextMode = ContextMode::Bundle;
        fo.codebookKind = CodebookKind::Word;
        fo.fuzzy = true;
        fo.tableMB = 1;
        fo.shards = 16;
        fo.seed = 0xB0A5EULL;
        fo.lshTables = 16;
        fo.lshKeyBits = 10;
        fo.neighbors = 4;
        fo.radiusBits = 400;
        fo.topM = 16;
        fo.beta = 0.02;
        fo.priorScale = 0.01;
        fo.maxDist = 512;
        fo.codebookTables = 8;
        fo.codebookKeyBits = 12;
        BareModel fm;
        std::string ferror;
        const bool finit = fm.init(fv, fo, ferror);
        check(finit, "fuzzy_init");
        if (finit) {
            const uint16_t c1[4] = {4, 5, 6, 7};
            const uint16_t c2[4] = {5, 6, 7, 8};
            check(fm.updatePair(c1, 8), "fuzzy_update_1");
            check(fm.updatePair(c1, 8), "fuzzy_update_1_again");
            check(fm.updatePair(c2, 9), "fuzzy_update_2");
            check(fm.fuzzy().size() == 2, "fuzzy_cells");
            check(fm.fuzzyInserted() == 2 && fm.fuzzyExactHits() == 1, "fuzzy_update_stats");
            HV fctx;
            fm.contextVector(c1, fctx);
            std::vector<FuzzyHit> hits;
            fm.fuzzy().query(fctx, 4, hits);
            check(!hits.empty() && hits[0].dist == 0 && hits[0].target == 8,
                  "fuzzy_exact_retrieval");
            check(fm.exactAssociation(fctx, 8), "fuzzy_exact_association");
            std::vector<SoftCandidate> soft;
            fm.querySoft(fctx, soft);
            check(!soft.empty() && soft[0].target == 8, "fuzzy_soft_top1");
            check(!soft.empty() && soft[0].support > 0, "fuzzy_soft_support");
            check(fm.updatePair(c1, 9), "fuzzy_update_alt");
            check(fm.fuzzy().size() == 3, "fuzzy_alt_cell");
            const Generation fg = fm.generate(std::vector<uint16_t>{4, 5, 6, 7}, 1, 0.0, 1,
                                              42, true, true);
            check(fg.steps == 1 && fg.tokens[0] == 8, "fuzzy_generate_greedy");

            ModelOptions co = fo;
            co.codebookKind = CodebookKind::Char;
            BareModel cm;
            std::string cerr;
            const bool cinit = cm.init(fv, co, cerr);
            check(cinit, "char_codebook_init");
            if (cinit) {
                bool exactAll = true;
                for (size_t id = 0; id < fv.words.size(); ++id) {
                    const HashCodebook::Result r =
                        cm.index().searchLinear(cm.codebook()[id]);
                    if (r.id != static_cast<int>(id)) exactAll = false;
                }
                check(exactAll, "char_codebook_self");
                check(hv::hamming(cm.codebook()[4], cm.codebook()[10]) < 480,
                      "char_codebook_shared_ngrams");
            }
        }
    }

    for (const std::string& name : failed) std::cout << "[selftest] failed=" << name << "\n";
    std::cout << "[selftest] checks=" << checks << " failed=" << failures
              << " backend=" << hv::backendName() << "\n";
    if (!outPath.empty()) {
        std::ofstream os(outPath);
        os << "{\n"
           << "  \"checks\": " << checks << ",\n"
           << "  \"failed\": " << failures << ",\n"
           << "  \"backend\": \"" << hv::backendName() << "\",\n"
           << "  \"avx2_compiled\": " << (hv::avx2Compiled() ? "true" : "false") << ",\n"
           << "  \"avx2_cpu\": " << (haveAvx2 ? "true" : "false") << ",\n"
           << "  \"failed_checks\": [";
        for (size_t i = 0; i < failed.size(); ++i) {
            if (i) os << ", ";
            os << "\"" << failed[i] << "\"";
        }
        os << "]\n}\n";
    }
    return failures == 0 ? 0 : 1;
}

int runTrain(const Parsed& p) {
    const std::string vocabPath = value(p, "--vocab", "data/bare/vocab.txt");
    const std::string pairsPath = value(p, "--pairs", "data/bare/train.txt");
    const std::string valPath = value(p, "--val", "data/bare/val.txt");
    const std::string modelPath = value(p, "--model", "results/bare/model.bare");
    const std::string jsonPath = value(p, "--json", "results/bare/train.json");
    const ModelOptions options = parseModelOptions(p);
    const int window = options.window;
    const uint64_t seed = options.seed;
    const size_t decodeLimit = static_cast<size_t>(std::max(0, intValue(p, "--decode-limit", 0)));

    const auto totalStart = Clock::now();
    const auto loadStart = Clock::now();
    Vocabulary vocab;
    if (!loadVocabulary(vocabPath, vocab)) throw std::runtime_error("cannot load vocabulary: " + vocabPath);
    PairSet train;
    if (!loadPairs(pairsPath, train)) throw std::runtime_error("cannot load pairs: " + pairsPath);
    PairSet val;
    bool haveVal = false;
    if (!valPath.empty()) {
        if (!loadPairs(valPath, val)) throw std::runtime_error("cannot load validation pairs: " + valPath);
        haveVal = true;
    }
    const double loadSeconds = secondsSince(loadStart);
    if (train.window != window || (haveVal && val.window != window)) {
        throw std::runtime_error("pair window does not match --window");
    }

    BareModel model;
    std::string error;
    const auto buildStart = Clock::now();
    if (!model.init(vocab, options, error)) {
        throw std::runtime_error("model init failed: " + error);
    }
    const double buildSeconds = secondsSince(buildStart);

    const auto trainStart = Clock::now();
    size_t stored = 0;
    size_t attempted = 0;
    for (size_t i = 0; i < train.count; ++i) {
        ++attempted;
        if (model.updatePair(train.context(i), train.target(i))) ++stored;
    }
    const double trainSeconds = secondsSince(trainStart);
    const double updatesPerSec = trainSeconds > 0.0 ? static_cast<double>(stored) / trainSeconds : 0.0;

    EvalMetrics trainMetrics;
    if (!hasFlag(p, "--no-train-eval")) trainMetrics = evaluate(model, train, decodeLimit);
    EvalMetrics valMetrics;
    if (haveVal) valMetrics = evaluate(model, val, decodeLimit);

    const auto saveStart = Clock::now();
    if (!model.save(modelPath, error)) throw std::runtime_error("model save failed: " + error);
    const double saveSeconds = secondsSince(saveStart);
    const double totalSeconds = secondsSince(totalStart);

    const size_t usedCells = model.fuzzyMode() ? model.fuzzy().size()
                                               : model.memory().usedCells();
    const size_t capacityCells = model.fuzzyMode() ? model.fuzzy().capacity()
                                                   : model.memory().capacityCells();
    const size_t memoryBytes = model.fuzzyMode() ? model.fuzzy().memoryBytes()
                                                 : model.memory().memoryBytes();
    std::cout << "[bare] train pairs=" << train.count << " stored=" << stored
              << " attempted=" << attempted
              << " train_sec=" << trainSeconds << " updates_per_sec=" << updatesPerSec
              << " build_sec=" << buildSeconds
              << " save_sec=" << saveSeconds
              << " context=" << contextModeName(model.contextMode())
              << " codebook=" << codebookKindName(model.codebookKind())
              << " memory=" << (model.fuzzyMode() ? "fuzzy" : "exact")
              << " cells=" << usedCells
              << " capacity_cells=" << capacityCells
              << " memory_bytes=" << memoryBytes
              << " fuzzy_inserted=" << model.fuzzyInserted()
              << " fuzzy_reinforced=" << model.fuzzyReinforced()
              << " fuzzy_exact_hits=" << model.fuzzyExactHits() << "\n";
    printEval("train", trainMetrics);
    if (haveVal) printEval("val", valMetrics);

    if (!jsonPath.empty()) {
        std::ofstream os(jsonPath);
        if (!os) throw std::runtime_error("cannot open JSON for writing: " + jsonPath);
        os << std::setprecision(9);
        os << "{\n"
           << "  \"kind\": \"bare-train\",\n"
           << "  \"backend\": \"" << hv::backendName() << "\",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"window\": " << window << ",\n"
           << "  \"vocab_size\": " << model.vocabSize() << ",\n"
           << "  \"context_mode\": \"" << contextModeName(model.contextMode()) << "\",\n"
           << "  \"codebook\": \"" << codebookKindName(model.codebookKind()) << "\",\n"
           << "  \"resonance_iterations\": " << model.resonanceIterations() << ",\n"
           << "  \"resonance_weight\": " << model.resonanceWeight() << ",\n"
           << "  \"softmax_sampling\": " << (model.softmaxSampling() ? "true" : "false") << ",\n"
           << "  \"context_window\": " << model.contextWindow() << ",\n"
           << "  \"memory\": \"" << (model.fuzzyMode() ? "fuzzy" : "exact") << "\",\n"
           << "  \"table_mb_requested\": " << options.tableMB << ",\n"
           << "  \"table_bytes\": " << memoryBytes << ",\n"
           << "  \"bucket_bytes\": " << model.memory().bucketBytes() << ",\n"
           << "  \"slots_per_bucket\": " << BareMemory::kSlots << ",\n"
           << "  \"shards\": " << options.shards << ",\n"
           << "  \"capacity_cells\": " << capacityCells << ",\n"
           << "  \"used_cells\": " << usedCells << ",\n"
           << "  \"load\": " << (capacityCells
                                   ? static_cast<double>(usedCells) / capacityCells
                                   : 0.0) << ",\n"
           << "  \"pairs\": " << train.count << ",\n"
           << "  \"updates_attempted\": " << attempted << ",\n"
           << "  \"updates_stored\": " << stored << ",\n"
           << "  \"load_seconds\": " << loadSeconds << ",\n"
           << "  \"build_seconds\": " << buildSeconds << ",\n"
           << "  \"train_seconds\": " << trainSeconds << ",\n"
           << "  \"updates_per_sec\": " << updatesPerSec << ",\n"
           << "  \"save_seconds\": " << saveSeconds << ",\n"
           << "  \"total_seconds\": " << totalSeconds << ",\n"
           << "  \"fuzzy_inserted\": " << model.fuzzyInserted() << ",\n"
           << "  \"fuzzy_reinforced\": " << model.fuzzyReinforced() << ",\n"
           << "  \"fuzzy_exact_hits\": " << model.fuzzyExactHits() << ",\n"
           << "  \"lsh_tables\": " << model.lshTables() << ",\n"
           << "  \"lsh_key_bits\": " << model.lshKeyBits() << ",\n"
           << "  \"neighbors\": " << model.neighbors() << ",\n"
           << "  \"radius_bits\": " << model.radiusBits() << ",\n"
           << "  \"beta\": " << model.beta() << ",\n"
           << "  \"prior_scale\": " << model.priorScale() << ",\n"
           << "  \"top_m\": " << model.topM() << ",\n"
           << "  \"codebook_tables\": " << model.codebookTables() << ",\n"
           << "  \"codebook_key_bits\": " << model.codebookKeyBits() << ",\n"
           << "  \"char_n\": " << model.charN() << ",\n"
           << "  \"context_weights\": [";
        const std::vector<uint16_t>& weights = model.contextWeights();
        for (size_t i = 0; i < weights.size(); ++i) {
            if (i) os << ", ";
            os << weights[i];
        }
        os << "],\n"
           << "  \"model_path\": \"" << jsonEscape(modelPath) << "\",\n"
           << "  \"train_eval\": ";
        writeEvalJson(os, trainMetrics, 2);
        os << ",\n  \"val_eval\": ";
        if (haveVal) writeEvalJson(os, valMetrics, 2);
        else os << "null";
        os << ",\n  \"reference_chat_training\": {\n"
           << "    \"train_seconds\": 1450.7,\n"
           << "    \"epochs\": 14,\n"
           << "    \"training_tokens_presentations\": 13483344,\n"
           << "    \"parameters\": 7699969,\n"
           << "    \"note\": \"GPU RTX 3050 run from the previous chat stage; 10k next-token pairs once are not a like-for-like replacement\"\n"
           << "  }\n}\n";
    }
    return stored == attempted ? 0 : 1;
}

int runEval(const Parsed& p) {
    const std::string modelPath = value(p, "--model", "results/bare/model.bare");
    const std::string pairsPath = value(p, "--pairs", "data/bare/val.txt");
    const std::string jsonPath = value(p, "--json", "results/bare/eval.json");
    const size_t decodeLimit = static_cast<size_t>(std::max(0, intValue(p, "--decode-limit", 0)));
    BareModel model;
    std::string error;
    if (!model.load(modelPath, error)) throw std::runtime_error("model load failed: " + error);
    applyRuntimeOverrides(model, p);
    PairSet pairs;
    if (!loadPairs(pairsPath, pairs)) throw std::runtime_error("cannot load pairs: " + pairsPath);
    if (pairs.window != model.window()) throw std::runtime_error("pair window does not match model");
    const EvalMetrics metrics = evaluate(model, pairs, decodeLimit);
    printEval("pairs", metrics);
    if (!jsonPath.empty()) {
        std::ofstream os(jsonPath);
        if (!os) throw std::runtime_error("cannot open JSON for writing: " + jsonPath);
        os << "{\n  \"kind\": \"bare-eval\",\n  \"backend\": \"" << hv::backendName() << "\",\n"
           << "  \"context_mode\": \"" << contextModeName(model.contextMode()) << "\",\n"
           << "  \"codebook\": \"" << codebookKindName(model.codebookKind()) << "\",\n"
           << "  \"resonance_iterations\": " << model.resonanceIterations() << ",\n"
           << "  \"resonance_weight\": " << model.resonanceWeight() << ",\n"
           << "  \"softmax_sampling\": " << (model.softmaxSampling() ? "true" : "false") << ",\n"
           << "  \"memory\": \"" << (model.fuzzyMode() ? "fuzzy" : "exact") << "\",\n"
           << "  \"model_path\": \"" << jsonEscape(modelPath) << "\",\n"
           << "  \"pairs_path\": \"" << jsonEscape(pairsPath) << "\",\n"
           << "  \"window\": " << model.window() << ",\n"
           << "  \"vocab_size\": " << model.vocabSize() << ",\n"
           << "  \"metrics\": ";
        writeEvalJson(os, metrics, 2);
        os << "\n}\n";
    }
    return 0;
}

int runGenerate(const Parsed& p) {
    const std::string modelPath = value(p, "--model", "results/bare/model.bare");
    const std::string prompt = value(p, "--prompt", "the little girl");
    const std::string jsonPath = value(p, "--json", "");
    const int maxTokens = std::max(1, intValue(p, "--tokens", 40));
    const double temperature = doubleValue(p, "--temperature", 0.8);
    const int topK = std::max(1, intValue(p, "--top-k", 5));
    const uint64_t seed = u64Value(p, "--seed", 42);
    const bool ignoreEos = hasFlag(p, "--ignore-eos");
    const bool verify = !hasFlag(p, "--no-verify");

    BareModel model;
    std::string error;
    if (!model.load(modelPath, error)) throw std::runtime_error("model load failed: " + error);
    applyRuntimeOverrides(model, p);
    const std::vector<uint16_t> promptIds = promptToIds(model.vocab(), prompt);
    const auto t0 = Clock::now();
    const Generation gen = model.generate(promptIds, maxTokens, temperature, topK, seed, ignoreEos, verify);
    const double seconds = secondsSince(t0);
    const std::string text = idsToText(model.vocab(), gen.tokens);
    const double tokPerSec = seconds > 0.0 ? static_cast<double>(gen.steps) / seconds : 0.0;
    std::cout << "[generate] tokens=" << gen.steps << " hit_eos=" << (gen.hitEos ? "true" : "false")
              << " sec=" << seconds << " tok_per_sec=" << tokPerSec
              << " ms_per_token=" << (gen.steps ? seconds * 1e3 / gen.steps : 0.0) << "\n";
    std::cout << "[generate] prompt=" << prompt << "\n";
    std::cout << "[generate] text=" << text << "\n";
    if (!jsonPath.empty()) {
        std::ofstream os(jsonPath);
        if (!os) throw std::runtime_error("cannot open JSON for writing: " + jsonPath);
        os << std::setprecision(9);
        os << "{\n"
           << "  \"kind\": \"bare-generate\",\n"
           << "  \"backend\": \"" << hv::backendName() << "\",\n"
           << "  \"context_mode\": \"" << contextModeName(model.contextMode()) << "\",\n"
           << "  \"codebook\": \"" << codebookKindName(model.codebookKind()) << "\",\n"
           << "  \"resonance_iterations\": " << model.resonanceIterations() << ",\n"
           << "  \"resonance_weight\": " << model.resonanceWeight() << ",\n"
           << "  \"softmax_sampling\": " << (model.softmaxSampling() ? "true" : "false") << ",\n"
           << "  \"memory\": \"" << (model.fuzzyMode() ? "fuzzy" : "exact") << "\",\n"
           << "  \"model_path\": \"" << jsonEscape(modelPath) << "\",\n"
           << "  \"prompt\": \"" << jsonEscape(prompt) << "\",\n"
           << "  \"prompt_tokens\": " << promptIds.size() << ",\n"
           << "  \"tokens\": " << gen.steps << ",\n"
           << "  \"hit_eos\": " << (gen.hitEos ? "true" : "false") << ",\n"
           << "  \"seconds\": " << seconds << ",\n"
           << "  \"tok_per_sec\": " << tokPerSec << ",\n"
           << "  \"ms_per_token\": " << (gen.steps ? seconds * 1e3 / gen.steps : 0.0) << ",\n"
           << "  \"temperature\": " << temperature << ",\n"
           << "  \"top_k\": " << topK << ",\n"
           << "  \"seed\": " << seed << ",\n"
           << "  \"verify_links\": " << (verify ? "true" : "false") << ",\n"
           << "  \"ignore_eos\": " << (ignoreEos ? "true" : "false") << ",\n"
           << "  \"text\": \"" << jsonEscape(text) << "\"\n"
           << "}\n";
    }
    return 0;
}

int runProbe(const Parsed& p) {
    const std::string modelPath = value(p, "--model", "results/bare/model.bare");
    const std::vector<int> ids = intList(p, "--ids", "");
    BareModel model;
    std::string error;
    if (!model.load(modelPath, error)) throw std::runtime_error("model load failed: " + error);
    applyRuntimeOverrides(model, p);
    if (ids.size() != static_cast<size_t>(model.window())) {
        throw std::runtime_error("--ids must contain model.window() ids");
    }
    std::vector<uint16_t> tokens;
    for (int id : ids) tokens.push_back(static_cast<uint16_t>(id));
    HV ctx;
    model.contextVector(tokens.data(), ctx);
    if (model.fuzzyMode()) {
        std::vector<SoftCandidate> soft;
        model.querySoft(ctx, soft);
        const size_t shown = std::min<size_t>(soft.size(), 12);
        std::cout << "[probe] hash=" << hv::hash(ctx)
                  << " context=" << contextModeName(model.contextMode())
                  << " codebook=" << codebookKindName(model.codebookKind())
                  << " cells=" << model.fuzzy().size()
                  << " lsh_candidates=" << model.fuzzy().usedQueryCandidates()
                  << " soft_candidates=" << soft.size() << "\n";
        for (size_t i = 0; i < shown; ++i) {
            const SoftCandidate& c = soft[i];
            std::string word = c.target < model.vocabSize() ? model.vocab().words[c.target] : "?";
            std::cout << "[probe] target=" << c.target << " word=" << word
                      << " score=" << c.score << " support=" << c.support
                      << " nearest=" << c.nearestDist << "\n";
        }
        return 0;
    }
    std::vector<Candidate> raw;
    model.query(ctx, raw);
    std::sort(raw.begin(), raw.end(), [](const Candidate& a, const Candidate& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.target < b.target;
    });
    std::cout << "[probe] hash=" << hv::hash(ctx) << " candidates=" << raw.size() << "\n";
    for (const Candidate& c : raw) {
        std::string word = c.target < model.vocabSize() ? model.vocab().words[c.target] : "?";
        std::cout << "[probe] target=" << c.target << " word=" << word << " count=" << c.count << "\n";
    }
    return 0;
}

int runBenchGen(const Parsed& p) {
    const std::string modelPath = value(p, "--model", "results/bare/model.bare");
    const std::string prompt = value(p, "--prompt", "the little girl");
    const std::string jsonPath = value(p, "--json", "results/bare/bench-gen.json");
    const int maxTokens = std::max(1, intValue(p, "--tokens", 200));
    const int repeats = std::max(1, intValue(p, "--repeats", 3));
    const double temperature = doubleValue(p, "--temperature", 0.8);
    const int topK = std::max(1, intValue(p, "--top-k", 5));
    const uint64_t seed = u64Value(p, "--seed", 42);
    const bool verify = !hasFlag(p, "--no-verify");

    BareModel model;
    std::string error;
    if (!model.load(modelPath, error)) throw std::runtime_error("model load failed: " + error);
    applyRuntimeOverrides(model, p);
    const std::vector<uint16_t> promptIds = promptToIds(model.vocab(), prompt);
    (void)model.generate(promptIds, 16, temperature, topK, seed, true, verify);
    const auto t0 = Clock::now();
    uint64_t totalSteps = 0;
    std::string sample;
    for (int r = 0; r < repeats; ++r) {
        const Generation gen = model.generate(promptIds, maxTokens, temperature, topK,
                                              seed + static_cast<uint64_t>(r), true, verify);
        totalSteps += static_cast<uint64_t>(gen.steps);
        if (r == 0) sample = idsToText(model.vocab(), gen.tokens);
    }
    const double seconds = secondsSince(t0);
    const double tokPerSec = seconds > 0.0 ? static_cast<double>(totalSteps) / seconds : 0.0;
    std::cout << "[gen-bench] repeats=" << repeats << " tokens_per_repeat=" << maxTokens
              << " total_tokens=" << totalSteps << " sec=" << seconds
              << " tok_per_sec=" << tokPerSec
              << " ms_per_token=" << (totalSteps ? seconds * 1e3 / totalSteps : 0.0) << "\n";
    if (!jsonPath.empty()) {
        std::ofstream os(jsonPath);
        if (!os) throw std::runtime_error("cannot open JSON for writing: " + jsonPath);
        os << std::setprecision(9);
        os << "{\n"
           << "  \"kind\": \"bare-bench-gen\",\n"
           << "  \"backend\": \"" << hv::backendName() << "\",\n"
           << "  \"context_mode\": \"" << contextModeName(model.contextMode()) << "\",\n"
           << "  \"codebook\": \"" << codebookKindName(model.codebookKind()) << "\",\n"
           << "  \"resonance_iterations\": " << model.resonanceIterations() << ",\n"
           << "  \"resonance_weight\": " << model.resonanceWeight() << ",\n"
           << "  \"softmax_sampling\": " << (model.softmaxSampling() ? "true" : "false") << ",\n"
           << "  \"memory\": \"" << (model.fuzzyMode() ? "fuzzy" : "exact") << "\",\n"
           << "  \"model_path\": \"" << jsonEscape(modelPath) << "\",\n"
           << "  \"prompt\": \"" << jsonEscape(prompt) << "\",\n"
           << "  \"repeats\": " << repeats << ",\n"
           << "  \"tokens_per_repeat\": " << maxTokens << ",\n"
           << "  \"total_tokens\": " << totalSteps << ",\n"
           << "  \"seconds\": " << seconds << ",\n"
           << "  \"tok_per_sec\": " << tokPerSec << ",\n"
           << "  \"ms_per_token\": " << (totalSteps ? seconds * 1e3 / totalSteps : 0.0) << ",\n"
           << "  \"temperature\": " << temperature << ",\n"
           << "  \"top_k\": " << topK << ",\n"
           << "  \"verify_links\": " << (verify ? "true" : "false") << ",\n"
           << "  \"sample\": \"" << jsonEscape(sample) << "\"\n"
           << "}\n";
    }
    return 0;
}

void printUsage() {
    std::cout
        << "BARE prototype: binary hypervectors, sharded Hebbian memory, hash codebook.\n"
        << "\n"
        << "Commands:\n"
        << "  selftest   [--out FILE]\n"
        << "  ops        [--out FILE] [--repeats N]\n"
        << "  memory     [--out FILE] [--table-mbs 4,12,64] [--shards 64] [--repeats N]\n"
        << "  threads    [--out FILE] [--threads 1,2,4,6,12] [--table-mb 4] [--shards 64]\n"
        << "             [--updates N] [--repeats 3]\n"
        << "  codebook   [--model FILE] [--out FILE] [--queries 256]\n"
        << "             [--tables N] [--key-bits N]\n"
        << "  fuzzy-latency [--model FILE] [--pairs FILE] [--out FILE] [--queries N] [--repeats N]\n"
        << "  train      [--vocab FILE] [--pairs FILE] [--val FILE] [--model FILE] [--json FILE]\n"
        << "             [--window 2] [--table-mb 4] [--shards 64] [--seed 42] [--decode-limit N]\n"
        << "  eval       [--model FILE] [--pairs FILE] [--json FILE] [--decode-limit N]\n"
        << "  generate   [--model FILE] [--prompt TEXT] [--tokens 40] [--temperature 0.8] [--top-k 5]\n"
        << "             [--seed 42] [--ignore-eos] [--no-verify] [--json FILE]\n"
        << "  probe      --model FILE --ids A,B\n"
        << "  bench-gen  [--model FILE] [--prompt TEXT] [--tokens 200] [--repeats 3]\n"
        << "             [--temperature 0.8] [--top-k 5] [--no-verify] [--json FILE]\n"
        << "\n"
        << "Model options (train; selected flags also override eval/generate):\n"
        << "  --context-mode exact|bundle|xor   default exact (bundle = recency-weighted majority)\n"
        << "  --context-window K                tokens in the fuzzy context, default = --window\n"
        << "  --weights w0,w1,...               oldest-first weights for bundle, default [1,...,2,4]\n"
        << "  --codebook word|char|semantic     token vectors; char = character n-gram bundle\n"
        << "  --char-n N                        character n-gram order, default 3\n"
        << "  --embeddings FILE                 semantic .hv codebook (--codebook semantic)\n"
        << "  --resonance N                     cleanup/unbind iterations, 1 = single query, max 8\n"
        << "  --resonance-weight X              resonance score weight, default 0.35\n"
        << "  --softmax                         sample top-k with softmax over Hamming scores\n"
        << "  --max-candidates N                cap LSH cells scanned per query, 0 = all\n"
        << "  --sketch-top N                    keep N nearest 64-bit sketches per LSH table\n"
        << "  --sketch-scan N                   scan at most N entries per LSH bucket (0 = all)\n"
        << "  --memory auto|exact|fuzzy         auto selects fuzzy when context-mode != exact\n"
        << "  --neighbors N                     sparse updates per pair, default 1 (exact cell only)\n"
        << "  --radius BITS                     maximum partner distance for sparse updates, default 384\n"
        << "  --top-m N                         soft candidates read from the LSH index, default 32\n"
        << "  --beta X                          distance decay exp(-X*dist), default 0.02\n"
        << "  --prior X                         unigram prior scale in soft scores, default 0.01\n"
        << "  --prior-top N                     unigram fallback candidates scored, default 16\n"
        << "  --max-dist BITS                   resonance acceptance threshold for generation\n"
        << "  --lsh-tables N --lsh-key-bits N   context LSH index geometry, default 16 and 15\n"
        << "  --codebook-tables N --codebook-key-bits N   codebook LSH index, default 32 and 12\n"
        << "\n"
        << "Global: --scalar forces the scalar hypervector kernels.\n";
}

}   // namespace
}   // namespace bare

int main(int argc, char** argv) {
    using namespace bare;
    try {
        std::vector<std::string> args;
        bool forceScalar = false;
        for (int i = 0; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--scalar") forceScalar = true;
            else args.push_back(a);
        }
        hv::forceScalar(forceScalar);
        if (args.size() < 2 || args[1] == "help" || args[1] == "--help" || args[1] == "-h") {
            printUsage();
            return 0;
        }
        const std::string command = args[1];
        const Parsed p = parseOptions(args, 2);
        if (command == "selftest") return runSelfTest(value(p, "--out", ""));
        if (command == "ops") return runOpsBench(value(p, "--out", "results/bare/ops.json"),
                                                std::max(1, intValue(p, "--repeats", 5)));
        if (command == "memory") {
            return runMemoryBench(value(p, "--out", "results/bare/memory.json"),
                                  intList(p, "--table-mbs", "4,12,64"),
                                  intValue(p, "--shards", 64),
                                  std::max(1, intValue(p, "--repeats", 5)));
        }
        if (command == "threads") {
            return runThreadsBench(value(p, "--out", "results/bare/threads.json"),
                                   intList(p, "--threads", "1,2,4,6,12"),
                                   intValue(p, "--table-mb", 4),
                                   intValue(p, "--shards", 64),
                                   u64Value(p, "--updates", 1000000),
                                   std::max(1, intValue(p, "--repeats", 3)));
        }
        if (command == "codebook") {
            return runCodebookBench(value(p, "--model", "results/bare/model.bare"),
                                    value(p, "--out", "results/bare/codebook.json"),
                                    std::max(1, intValue(p, "--queries", 256)),
                                    intValue(p, "--tables", 0),
                                    intValue(p, "--key-bits", 0));
        }
        if (command == "fuzzy-latency") {
            return runFuzzyLatency(value(p, "--model", "results/bare/fuzzy-model.bare"),
                                   value(p, "--pairs", "data/bare_k8/val.txt"),
                                   value(p, "--out", ""),
                                   std::max(1, intValue(p, "--queries", 1000)),
                                   std::max(1, intValue(p, "--repeats", 7)));
        }
        if (command == "train") return runTrain(p);
        if (command == "eval") return runEval(p);
        if (command == "generate") return runGenerate(p);
        if (command == "probe") return runProbe(p);
        if (command == "bench-gen") return runBenchGen(p);
        throw std::runtime_error("unknown command: " + command);
    } catch (const std::exception& e) {
        std::cout << "[bare] error=" << e.what() << "\n";
        return 2;
    }
}
