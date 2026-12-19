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
    return name == "--no-verify" || name == "--ignore-eos";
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
// separately through UNBIND and the hash codebook.
EvalMetrics evaluate(BareModel& model, const PairSet& pairs, size_t decodeLimit) {
    EvalMetrics m;
    m.pairs = pairs.count;
    std::vector<Candidate> raw;
    std::vector<std::pair<uint16_t, uint32_t>> aggregated;
    HV ctx;
    for (size_t i = 0; i < pairs.count; ++i) {
        model.contextVector(pairs.context(i), ctx);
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
        const uint16_t target = pairs.target(i);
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
    const int window = intValue(p, "--window", 2);
    const int tableMB = intValue(p, "--table-mb", 4);
    const int shards = intValue(p, "--shards", 64);
    const uint64_t seed = u64Value(p, "--seed", 42);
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
    if (!model.init(vocab, window, seed, tableMB, shards, error)) {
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

    EvalMetrics trainMetrics = evaluate(model, train, decodeLimit);
    EvalMetrics valMetrics;
    if (haveVal) valMetrics = evaluate(model, val, decodeLimit);

    const auto saveStart = Clock::now();
    if (!model.save(modelPath, error)) throw std::runtime_error("model save failed: " + error);
    const double saveSeconds = secondsSince(saveStart);
    const double totalSeconds = secondsSince(totalStart);

    std::cout << "[bare] train pairs=" << train.count << " stored=" << stored
              << " attempted=" << attempted
              << " train_sec=" << trainSeconds << " updates_per_sec=" << updatesPerSec
              << " build_sec=" << buildSeconds
              << " save_sec=" << saveSeconds
              << " used_cells=" << model.memory().usedCells()
              << " capacity_cells=" << model.memory().capacityCells()
              << " table_bytes=" << model.memory().memoryBytes() << "\n";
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
           << "  \"table_mb_requested\": " << tableMB << ",\n"
           << "  \"table_bytes\": " << model.memory().memoryBytes() << ",\n"
           << "  \"bucket_bytes\": " << model.memory().bucketBytes() << ",\n"
           << "  \"slots_per_bucket\": " << BareMemory::kSlots << ",\n"
           << "  \"shards\": " << shards << ",\n"
           << "  \"capacity_cells\": " << model.memory().capacityCells() << ",\n"
           << "  \"used_cells\": " << model.memory().usedCells() << ",\n"
           << "  \"load\": " << (model.memory().capacityCells()
                                   ? static_cast<double>(model.memory().usedCells()) / model.memory().capacityCells()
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
    PairSet pairs;
    if (!loadPairs(pairsPath, pairs)) throw std::runtime_error("cannot load pairs: " + pairsPath);
    if (pairs.window != model.window()) throw std::runtime_error("pair window does not match model");
    const EvalMetrics metrics = evaluate(model, pairs, decodeLimit);
    printEval("pairs", metrics);
    if (!jsonPath.empty()) {
        std::ofstream os(jsonPath);
        if (!os) throw std::runtime_error("cannot open JSON for writing: " + jsonPath);
        os << "{\n  \"kind\": \"bare-eval\",\n  \"backend\": \"" << hv::backendName() << "\",\n"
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
    if (ids.size() != static_cast<size_t>(model.window())) {
        throw std::runtime_error("--ids must contain model.window() ids");
    }
    std::vector<uint16_t> tokens;
    for (int id : ids) tokens.push_back(static_cast<uint16_t>(id));
    HV ctx;
    model.contextVector(tokens.data(), ctx);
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
        << "  train      [--vocab FILE] [--pairs FILE] [--val FILE] [--model FILE] [--json FILE]\n"
        << "             [--window 2] [--table-mb 4] [--shards 64] [--seed 42] [--decode-limit N]\n"
        << "  eval       [--model FILE] [--pairs FILE] [--json FILE] [--decode-limit N]\n"
        << "  generate   [--model FILE] [--prompt TEXT] [--tokens 40] [--temperature 0.8] [--top-k 5]\n"
        << "             [--seed 42] [--ignore-eos] [--no-verify] [--json FILE]\n"
        << "  probe      --model FILE --ids A,B\n"
        << "  bench-gen  [--model FILE] [--prompt TEXT] [--tokens 200] [--repeats 3]\n"
        << "             [--temperature 0.8] [--top-k 5] [--no-verify] [--json FILE]\n"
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
                                    std::max(1, intValue(p, "--queries", 256)));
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
