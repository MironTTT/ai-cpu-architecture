#include "bench.h"

#include "hv.h"
#include "memory.h"
#include "model.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
#  include <immintrin.h>
#endif

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

namespace bare {
namespace {

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

template <typename Fn>
double measureMedianSeconds(int repeats, Fn&& fn) {
    fn();
    std::vector<double> times;
    times.reserve(static_cast<size_t>(repeats));
    for (int r = 0; r < repeats; ++r) {
        const auto t0 = Clock::now();
        fn();
        times.push_back(secondsSince(t0));
    }
    return median(std::move(times));
}

std::string jsonEscapePath(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char c : text) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

void spinPause() noexcept {
#if defined(_MSC_VER) || defined(__i386__) || defined(__x86_64__)
    _mm_pause();
#endif
}

void pinCurrentThread(int logicalCpu) noexcept {
#if defined(_WIN32)
    const DWORD cpus = static_cast<DWORD>(std::thread::hardware_concurrency());
    if (cpus == 0 || logicalCpu < 0) return;
    const DWORD cpu = static_cast<DWORD>((static_cast<DWORD>(logicalCpu) + 1u) % cpus);
    SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << cpu);
#else
    (void)logicalCpu;
#endif
}

struct Stat {
    double ns_per_op = 0.0;
    double ops_per_sec = 0.0;
    double gbits_per_sec = 0.0;
};

Stat makeStat(double seconds, double operations) {
    Stat s;
    if (seconds > 0.0 && operations > 0.0) {
        s.ns_per_op = seconds * 1e9 / operations;
        s.ops_per_sec = operations / seconds;
        s.gbits_per_sec = s.ops_per_sec * static_cast<double>(kBits) / 1e9;
    }
    return s;
}

using BinOp = void (*)(HV&, const HV&, const HV&) noexcept;
using HamOp = int (*)(const HV&, const HV&) noexcept;
using RotOp = void (*)(const HV&, int, HV&) noexcept;

constexpr int kBuf = 32;
constexpr uint64_t kThroughputOps = 2'000'000;
constexpr uint64_t kLatencyOps = 2'000'000;

double benchBinThroughput(BinOp op, const std::array<HV, kBuf>& a,
                          const std::array<HV, kBuf>& b, std::array<HV, kBuf>& c,
                          int repeats) {
    const double sec = measureMedianSeconds(repeats, [&]() {
        for (uint64_t i = 0; i < kThroughputOps; ++i) {
            const int k = static_cast<int>(i & (kBuf - 1));
            op(c[static_cast<size_t>(k)], a[static_cast<size_t>(k)], b[static_cast<size_t>(k)]);
        }
        uint64_t acc = 0;
        for (const HV& v : c) acc ^= v.w[0];
        volatile uint64_t keep = acc;
        (void)keep;
    });
    return sec;
}

double benchBinLatency(BinOp op, const std::array<HV, kBuf>& b, int repeats) {
    const double sec = measureMedianSeconds(repeats, [&]() {
        HV x = b[0];
        for (uint64_t i = 0; i < kLatencyOps; ++i) {
            op(x, x, b[static_cast<size_t>(i & (kBuf - 1))]);
        }
        volatile uint64_t keep = x.w[0];
        (void)keep;
    });
    return sec;
}

double benchHamThroughput(HamOp op, const std::array<HV, kBuf>& a,
                          const std::array<HV, kBuf>& b, int repeats) {
    const double sec = measureMedianSeconds(repeats, [&]() {
        uint64_t acc = 0;
        for (uint64_t i = 0; i < kThroughputOps; ++i) {
            const int k = static_cast<int>(i & (kBuf - 1));
            acc += static_cast<uint64_t>(op(a[static_cast<size_t>(k)], b[static_cast<size_t>(k)]));
        }
        volatile uint64_t keep = acc;
        (void)keep;
    });
    return sec;
}

double benchRotThroughput(RotOp op, const std::array<HV, kBuf>& a,
                          std::array<HV, kBuf>& c, int repeats) {
    const double sec = measureMedianSeconds(repeats, [&]() {
        for (uint64_t i = 0; i < kThroughputOps; ++i) {
            const int k = static_cast<int>(i & (kBuf - 1));
            op(a[static_cast<size_t>(k)], static_cast<int>((i * 389 + 17) & (kBits - 1)),
               c[static_cast<size_t>(k)]);
        }
        volatile uint64_t keep = c[0].w[0];
        (void)keep;
    });
    return sec;
}

double benchRotLatency(RotOp op, const std::array<HV, kBuf>& a, int repeats) {
    const double sec = measureMedianSeconds(repeats, [&]() {
        HV x = a[0];
        HV y;
        const uint64_t pairs = kLatencyOps / 2;
        for (uint64_t i = 0; i < pairs; ++i) {
            const int shift = static_cast<int>((i * 389 + 17) & (kBits - 1));
            op(x, shift, y);
            op(y, shift, x);
        }
        volatile uint64_t keep = x.w[0];
        (void)keep;
    });
    return sec;
}

struct BackendOps {
    const char* name = "";
    Stat throughputXor, throughputAnd, throughputOr, throughputHam, throughputRot;
    Stat latencyXor, latencyAnd, latencyOr, latencyRot;
};

BackendOps measureBackend(const char* name, BinOp x, BinOp a, BinOp o, HamOp h, RotOp r,
                          int repeats) {
    std::array<HV, kBuf> va, vb, vc;
    uint64_t state = 0x1234abcd9876fedcULL;
    for (int i = 0; i < kBuf; ++i) {
        hv::random(va[static_cast<size_t>(i)], state);
        hv::random(vb[static_cast<size_t>(i)], state);
        hv::random(vc[static_cast<size_t>(i)], state);
    }
    BackendOps out;
    out.name = name;
    out.throughputXor = makeStat(benchBinThroughput(x, va, vb, vc, repeats), kThroughputOps);
    out.throughputAnd = makeStat(benchBinThroughput(a, va, vb, vc, repeats), kThroughputOps);
    out.throughputOr = makeStat(benchBinThroughput(o, va, vb, vc, repeats), kThroughputOps);
    out.throughputHam = makeStat(benchHamThroughput(h, va, vb, repeats), kThroughputOps);
    out.throughputRot = makeStat(benchRotThroughput(r, va, vc, repeats), kThroughputOps);
    out.latencyXor = makeStat(benchBinLatency(x, vb, repeats), kLatencyOps);
    out.latencyAnd = makeStat(benchBinLatency(a, vb, repeats), kLatencyOps);
    out.latencyOr = makeStat(benchBinLatency(o, vb, repeats), kLatencyOps);
    out.latencyRot = makeStat(benchRotLatency(r, va, repeats), kLatencyOps);
    return out;
}

void writeStatJson(std::ostream& os, const Stat& s) {
    os << "{\"ns_per_op\": " << s.ns_per_op
       << ", \"ops_per_sec\": " << s.ops_per_sec
       << ", \"gbits_per_sec\": " << s.gbits_per_sec << "}";
}

void writeBackendJson(std::ostream& os, const BackendOps& b) {
    os << "{\n      \"throughput\": {\n"
       << "        \"xor\": "; writeStatJson(os, b.throughputXor); os << ",\n"
       << "        \"and\": "; writeStatJson(os, b.throughputAnd); os << ",\n"
       << "        \"or\": "; writeStatJson(os, b.throughputOr); os << ",\n"
       << "        \"hamming\": "; writeStatJson(os, b.throughputHam); os << ",\n"
       << "        \"rotate\": "; writeStatJson(os, b.throughputRot); os << "\n"
       << "      },\n      \"latency\": {\n"
       << "        \"xor\": "; writeStatJson(os, b.latencyXor); os << ",\n"
       << "        \"and\": "; writeStatJson(os, b.latencyAnd); os << ",\n"
       << "        \"or\": "; writeStatJson(os, b.latencyOr); os << ",\n"
       << "        \"rotate\": "; writeStatJson(os, b.latencyRot); os << "\n"
       << "      }\n    }";
}

struct LookupOutcome {
    size_t found = 0;
    size_t correct = 0;
    uint64_t checksum = 0;
};

constexpr int kBenchConcepts = 4096;
constexpr size_t kQueryStream = 65536;
constexpr int kPrefetchBatch = 64;

void buildBenchCodebook(std::vector<HV>& codebook, HashCodebook& index) {
    codebook.resize(kBenchConcepts);
    for (int i = 0; i < kBenchConcepts; ++i) {
        hv::makeConcept(codebook[static_cast<size_t>(i)], 0xB0A5EULL, static_cast<uint32_t>(i));
    }
    index.build(codebook, 0xB0A5EULL ^ 0x77ULL, kCodebookTables, kCodebookKeyBits);
    index.setMaxDist(kDecodeMaxDist);
}

}   // namespace

int runOpsBench(const std::string& outPath, int repeats) {
    std::vector<BackendOps> backends;
    backends.push_back(measureBackend("scalar", hv::xorScalar, hv::andScalar, hv::orScalar,
                                      hv::hammingScalar, hv::rotateLeftScalar, repeats));
    const bool avx = hv::avx2Compiled() && hv::cpuSupportsAvx2();
    if (avx) {
        backends.push_back(measureBackend("avx2", hv::xorAvx2, hv::andAvx2, hv::orAvx2,
                                          hv::hammingAvx2, hv::rotateLeftAvx2, repeats));
    }

    for (const BackendOps& b : backends) {
        std::cout << "[ops] backend=" << b.name
                  << " xor_gbps=" << b.throughputXor.gbits_per_sec
                  << " xor_ns=" << b.throughputXor.ns_per_op
                  << " and_gbps=" << b.throughputAnd.gbits_per_sec
                  << " or_gbps=" << b.throughputOr.gbits_per_sec
                  << " hamming_ns=" << b.throughputHam.ns_per_op
                  << " rotate_gbps=" << b.throughputRot.gbits_per_sec
                  << " xor_latency_ns=" << b.latencyXor.ns_per_op
                  << " rotate_latency_ns=" << b.latencyRot.ns_per_op << "\n";
    }

    if (!outPath.empty()) {
        std::ofstream os(outPath);
        os << "{\n"
           << "  \"dim_bits\": " << kBits << ",\n"
           << "  \"vector_bytes\": " << kBytes << ",\n"
           << "  \"repeats\": " << repeats << ",\n"
           << "  \"throughput_ops\": " << kThroughputOps << ",\n"
           << "  \"latency_ops\": " << kLatencyOps << ",\n"
           << "  \"cpu_avx2\": " << (avx ? "true" : "false") << ",\n"
           << "  \"backends\": {\n";
        for (size_t i = 0; i < backends.size(); ++i) {
            os << "    \"" << backends[i].name << "\": ";
            writeBackendJson(os, backends[i]);
            os << (i + 1 < backends.size() ? ",\n" : "\n");
        }
        os << "  }\n}\n";
    }
    return 0;
}

int runMemoryBench(const std::string& outPath, const std::vector<int>& tableMBs,
                   int shards, int repeats) {
    std::vector<HV> codebook;
    HashCodebook index;
    buildBenchCodebook(codebook, index);

    struct Result {
        int tableMB = 0;
        size_t tableBytes = 0;
        size_t capacityCells = 0;
        size_t associations = 0;
        double load = 0.0;
        double lookupFullNs = 0.0;
        double linkRandomNs = 0.0;
        double linkPrefetchNs = 0.0;
        double linkSortedNs = 0.0;
        double decodeRandomNs = 0.0;
        double decodePrefetchNs = 0.0;
        double decodeSortedNs = 0.0;
        double updateFullNs = 0.0;
        double updateRandomNs = 0.0;
        double updatePrefetchNs = 0.0;
        double updateSortedNs = 0.0;
        double sortMs = 0.0;
        size_t workingBytes = 0;
    };
    std::vector<Result> results;

    for (int tableMB : tableMBs) {
        BareMemory memory(tableMB, shards);
        const size_t capacity = memory.capacityCells();
        const size_t associations = capacity / 4;
        std::vector<HV> contexts(associations);
        std::vector<uint16_t> targets(associations);
        uint64_t state = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(tableMB) * 0x100000001b3ULL;
        for (size_t i = 0; i < associations; ++i) {
            hv::random(contexts[i], state);
            targets[i] = static_cast<uint16_t>(hv::mix64(state + i) % kBenchConcepts);
        }
        for (size_t i = 0; i < associations; ++i) {
            memory.update(contexts[i], targets[i], codebook[targets[i]]);
        }
        std::vector<BareMemory::Location> locations(associations);
        for (size_t i = 0; i < associations; ++i) locations[i] = memory.location(contexts[i]);
        std::vector<uint32_t> queries(kQueryStream);
        std::mt19937_64 rng(0x12345678ULL ^ static_cast<uint64_t>(tableMB));
        std::uniform_int_distribution<size_t> dist(0, associations - 1);
        for (size_t i = 0; i < kQueryStream; ++i) queries[i] = static_cast<uint32_t>(dist(rng));

        auto lookupPass = [&](const std::vector<uint32_t>& order, bool prefetch,
                              bool linkOnly, bool prepared) {
            LookupOutcome out;
            for (size_t base = 0; base < order.size(); base += kPrefetchBatch) {
                const size_t end = std::min(order.size(), base + kPrefetchBatch);
                if (prefetch) {
                    for (size_t i = base; i < end; ++i) {
                        const uint32_t idx = order[i];
                        memory.prefetch(prepared ? locations[idx] : memory.location(contexts[idx]));
                    }
                }
                for (size_t i = base; i < end; ++i) {
                    const uint32_t idx = order[i];
                    const uint16_t target = targets[idx];
                    HV link;
                    const bool found = prepared
                                           ? memory.readLinkAt(locations[idx], target, link)
                                           : memory.readLink(contexts[idx], target, link);
                    if (!found) continue;
                    ++out.found;
                    if (linkOnly) {
                        out.checksum ^= link.w[0];
                        continue;
                    }
                    HV plain;
                    hv::xorInto(plain, link, contexts[idx]);
                    const HashCodebook::Result r = index.search(plain);
                    out.correct += (r.id == static_cast<int>(target));
                    out.checksum ^= static_cast<uint64_t>(r.id + 1);
                }
            }
            return out;
        };
        auto updatePass = [&](const std::vector<uint32_t>& order, bool prefetch, bool prepared) {
            for (size_t base = 0; base < order.size(); base += kPrefetchBatch) {
                const size_t end = std::min(order.size(), base + kPrefetchBatch);
                if (prefetch) {
                    for (size_t i = base; i < end; ++i) {
                        const uint32_t idx = order[i];
                        memory.prefetch(prepared ? locations[idx] : memory.location(contexts[idx]));
                    }
                }
                for (size_t i = base; i < end; ++i) {
                    const uint32_t idx = order[i];
                    if (prepared) {
                        memory.updateAt(locations[idx], contexts[idx], targets[idx],
                                        codebook[targets[idx]]);
                    } else {
                        memory.update(contexts[idx], targets[idx], codebook[targets[idx]]);
                    }
                }
            }
        };

        std::vector<std::pair<size_t, uint32_t>> keyed(kQueryStream);
        for (size_t i = 0; i < kQueryStream; ++i) {
            keyed[i] = {memory.addressKey(locations[queries[i]]), queries[i]};
        }
        const auto sortStart = Clock::now();
        std::sort(keyed.begin(), keyed.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        const double sortMs = (Clock::now() - sortStart).count() / 1e6;
        std::vector<uint32_t> sorted(kQueryStream);
        for (size_t i = 0; i < kQueryStream; ++i) sorted[i] = keyed[i].second;
        // One median can be shifted by a transient scheduler or frequency
        // event. Take the median of three such medians for each access path.
        auto multiMedian = [&](auto&& fn) {
            std::vector<double> runs;
            runs.reserve(3);
            for (int run = 0; run < 3; ++run) runs.push_back(measureMedianSeconds(repeats, fn));
            return median(std::move(runs));
        };

        const double lookupFull = multiMedian([&]() {
            const LookupOutcome o = lookupPass(queries, false, false, false);
            volatile uint64_t keep = o.checksum;
            (void)keep;
        });
        const double linkRandom = multiMedian([&]() {
            const LookupOutcome o = lookupPass(queries, false, true, true);
            volatile uint64_t keep = o.checksum;
            (void)keep;
        });
        const double linkPrefetch = multiMedian([&]() {
            const LookupOutcome o = lookupPass(queries, true, true, true);
            volatile uint64_t keep = o.checksum;
            (void)keep;
        });
        const double linkSorted = multiMedian([&]() {
            const LookupOutcome o = lookupPass(sorted, false, true, true);
            volatile uint64_t keep = o.checksum;
            (void)keep;
        });
        const double decodeRandom = multiMedian([&]() {
            const LookupOutcome o = lookupPass(queries, false, false, true);
            volatile uint64_t keep = o.checksum;
            (void)keep;
        });
        const double decodePrefetch = multiMedian([&]() {
            const LookupOutcome o = lookupPass(queries, true, false, true);
            volatile uint64_t keep = o.checksum;
            (void)keep;
        });
        const double decodeSorted = multiMedian([&]() {
            const LookupOutcome o = lookupPass(sorted, false, false, true);
            volatile uint64_t keep = o.checksum;
            (void)keep;
        });
        const double updateFull = multiMedian([&]() {
            updatePass(queries, false, false);
        });
        const double updateRandom = multiMedian([&]() {
            updatePass(queries, false, true);
        });
        const double updatePrefetch = multiMedian([&]() {
            updatePass(queries, true, true);
        });
        const double updateSorted = multiMedian([&]() {
            updatePass(sorted, false, true);
        });

        const LookupOutcome check = lookupPass(queries, false, false, false);
        Result r;
        r.tableMB = tableMB;
        r.tableBytes = memory.memoryBytes();
        r.capacityCells = capacity;
        r.associations = associations;
        r.load = static_cast<double>(associations) / static_cast<double>(capacity);
        r.lookupFullNs = lookupFull * 1e9 / static_cast<double>(kQueryStream);
        r.linkRandomNs = linkRandom * 1e9 / static_cast<double>(kQueryStream);
        r.linkPrefetchNs = linkPrefetch * 1e9 / static_cast<double>(kQueryStream);
        r.linkSortedNs = linkSorted * 1e9 / static_cast<double>(kQueryStream);
        r.decodeRandomNs = decodeRandom * 1e9 / static_cast<double>(kQueryStream);
        r.decodePrefetchNs = decodePrefetch * 1e9 / static_cast<double>(kQueryStream);
        r.decodeSortedNs = decodeSorted * 1e9 / static_cast<double>(kQueryStream);
        r.updateFullNs = updateFull * 1e9 / static_cast<double>(kQueryStream);
        r.updateRandomNs = updateRandom * 1e9 / static_cast<double>(kQueryStream);
        r.updatePrefetchNs = updatePrefetch * 1e9 / static_cast<double>(kQueryStream);
        r.updateSortedNs = updateSorted * 1e9 / static_cast<double>(kQueryStream);
        r.sortMs = sortMs;
        r.workingBytes = r.tableBytes + contexts.size() * sizeof(HV) +
                         locations.size() * sizeof(BareMemory::Location) +
                         queries.size() * sizeof(uint32_t) + codebook.size() * sizeof(HV) +
                         index.bytes();
        results.push_back(r);

        std::cout << "[memory] table_mb=" << tableMB
                  << " bytes=" << r.tableBytes
                  << " assoc=" << r.associations
                  << " load=" << r.load
                  << " lookup_full_ns=" << r.lookupFullNs
                  << " link_ns=" << r.linkRandomNs
                  << " link_prefetch_ns=" << r.linkPrefetchNs
                  << " link_sorted_ns=" << r.linkSortedNs
                  << " decode_ns=" << r.decodeRandomNs
                  << " decode_prefetch_ns=" << r.decodePrefetchNs
                  << " decode_sorted_ns=" << r.decodeSortedNs
                  << " update_full_ns=" << r.updateFullNs
                  << " update_ns=" << r.updateRandomNs
                  << " update_prefetch_ns=" << r.updatePrefetchNs
                  << " update_sorted_ns=" << r.updateSortedNs
                  << " sort_ms=" << r.sortMs
                  << " found=" << check.found
                  << " correct=" << check.correct << "\n";
    }

    if (!outPath.empty()) {
        std::ofstream os(outPath);
        os << "{\n"
           << "  \"dim_bits\": " << kBits << ",\n"
           << "  \"bucket_bytes\": " << sizeof(BareMemory::Bucket) << ",\n"
           << "  \"slots_per_bucket\": " << BareMemory::kSlots << ",\n"
           << "  \"shards\": " << shards << ",\n"
           << "  \"query_stream\": " << kQueryStream << ",\n"
           << "  \"prefetch_batch\": " << kPrefetchBatch << ",\n"
           << "  \"prefetch_target\": \"first bucket header only (64 bytes)\",\n"
           << "  \"prepared_note\": \"lookup_link_*, lookup_decode_* and update_random/prefetch/sorted use precomputed locations; lookup_full_ns and update_full_ns hash each call\",\n"
           << "  \"codebook_concepts\": " << kBenchConcepts << ",\n"
           << "  \"codebook_bytes\": " << codebook.size() * sizeof(HV) << ",\n"
           << "  \"codebook_index_bytes\": " << index.bytes() << ",\n"
           << "  \"results\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const Result& r = results[i];
            os << "    {\"table_mb\": " << r.tableMB
               << ", \"table_bytes\": " << r.tableBytes
               << ", \"capacity_cells\": " << r.capacityCells
               << ", \"associations\": " << r.associations
               << ", \"load\": " << r.load
               << ", \"working_bytes\": " << r.workingBytes
               << ", \"lookup_full_ns\": " << r.lookupFullNs
               << ", \"lookup_link_random_ns\": " << r.linkRandomNs
               << ", \"lookup_link_prefetch_ns\": " << r.linkPrefetchNs
               << ", \"lookup_link_sorted_ns\": " << r.linkSortedNs
               << ", \"lookup_decode_random_ns\": " << r.decodeRandomNs
               << ", \"lookup_decode_prefetch_ns\": " << r.decodePrefetchNs
               << ", \"lookup_decode_sorted_ns\": " << r.decodeSortedNs
               << ", \"update_full_ns\": " << r.updateFullNs
               << ", \"update_random_ns\": " << r.updateRandomNs
               << ", \"update_prefetch_ns\": " << r.updatePrefetchNs
               << ", \"update_sorted_ns\": " << r.updateSortedNs
               << ", \"sort_ms\": " << r.sortMs
               << ", \"lookup_link_random_ops_per_sec\": " << (1e9 / r.linkRandomNs)
               << ", \"lookup_decode_random_ops_per_sec\": " << (1e9 / r.decodeRandomNs)
               << ", \"update_random_ops_per_sec\": " << (1e9 / r.updateRandomNs)
               << ", \"lookup_full_ops_per_sec\": " << (1e9 / r.lookupFullNs)
               << ", \"update_full_ops_per_sec\": " << (1e9 / r.updateFullNs)
               << "}" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        os << "  ]\n}\n";
    }
    return 0;
}

int runThreadsBench(const std::string& outPath, const std::vector<int>& threadCounts,
                    int tableMB, int shards, uint64_t updatesPerThread, int repeats) {
    std::vector<HV> codebook;
    HashCodebook index;
    buildBenchCodebook(codebook, index);

    BareMemory memory(tableMB, shards);
    const size_t capacity = memory.capacityCells();
    const size_t associations = capacity / 4;
    std::vector<HV> contexts(associations);
    std::vector<uint16_t> targets(associations);
    uint64_t state = 0xfeedfacecafebeefULL ^ static_cast<uint64_t>(tableMB);
    for (size_t i = 0; i < associations; ++i) {
        hv::random(contexts[i], state);
        targets[i] = static_cast<uint16_t>(hv::mix64(state + i) % kBenchConcepts);
    }
    for (size_t i = 0; i < associations; ++i) {
        memory.update(contexts[i], targets[i], codebook[targets[i]]);
    }
    std::vector<BareMemory::Location> locations(associations);
    for (size_t i = 0; i < associations; ++i) locations[i] = memory.location(contexts[i]);
    std::vector<uint32_t> queries(kQueryStream);
    std::mt19937_64 rng(0xabcdef1234567890ULL);
    std::uniform_int_distribution<size_t> dist(0, associations - 1);
    for (size_t i = 0; i < kQueryStream; ++i) queries[i] = static_cast<uint32_t>(dist(rng));

    struct ThreadResult {
        int threads = 0;
        uint64_t updates = 0;
        double seconds = 0.0;
        double updatesPerSec = 0.0;
        double speedup = 0.0;
    };
    enum Mode { kSharedFull = 0, kSharedPrepared = 1, kOwnedPrepared = 2, kModeCount = 3 };
    const char* modeNames[kModeCount] = {"shared_full", "shared_prepared", "owned_prepared"};
    std::array<std::vector<ThreadResult>, kModeCount> modeResults;

    // Warm the table once before the timed thread runs.
    for (size_t i = 0; i < 4096; ++i) {
        const uint32_t idx = queries[i];
        memory.update(contexts[idx], targets[idx], codebook[targets[idx]]);
    }

    for (int tcount : threadCounts) {
        if (tcount < 1) continue;
        for (int mode = 0; mode < kModeCount; ++mode) {
            if (mode == kOwnedPrepared && tcount > shards) continue;
            std::vector<std::vector<uint32_t>> owned;
            if (mode == kOwnedPrepared) {
                owned.resize(static_cast<size_t>(tcount));
                for (size_t i = 0; i < associations; ++i) {
                    owned[locations[i].shard % static_cast<size_t>(tcount)].push_back(
                        static_cast<uint32_t>(i));
                }
                bool emptyOwner = false;
                for (const auto& list : owned) emptyOwner = emptyOwner || list.empty();
                if (emptyOwner) continue;
            }
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(repeats));
            for (int rep = 0; rep < repeats; ++rep) {
            std::atomic<int> ready{0};
            std::atomic<bool> go{false};
            std::vector<std::thread> workers;
            workers.reserve(static_cast<size_t>(tcount));
            for (int t = 0; t < tcount; ++t) {
                workers.emplace_back([&, t, mode]() {
                    pinCurrentThread(t);
                    ready.fetch_add(1, std::memory_order_release);
                    while (!go.load(std::memory_order_acquire)) spinPause();
                    if (mode == kOwnedPrepared) {
                        const std::vector<uint32_t>& list = owned[static_cast<size_t>(t)];
                        size_t p = 0;
                        for (uint64_t i = 0; i < updatesPerThread; ++i) {
                            const uint32_t idx = list[p];
                            memory.updateAt(locations[idx], contexts[idx], targets[idx],
                                            codebook[targets[idx]]);
                            if (++p == list.size()) p = 0;
                        }
                        return;
                    }
                    const size_t qn = queries.size();
                    const size_t stride = 1 + (static_cast<size_t>(t) % 7);
                    size_t p = (static_cast<size_t>(t) * 7919u + 123u) % qn;
                    for (uint64_t i = 0; i < updatesPerThread; ++i) {
                        const uint32_t idx = queries[p];
                        if (mode == kSharedFull) {
                            memory.update(contexts[idx], targets[idx], codebook[targets[idx]]);
                        } else {
                            memory.updateAt(locations[idx], contexts[idx], targets[idx],
                                            codebook[targets[idx]]);
                        }
                        p += stride;
                        if (p >= qn) p -= qn;
                    }
                });
            }
            while (ready.load(std::memory_order_acquire) < tcount) spinPause();
            const auto t0 = Clock::now();
            go.store(true, std::memory_order_release);
            for (std::thread& worker : workers) worker.join();
            samples.push_back(secondsSince(t0));
            }
            const double seconds = median(std::move(samples));
            const uint64_t updates = updatesPerThread * static_cast<uint64_t>(tcount);
            ThreadResult r;
            r.threads = tcount;
            r.updates = updates;
            r.seconds = seconds;
            r.updatesPerSec = static_cast<double>(updates) / seconds;
            modeResults[static_cast<size_t>(mode)].push_back(r);
            std::cout << "[threads] mode=" << modeNames[mode] << " threads=" << tcount
                      << " updates=" << updates << " sec=" << seconds
                      << " updates_per_sec=" << r.updatesPerSec << "\n";
        }
    }
    for (auto& results : modeResults) {
        if (results.empty()) continue;
        const double base = results.front().updatesPerSec;
        for (ThreadResult& r : results) r.speedup = r.updatesPerSec / base;
    }

    if (!outPath.empty()) {
        std::ofstream os(outPath);
        os << "{\n"
           << "  \"table_mb\": " << tableMB << ",\n"
           << "  \"table_bytes\": " << memory.memoryBytes() << ",\n"
           << "  \"shards\": " << shards << ",\n"
           << "  \"bucket_bytes\": " << sizeof(BareMemory::Bucket) << ",\n"
           << "  \"slots_per_bucket\": " << BareMemory::kSlots << ",\n"
           << "  \"capacity_cells\": " << capacity << ",\n"
           << "  \"associations\": " << associations << ",\n"
           << "  \"updates_per_thread\": " << updatesPerThread << ",\n"
           << "  \"repeats\": " << repeats << ",\n"
           << "  \"affinity\": \"one logical CPU per worker when the platform supports it\",\n"
           << "  \"notes\": \"shared_full hashes per update; shared_prepared hoists the hash; owned_prepared assigns each shard to one thread\",\n"
           << "  \"modes\": {\n";
        for (int mode = 0; mode < kModeCount; ++mode) {
            os << "    \"" << modeNames[mode] << "\": [\n";
            const auto& results = modeResults[static_cast<size_t>(mode)];
            for (size_t i = 0; i < results.size(); ++i) {
                const ThreadResult& r = results[i];
                os << "      {\"threads\": " << r.threads
                   << ", \"updates\": " << r.updates
                   << ", \"seconds\": " << r.seconds
                   << ", \"updates_per_sec\": " << r.updatesPerSec
                   << ", \"speedup\": " << r.speedup << "}"
                   << (i + 1 < results.size() ? "," : "") << "\n";
            }
            os << "    ]" << (mode + 1 < kModeCount ? "," : "") << "\n";
        }
        os << "  }\n}\n";
    }
    return 0;
}

int runCodebookBench(const std::string& modelPath, const std::string& outPath, int queries,
                     int tablesOverride, int keyBitsOverride) {
    BareModel model;
    std::string error;
    if (!model.load(modelPath, error)) throw std::runtime_error("model load failed: " + error);
    const std::vector<HV>& codebook = model.codebook();
    HashCodebook localIndex;
    const HashCodebook* indexPtr = &model.index();
    if (tablesOverride > 0 || keyBitsOverride > 0) {
        const int tables = tablesOverride > 0 ? tablesOverride : model.index().tables();
        const int keyBits = keyBitsOverride > 0 ? keyBitsOverride : model.index().keyBits();
        localIndex.build(codebook, hv::mix64(model.seed() ^ 0x9e3779b97f4a7c15ULL),
                         tables, keyBits);
        localIndex.setMaxDist(model.maxDist());
        indexPtr = &localIndex;
    }
    const HashCodebook& index = *indexPtr;
    const int concepts = static_cast<int>(codebook.size());
    const int qn = std::max(1, queries);
    std::vector<int> source(static_cast<size_t>(qn));
    std::vector<HV> exactQueries(static_cast<size_t>(qn));
    for (int i = 0; i < qn; ++i) {
        source[static_cast<size_t>(i)] = static_cast<int>(
            (static_cast<uint64_t>(i) * 2654435761ULL + 12345ULL) % static_cast<uint64_t>(concepts));
        exactQueries[static_cast<size_t>(i)] =
            codebook[static_cast<size_t>(source[static_cast<size_t>(i)])];
    }
    const double hashSeconds = measureMedianSeconds(7, [&]() {
        uint64_t acc = 0;
        for (const HV& q : exactQueries) acc += static_cast<uint64_t>(index.search(q).id + 1);
        volatile uint64_t keep = acc;
        (void)keep;
    });
    const double linearSeconds = measureMedianSeconds(7, [&]() {
        uint64_t acc = 0;
        for (const HV& q : exactQueries) acc += static_cast<uint64_t>(index.searchLinear(q).id + 1);
        volatile uint64_t keep = acc;
        (void)keep;
    });

    struct NoiseResult {
        double rate = 0.0;
        size_t queries = 0;
        size_t hashCorrect = 0;
        size_t linearCorrect = 0;
        double avgCandidates = 0.0;
    };
    std::vector<NoiseResult> noise;
    const double rates[] = {0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30};
    for (double rate : rates) {
        NoiseResult nr;
        nr.rate = rate;
        nr.queries = static_cast<size_t>(qn);
        const uint64_t threshold = (rate <= 0.0)
                                       ? 0
                                       : static_cast<uint64_t>(rate * 18446744073709551615.0);
        uint64_t candidates = 0;
        for (int i = 0; i < qn; ++i) {
            HV q = codebook[static_cast<size_t>(source[static_cast<size_t>(i)])];
            if (rate > 0.0) {
                uint64_t state = 0x5eed1234ULL ^ static_cast<uint64_t>(i);
                for (int w = 0; w < kWords; ++w) {
                    for (int b = 0; b < 64; ++b) {
                        state = hv::mix64(state + 0x9e3779b97f4a7c15ULL);
                        if (state < threshold) q.w[w] ^= 1ULL << b;
                    }
                }
            }
            const HashCodebook::Result hr = index.search(q);
            const HashCodebook::Result lr = index.searchLinear(q);
            nr.hashCorrect += (hr.id == source[static_cast<size_t>(i)]);
            nr.linearCorrect += (lr.id == source[static_cast<size_t>(i)]);
            candidates += static_cast<uint64_t>(hr.candidates);
        }
        nr.avgCandidates = static_cast<double>(candidates) / static_cast<double>(qn);
        noise.push_back(nr);
    }

    const double hashNs = hashSeconds * 1e9 / static_cast<double>(qn);
    const double linearNs = linearSeconds * 1e9 / static_cast<double>(qn);
    std::cout << "[codebook] concepts=" << concepts << " hash_ns=" << hashNs
              << " linear_ns=" << linearNs << " queries=" << qn << "\n";
    for (const NoiseResult& nr : noise) {
        std::cout << "[codebook] noise=" << nr.rate
                  << " hash_recall=" << static_cast<double>(nr.hashCorrect) / nr.queries
                  << " avg_candidates=" << nr.avgCandidates
                  << " linear_recall=" << static_cast<double>(nr.linearCorrect) / nr.queries
                  << "\n";
    }
    if (!outPath.empty()) {
        std::ofstream os(outPath);
        os << "{\n"
           << "  \"concepts\": " << concepts << ",\n"
           << "  \"codebook_bytes\": " << static_cast<size_t>(concepts) * sizeof(HV) << ",\n"
           << "  \"index_bytes\": " << index.bytes() << ",\n"
           << "  \"index_tables\": " << index.tables() << ",\n"
           << "  \"index_key_bits\": " << index.keyBits() << ",\n"
           << "  \"noise_max_rate\": 0.30,\n"
           << "  \"queries\": " << qn << ",\n"
           << "  \"hash_search_ns\": " << hashNs << ",\n"
           << "  \"linear_search_ns\": " << linearNs << ",\n"
           << "  \"speedup\": " << (linearNs / hashNs) << ",\n"
           << "  \"noise\": [\n";
        for (size_t i = 0; i < noise.size(); ++i) {
            const NoiseResult& nr = noise[i];
            os << "    {\"bit_flip_rate\": " << nr.rate
               << ", \"queries\": " << nr.queries
               << ", \"hash_top1_recall\": "
               << static_cast<double>(nr.hashCorrect) / nr.queries
               << ", \"linear_top1_recall\": "
               << static_cast<double>(nr.linearCorrect) / nr.queries
               << ", \"avg_hash_candidates\": " << nr.avgCandidates << "}"
               << (i + 1 < noise.size() ? "," : "") << "\n";
        }
        os << "  ]\n}\n";
    }
    return 0;
}

int runFuzzyLatency(const std::string& modelPath, const std::string& pairsPath,
                    const std::string& outPath, int queries, int repeats) {
    BareModel model;
    std::string error;
    if (!model.load(modelPath, error)) throw std::runtime_error("model load failed: " + error);
    if (!model.fuzzyMode()) throw std::runtime_error("model is not using fuzzy memory");
    PairSet pairs;
    if (!loadPairs(pairsPath, pairs)) throw std::runtime_error("cannot load pairs: " + pairsPath);
    if (pairs.window != model.window()) throw std::runtime_error("pair window does not match model");
    const size_t n = std::min(static_cast<size_t>(std::max(1, queries)), pairs.count);
    if (n == 0) throw std::runtime_error("no query pairs");
    repeats = std::max(1, repeats);

    std::vector<HV> contexts(n);
    const double contextSec = measureMedianSeconds(repeats, [&]() {
        for (size_t i = 0; i < n; ++i) model.contextVector(pairs.context(i), contexts[i]);
    });

    std::vector<FuzzyHit> hits;
    volatile size_t sink = 0;
    const double lshSec = measureMedianSeconds(repeats, [&]() {
        for (size_t i = 0; i < n; ++i) {
            model.fuzzy().query(contexts[i], model.topM(), hits);
            sink += hits.size();
        }
    });
    const size_t lastCandidates = model.fuzzy().usedQueryCandidates();
    uint64_t candidateSum = 0;
    for (size_t i = 0; i < n; ++i) {
        model.fuzzy().query(contexts[i], model.topM(), hits);
        candidateSum += model.fuzzy().usedQueryCandidates();
    }
    const double meanCandidates = static_cast<double>(candidateSum) / static_cast<double>(n);

    std::vector<SoftCandidate> soft;
    const double softSec = measureMedianSeconds(repeats, [&]() {
        for (size_t i = 0; i < n; ++i) {
            model.querySoft(contexts[i], soft);
            sink += soft.size();
        }
    });

    const double pipelineSec = measureMedianSeconds(repeats, [&]() {
        for (size_t i = 0; i < n; ++i) {
            HV ctx;
            model.contextVector(pairs.context(i), ctx);
            model.querySoft(ctx, soft);
            sink += soft.size();
        }
    });
    (void)sink;

    const double q = static_cast<double>(n);
    const double contextNs = contextSec * 1e9 / q;
    const double lshNs = lshSec * 1e9 / q;
    const double softNs = softSec * 1e9 / q;
    const double pipelineNs = pipelineSec * 1e9 / q;
    std::cout << "[fuzzy-latency] queries=" << n << " context_ns=" << contextNs
              << " lsh_query_ns=" << lshNs << " soft_query_ns=" << softNs
              << " pipeline_ns=" << pipelineNs
              << " pipeline_tok_per_sec=" << (pipelineNs > 0.0 ? 1e9 / pipelineNs : 0.0)
              << " top_m=" << model.topM()
              << " lsh_tables=" << model.lshTables()
              << " lsh_key_bits=" << model.lshKeyBits()
              << " mean_lsh_candidates=" << meanCandidates
              << " last_lsh_candidates=" << lastCandidates << "\n";
    if (!outPath.empty()) {
        std::ofstream os(outPath);
        if (!os) throw std::runtime_error("cannot open JSON for writing: " + outPath);
        os << std::setprecision(9);
        os << "{\n"
           << "  \"kind\": \"bare-fuzzy-latency\",\n"
           << "  \"backend\": \"" << hv::backendName() << "\",\n"
           << "  \"model_path\": \"" << jsonEscapePath(modelPath) << "\",\n"
           << "  \"pairs_path\": \"" << jsonEscapePath(pairsPath) << "\",\n"
           << "  \"queries\": " << n << ",\n"
           << "  \"repeats\": " << repeats << ",\n"
           << "  \"context_ns\": " << contextNs << ",\n"
           << "  \"lsh_query_ns\": " << lshNs << ",\n"
           << "  \"soft_query_ns\": " << softNs << ",\n"
           << "  \"pipeline_ns\": " << pipelineNs << ",\n"
           << "  \"pipeline_tok_per_sec\": " << (pipelineNs > 0.0 ? 1e9 / pipelineNs : 0.0) << ",\n"
           << "  \"top_m\": " << model.topM() << ",\n"
           << "  \"lsh_tables\": " << model.lshTables() << ",\n"
           << "  \"lsh_key_bits\": " << model.lshKeyBits() << ",\n"
           << "  \"mean_lsh_candidates\": " << meanCandidates << ",\n"
           << "  \"last_lsh_candidates\": " << lastCandidates << "\n"
           << "}\n";
    }
    return 0;
}

}   // namespace bare
