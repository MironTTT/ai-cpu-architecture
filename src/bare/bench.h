#pragma once
// Microbenchmarks for BARE operations, working sets and shard scaling.

#include <cstdint>
#include <string>
#include <vector>

namespace bare {

int runOpsBench(const std::string& outPath, int repeats);
int runMemoryBench(const std::string& outPath, const std::vector<int>& tableMBs,
                   int shards, int repeats);
int runThreadsBench(const std::string& outPath, const std::vector<int>& threadCounts,
                    int tableMB, int shards, uint64_t updatesPerThread, int repeats);
int runCodebookBench(const std::string& modelPath, const std::string& outPath, int queries,
                     int tablesOverride = 0, int keyBitsOverride = 0);
int runFuzzyLatency(const std::string& modelPath, const std::string& pairsPath,
                    const std::string& outPath, int queries, int repeats);

}   // namespace bare
