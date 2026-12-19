#pragma once
// Pair files and vocabulary helpers for the BARE prototype.

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bare {

constexpr uint16_t kPad = 0;
constexpr uint16_t kBos = 1;
constexpr uint16_t kUnk = 2;
constexpr uint16_t kEos = 3;
constexpr uint16_t kFirstWord = 4;

// Rows are stored flat as [context_oldest ... context_newest, target].
struct PairSet {
    int window = 0;
    size_t count = 0;
    std::vector<uint16_t> rows;

    const uint16_t* context(size_t i) const noexcept {
        return rows.data() + i * static_cast<size_t>(window + 1);
    }
    uint16_t target(size_t i) const noexcept {
        return rows[i * static_cast<size_t>(window + 1) + static_cast<size_t>(window)];
    }
};

struct Vocabulary {
    std::vector<std::string> words;
    std::unordered_map<std::string, uint16_t> index;

    void buildIndex();
    uint16_t id(const std::string& word) const;
};

std::vector<std::string> tokenize(const std::string& text);
std::string detokenize(const std::vector<std::string>& tokens);

bool loadVocabulary(const std::string& path, Vocabulary& vocab);
bool loadPairs(const std::string& path, PairSet& pairs);

}   // namespace bare
