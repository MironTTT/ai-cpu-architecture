#include "data.h"

#include <cctype>
#include <fstream>
#include <stdexcept>

namespace bare {
namespace {

bool isPunct(char c) noexcept {
    return c == '.' || c == ',' || c == '!' || c == '?' || c == ';' || c == ':';
}

bool isSentenceEnd(char c) noexcept { return c == '.' || c == '!' || c == '?'; }

}   // namespace

void Vocabulary::buildIndex() {
    index.clear();
    index.reserve(words.size() * 2 + 1);
    for (size_t i = 0; i < words.size(); ++i) {
        index.emplace(words[i], static_cast<uint16_t>(i));
    }
}

uint16_t Vocabulary::id(const std::string& word) const {
    const auto it = index.find(word);
    return it == index.end() ? kUnk : it->second;
}

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (std::isalpha(c)) {
            size_t j = i;
            while (j < text.size() && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
            if (j + 1 < text.size() && text[j] == '\'' &&
                std::isalpha(static_cast<unsigned char>(text[j + 1]))) {
                j += 1;
                while (j < text.size() && std::isalpha(static_cast<unsigned char>(text[j]))) ++j;
            }
            std::string word;
            word.reserve(j - i);
            for (size_t k = i; k < j; ++k) {
                char x = text[k];
                if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
                word.push_back(x);
            }
            out.push_back(std::move(word));
            i = j;
        } else if (isPunct(text[i])) {
            out.emplace_back(1, text[i]);
            ++i;
        } else {
            ++i;
        }
    }
    return out;
}

std::string detokenize(const std::vector<std::string>& tokens) {
    std::vector<std::string> out;
    bool capitalize = true;
    for (const std::string& tok : tokens) {
        if (tok.size() == 1 && isPunct(tok[0])) {
            if (!out.empty()) out.back() += tok;
            capitalize = isSentenceEnd(tok[0]);
            continue;
        }
        std::string word = (tok == "i") ? std::string("I") : tok;
        if (capitalize && !word.empty() && word[0] >= 'a' && word[0] <= 'z') {
            word[0] = static_cast<char>(word[0] - 'a' + 'A');
        }
        capitalize = false;
        out.push_back(std::move(word));
    }
    std::string text;
    for (size_t i = 0; i < out.size(); ++i) {
        if (i) text.push_back(' ');
        text += out[i];
    }
    return text;
}

bool loadVocabulary(const std::string& path, Vocabulary& vocab) {
    std::ifstream in(path);
    if (!in) return false;
    int n = 0;
    if (!(in >> n) || n <= 0) return false;
    vocab.words.clear();
    vocab.words.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        std::string word;
        if (!(in >> word)) return false;
        vocab.words.push_back(std::move(word));
    }
    vocab.buildIndex();
    return true;
}

bool loadPairs(const std::string& path, PairSet& pairs) {
    std::ifstream in(path);
    if (!in) return false;
    int window = 0;
    long long count = 0;
    if (!(in >> window >> count) || window <= 0 || window > 16 || count < 0) return false;
    pairs.window = window;
    pairs.count = static_cast<size_t>(count);
    pairs.rows.resize(pairs.count * static_cast<size_t>(window + 1));
    for (size_t i = 0; i < pairs.rows.size(); ++i) {
        int v = 0;
        if (!(in >> v) || v < 0 || v > 65535) return false;
        pairs.rows[i] = static_cast<uint16_t>(v);
    }
    return true;
}

}   // namespace bare
