#include "facts.h"

#include "protocol.h"

#include "../bare/fuzzy.h"
#include "../bare/hv.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace scc {

namespace {

constexpr uint64_t kContextSeed = 0x5CCFA57EULL;
constexpr int kLshTables = 4;
constexpr int kLshKeyBits = 8;

std::string lower_ascii(std::string text) {
    for (char& c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

std::string trim(const std::string& text) {
    size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) {
        ++first;
    }
    size_t last = text.size();
    while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) {
        --last;
    }
    return text.substr(first, last - first);
}

std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    for (const char c : lower_ascii(text)) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            current.push_back(c);
            continue;
        }
        if (!current.empty()) {
            tokens.push_back(current);
            current.clear();
        }
    }
    if (!current.empty()) {
        tokens.push_back(current);
    }
    for (std::string& token : tokens) {
        if (token.size() > 3 && token.back() == 's' &&
            token.compare(token.size() - 2, 2, "ss") != 0) {
            token.pop_back();
        }
        if (token == "fibre") {
            token = "fiber";
        }
    }
    return tokens;
}

std::string normalize_phrase(const std::string& text) {
    const std::vector<std::string> tokens = tokenize(text);
    std::string out;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i != 0) {
            out.push_back(' ');
        }
        out += tokens[i];
    }
    return out;
}

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    bool quoted = false;
    for (const char c : line) {
        if (c == '"') {
            quoted = !quoted;
            continue;
        }
        if (c == ',' && !quoted) {
            fields.push_back(trim(current));
            current.clear();
            continue;
        }
        current.push_back(c);
    }
    fields.push_back(trim(current));
    return fields;
}

bool contains_phrase(const std::vector<std::string>& tokens,
                     const std::vector<std::string>& phrase) {
    if (phrase.empty() || phrase.size() > tokens.size()) {
        return false;
    }
    for (size_t i = 0; i + phrase.size() <= tokens.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < phrase.size(); ++j) {
            if (tokens[i + j] != phrase[j]) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

uint32_t hash_key(const std::string& key) {
    uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char c : key) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    hash = bare::hv::mix64(hash ^ (hash >> 32));
    return static_cast<uint32_t>(hash);
}

bare::HV axis_vector(const std::string& key) {
    bare::HV out{};
    bare::hv::makeConcept(out, kContextSeed, hash_key(key));
    return out;
}

bare::HV context_vector(const std::string& entity, const std::string& feature) {
    const bare::HV left = axis_vector("entity:" + entity);
    const bare::HV right = axis_vector("feature:" + feature);
    bare::HV out{};
    bare::hv::xorInto(out, left, right);
    return out;
}

bool is_vowel(char c) {
    const char lower = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return lower == 'a' || lower == 'e' || lower == 'i' || lower == 'o' || lower == 'u';
}

std::string article_phrase(const std::string& entity) {
    if (entity.empty()) {
        return "It";
    }
    std::string phrase = is_vowel(entity.front()) ? "An " : "A ";
    phrase += entity;
    phrase[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(phrase[0])));
    return phrase;
}

std::string join_items(const std::vector<std::string>& items) {
    if (items.empty()) {
        return {};
    }
    if (items.size() == 1) {
        return items.front();
    }
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i != 0) {
            if (i + 1 != items.size()) {
                out += ", ";
            } else if (items.size() > 2) {
                out += ", and ";
            } else {
                out += " and ";
            }
        }
        out += items[i];
    }
    return out;
}

}  // namespace

struct FactMemory::Impl {
    std::vector<FactRecord> records;
    bare::FuzzyMemory fuzzy;
    bool ready = false;
};

FactMemory::FactMemory() : impl_(std::make_unique<Impl>()) {}
FactMemory::~FactMemory() = default;

bool FactMemory::load_csv(const std::string& path, std::string& error) {
    impl_->records.clear();
    impl_->ready = false;
    std::ifstream input(path);
    if (!input) {
        error = "cannot open fact file: " + path;
        return false;
    }
    std::string line;
    bool first = true;
    int next_id = 0;
    while (std::getline(input, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::vector<std::string> fields = split_csv(line);
        if (fields.size() < 5) {
            continue;
        }
        if (first) {
            first = false;
            if (lower_ascii(fields[0]) == "entity") {
                continue;
            }
        }
        FactRecord record;
        record.id = next_id++;
        record.entity = normalize_phrase(fields[0]);
        record.attribute = fields[1];
        record.category = normalize_phrase(fields[2]);
        record.value = fields[3];
        record.unit = fields[4];
        if (record.entity.empty() || record.attribute.empty() ||
            record.category.empty() || record.value.empty()) {
            continue;
        }
        impl_->records.push_back(std::move(record));
    }
    if (impl_->records.empty()) {
        error = "fact file has no records: " + path;
        return false;
    }

    const size_t capacity = std::max<size_t>(64, impl_->records.size() * 4 + 16);
    impl_->fuzzy.setGeometry(capacity, kLshTables, kLshKeyBits, kContextSeed);
    for (const FactRecord& record : impl_->records) {
        std::set<std::string> features;
        features.insert(record.category);
        features.insert("all");
        features.insert(normalize_phrase(record.attribute));
        for (const std::string& feature : features) {
            if (feature.empty()) {
                continue;
            }
            const bare::HV context = context_vector(record.entity, feature);
            if (!impl_->fuzzy.update(context, static_cast<uint16_t>(record.id), 1, 0)) {
                error = "BARE fact memory is full";
                return false;
            }
        }
    }
    impl_->ready = true;
    return true;
}

size_t FactMemory::size() const {
    return impl_->records.size();
}

const std::vector<FactRecord>& FactMemory::records() const {
    return impl_->records;
}

const FactRecord* FactMemory::get(int id) const {
    if (id < 0 || static_cast<size_t>(id) >= impl_->records.size()) {
        return nullptr;
    }
    return &impl_->records[static_cast<size_t>(id)];
}

bool FactMemory::parse_question(const std::string& question, FactQuery& query) const {
    query = FactQuery{};
    if (!impl_->ready) {
        return false;
    }
    const std::vector<std::string> tokens = tokenize(question);
    if (tokens.empty()) {
        return false;
    }

    std::unordered_set<std::string> entities;
    for (const FactRecord& record : impl_->records) {
        if (entities.insert(record.entity).second &&
            contains_phrase(tokens, tokenize(record.entity))) {
            query.entity = record.entity;
            query.has_entity = true;
            break;
        }
    }
    if (!query.has_entity) {
        return false;
    }

    size_t best_attribute_tokens = 0;
    for (const FactRecord& record : impl_->records) {
        if (record.entity != query.entity) {
            continue;
        }
        const std::vector<std::string> attribute_tokens = tokenize(record.attribute);
        if (attribute_tokens.size() >= best_attribute_tokens &&
            contains_phrase(tokens, attribute_tokens)) {
            best_attribute_tokens = attribute_tokens.size();
            query.attribute = normalize_phrase(record.attribute);
            query.has_attribute = true;
        }
    }

    bool asks_vitamin = false;
    bool asks_mineral = false;
    bool asks_fiber = false;
    bool asks_sugar = false;
    for (const std::string& token : tokens) {
        if (token == "vitamin") {
            asks_vitamin = true;
        } else if (token == "mineral") {
            asks_mineral = true;
        } else if (token == "fiber") {
            asks_fiber = true;
        } else if (token == "sugar") {
            asks_sugar = true;
        }
    }
    if (asks_vitamin) {
        query.category = "vitamin";
    } else if (asks_mineral) {
        query.category = "mineral";
    } else if (asks_fiber) {
        query.category = "fiber";
    } else if (asks_sugar) {
        query.category = "sugar";
    } else {
        query.category = "all";
    }
    return true;
}

namespace {

bool fact_matches_query(const FactRecord& record, const FactQuery& query) {
    if (!query.has_entity || record.entity != query.entity) {
        return false;
    }
    if (query.has_attribute) {
        return normalize_phrase(record.attribute) == query.attribute;
    }
    return query.category == "all" || record.category == query.category;
}

}  // namespace

std::vector<int> FactMemory::matching_facts(const std::string& question) const {
    FactQuery query;
    if (!parse_question(question, query)) {
        return {};
    }
    std::vector<int> ids;
    for (const FactRecord& record : impl_->records) {
        if (fact_matches_query(record, query)) {
            ids.push_back(record.id);
        }
    }
    return ids;
}

std::vector<RetrievedFact> FactMemory::retrieve(const std::string& question, int top_k) {
    std::vector<RetrievedFact> out;
    FactQuery query;
    if (!impl_->ready || top_k <= 0 || !parse_question(question, query)) {
        return out;
    }
    const std::vector<int> wanted = matching_facts(question);
    if (wanted.empty()) {
        return out;
    }
    std::string feature = "all";
    if (query.has_attribute) {
        feature = query.attribute;
    } else if (query.category != "all") {
        feature = query.category;
    }

    const bare::HV context = context_vector(query.entity, feature);
    const int topM = static_cast<int>(std::min<size_t>(
        256, std::max<size_t>(static_cast<size_t>(top_k) * 6,
                              impl_->records.size() * 2 + 8)));
    std::vector<bare::FuzzyHit> hits;
    impl_->fuzzy.query(context, topM, hits);
    std::sort(hits.begin(), hits.end(), [](const bare::FuzzyHit& a, const bare::FuzzyHit& b) {
        if (a.dist != b.dist) {
            return a.dist < b.dist;
        }
        if (a.target != b.target) {
            return a.target < b.target;
        }
        return a.cell < b.cell;
    });
    std::vector<char> seen(impl_->records.size(), 0);
    for (const bare::FuzzyHit& hit : hits) {
        if (hit.target >= impl_->records.size() || seen[hit.target]) {
            continue;
        }
        seen[hit.target] = 1;
        const FactRecord& record = impl_->records[hit.target];
        if (!fact_matches_query(record, query)) {
            continue;
        }
        out.push_back(RetrievedFact{static_cast<int>(hit.target), hit.dist});
        if (static_cast<int>(out.size()) >= top_k) {
            break;
        }
    }
    return out;
}

std::string FactMemory::compose_answer(const std::string& question) const {
    const std::vector<int> ids = matching_facts(question);
    if (ids.empty()) {
        return {};
    }
    FactQuery query;
    if (!parse_question(question, query)) {
        return {};
    }
    const std::string lower_question = lower_ascii(question);
    const bool asks_quantity = lower_question.find("how much") != std::string::npos ||
                               lower_question.find("how many") != std::string::npos;

    std::string phrase = article_phrase(query.entity);
    if (asks_quantity && ids.size() == 1) {
        const FactRecord& record = *get(ids.front());
        return phrase + " contains " + record.value + " " + record.unit + " of " +
               record.attribute + ".";
    }
    std::vector<std::string> items;
    items.reserve(ids.size());
    for (const int id : ids) {
        const FactRecord& record = *get(id);
        items.push_back(record.attribute + " (" + record.value + " " + record.unit + ")");
    }
    return phrase + " contains " + join_items(items) + ".";
}

bool FactMemory::answer_valid(const std::string& question, const std::string& answer) const {
    const std::string expected = compose_answer(question);
    return !expected.empty() && expected == answer;
}

void FactMemory::attach_to_board(Blackboard& board, bool hot) const {
    for (const FactRecord& record : impl_->records) {
        std::string value = proto::make_field(proto::kKind, proto::kFactTriple);
        proto::set(value, "fact_id", std::to_string(record.id));
        proto::set(value, "entity", record.entity);
        proto::set(value, "attribute", record.attribute);
        proto::set(value, "category", record.category);
        proto::set(value, "value", record.value);
        proto::set(value, "unit", record.unit);
        board.add_string_node(NodeType::Fact, value, hot);
    }
}

size_t FactMemory::bare_bytes() const {
    return impl_->fuzzy.memoryBytes() + impl_->fuzzy.indexBytes();
}

std::string FactMemory::context_summary(const std::string& question) const {
    FactQuery query;
    if (!parse_question(question, query)) {
        return "unparsed";
    }
    std::string out = "entity=" + query.entity;
    if (query.has_attribute) {
        out += " attribute=" + query.attribute;
    }
    out += " category=" + query.category;
    return out;
}

}  // namespace scc
