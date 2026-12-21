#pragma once
// Structured fact store backed by BARE fuzzy memory. Records are loaded from
// CSV and also attached to the blackboard as dormant fact nodes.

#include "blackboard.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace scc {

struct FactRecord {
    int id = 0;
    std::string entity;
    std::string attribute;
    std::string category;
    std::string value;
    std::string unit;
};

struct FactQuery {
    std::string entity;
    std::string attribute;
    std::string category = "all";
    bool has_entity = false;
    bool has_attribute = false;
};

struct RetrievedFact {
    int id = -1;
    int distance = 0;
};

class FactMemory {
public:
    FactMemory();
    ~FactMemory();
    FactMemory(const FactMemory&) = delete;
    FactMemory& operator=(const FactMemory&) = delete;

    bool load_csv(const std::string& path, std::string& error);
    size_t size() const;
    const std::vector<FactRecord>& records() const;
    const FactRecord* get(int id) const;

    bool parse_question(const std::string& question, FactQuery& query) const;
    std::vector<int> matching_facts(const std::string& question) const;
    std::vector<RetrievedFact> retrieve(const std::string& question, int top_k);
    std::string compose_answer(const std::string& question) const;
    bool answer_valid(const std::string& question, const std::string& answer) const;

    void attach_to_board(Blackboard& board, bool hot = false) const;
    size_t bare_bytes() const;
    std::string context_summary(const std::string& question) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace scc
