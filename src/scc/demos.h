#pragma once
// Four composition demos: dialogue, logic, a code edit through AST + compiler,
// and fact questions through BARE memory and template answer assembly.

#include "engine.h"
#include "facts.h"
#include "router.h"
#include "types.h"

#include <filesystem>
#include <string>
#include <vector>

namespace scc {

struct DemoTask {
    std::string id;
    TaskKind kind = TaskKind::Logic;
    bool solved = false;
    std::string answer;
    std::string detail;
    std::vector<StepRecord> steps;
    std::vector<std::string> turn_answers;
    double seconds = 0.0;
    size_t max_active_bytes = 0;
    size_t final_active_bytes = 0;
    size_t hot_nodes = 0;
    size_t cold_nodes = 0;
    size_t edges = 0;
};

std::vector<DemoTask> run_demos(const std::filesystem::path& root,
                                const Router* router = nullptr,
                                FactMemory* facts = nullptr);

}  // namespace scc
