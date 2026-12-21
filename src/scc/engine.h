#pragma once
// SCC solve loop: route -> apply one circuit -> repeat until VERIFY or no route.

#include "blackboard.h"
#include "circuits.h"
#include "facts.h"
#include "router.h"
#include "tools.h"
#include "types.h"

#include <string>
#include <vector>

namespace scc {

struct StepRecord {
    size_t index = 0;
    size_t turn = 0;
    CircuitKind circuit = CircuitKind::Verify;
    std::string name;
    std::string condition;
    std::vector<std::string> route;
    std::vector<NodeId> outputs;
    bool verified = false;
    bool answer_present = false;
    std::string detail;
    std::string answer;
    std::string active_type;
    double probability = 0.0;
    size_t active_bytes = 0;
    double milliseconds = 0.0;
};

struct SolveResult {
    bool solved = false;
    std::string answer;
    std::string detail;
    std::vector<StepRecord> steps;
    double seconds = 0.0;
    size_t max_active_bytes = 0;
    size_t final_active_bytes = 0;
    size_t hot_nodes = 0;
    size_t cold_nodes = 0;
    size_t edges = 0;
};

class Engine {
public:
    explicit Engine(Blackboard& board, ToolRunner* tools = nullptr,
                    FactMemory* facts = nullptr, const Router* router = nullptr);

    SolveResult solve(TaskKind task, NodeId focus, size_t max_steps = 64);

    const CircuitExecutor& circuits() const { return circuits_; }

private:
    Blackboard& board_;
    Router owned_router_;
    const Router* router_ = nullptr;
    CircuitExecutor circuits_;
};

}  // namespace scc
