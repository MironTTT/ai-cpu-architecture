#pragma once
// Priority router. It uses only explicit task/active-node rules: no network,
// no learned weights. Each step returns at most three circuits for the engine
// to try in order.

#include "blackboard.h"
#include "circuits.h"
#include "types.h"

#include <string>
#include <vector>

namespace scc {

struct RouterCandidate {
    CircuitKind circuit = CircuitKind::Verify;
    int priority = 0;
    std::string condition;
    NodeType active_type = NodeType::Concept;
};

class Router {
public:
    std::vector<RouterCandidate> candidates(const Blackboard& board, TaskKind task,
                                            NodeId focus) const;
};

}  // namespace scc
