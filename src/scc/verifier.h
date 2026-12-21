#pragma once
// Verifiers for the three SCC task families. They read the blackboard and,
// for code, run the existing AST parser on the patched file. The verifier never
// trusts the circuit that produced the candidate answer.

#include "blackboard.h"
#include "facts.h"
#include "tools.h"
#include "types.h"

#include <string>
#include <vector>

namespace scc {

struct VerifyResult {
    bool ok = false;
    std::string answer;
    std::string detail;
    std::vector<std::string> checks;
};

class Verifier {
public:
    explicit Verifier(ToolRunner* tools = nullptr, FactMemory* facts = nullptr)
        : tools_(tools), facts_(facts) {}

    VerifyResult verify(TaskKind task, const Blackboard& board, NodeId focus) const;
    VerifyResult verify_logic(const Blackboard& board, NodeId focus) const;
    VerifyResult verify_dialog(const Blackboard& board, NodeId focus) const;
    VerifyResult verify_code(const Blackboard& board, NodeId focus) const;
    VerifyResult verify_fact(const Blackboard& board, NodeId focus) const;

private:
    ToolRunner* tools_ = nullptr;
    FactMemory* facts_ = nullptr;
};

}  // namespace scc
