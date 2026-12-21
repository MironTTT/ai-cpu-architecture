#pragma once
// Hand-written SCC circuits. Every circuit has an explicit input, output, and
// side-effect description in the static spec table. The router selects at most
// three circuits per step by priority; this executor applies one.

#include "blackboard.h"
#include "facts.h"
#include "tools.h"
#include "types.h"
#include "verifier.h"

#include <optional>
#include <string>
#include <vector>

namespace scc {

enum class CircuitKind : uint8_t {
    CopyNode = 0,
    BindRole,
    UnbindRole,
    MatchRule,
    ApplyRule,
    CallTool,
    CheckEq,
    Count,
    NextToken,
    Verify,
    PatchAst,
    RetrieveAssoc,
    ComposeAnswer,
};

struct CircuitSpec {
    CircuitKind kind;
    std::string name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<std::string> side_effects;
};

struct CircuitRequest {
    TaskKind task = TaskKind::Logic;
    NodeId focus = kInvalidNode;
    NodeId node = kInvalidNode;
    NodeId other = kInvalidNode;
    std::string role;
    std::string arg;
    bool by_type = false;
    NodeType node_type = NodeType::Concept;
    std::optional<EdgeType> edge_type;
    Direction direction = Direction::Out;
};

struct CircuitResult {
    bool applied = false;
    bool verified = false;
    std::string answer;
    std::string detail;
    std::vector<NodeId> outputs;
};

class CircuitExecutor {
public:
    explicit CircuitExecutor(ToolRunner* tools = nullptr, FactMemory* facts = nullptr);

    const std::vector<CircuitSpec>& specs() const { return specs_; }
    const CircuitSpec& spec(CircuitKind kind) const;

    bool can_apply(CircuitKind kind, const Blackboard& board,
                   const CircuitRequest& request) const;
    CircuitResult apply(CircuitKind kind, Blackboard& board,
                        const CircuitRequest& request) const;

private:
    bool can_copy(const Blackboard&, const CircuitRequest&) const;
    bool can_bind_role(const Blackboard&, const CircuitRequest&) const;
    bool can_unbind_role(const Blackboard&, const CircuitRequest&) const;
    bool can_match_rule(const Blackboard&) const;
    bool can_apply_rule(const Blackboard&) const;
    bool can_call_tool(const Blackboard&, const CircuitRequest&) const;
    bool can_check_eq(const Blackboard&, const CircuitRequest&) const;
    bool can_count(const Blackboard&, const CircuitRequest&) const;
    bool can_next_token(const Blackboard&, const CircuitRequest&) const;
    bool can_verify(const Blackboard&, const CircuitRequest&) const;
    bool can_patch_ast(const Blackboard&, const CircuitRequest&) const;
    bool can_retrieve_assoc(const Blackboard&, const CircuitRequest&) const;
    bool can_compose_answer(const Blackboard&, const CircuitRequest&) const;

    CircuitResult do_copy(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_bind_role(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_unbind_role(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_match_rule(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_apply_rule(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_call_tool(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_check_eq(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_count(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_next_token(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_verify(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_patch_ast(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_retrieve_assoc(Blackboard&, const CircuitRequest&) const;
    CircuitResult do_compose_answer(Blackboard&, const CircuitRequest&) const;

    ToolRunner* tools_ = nullptr;
    FactMemory* facts_ = nullptr;
    Verifier verifier_;
    std::vector<CircuitSpec> specs_;
};

const char* circuit_name(CircuitKind kind);

}  // namespace scc
