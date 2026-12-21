#include "router.h"

#include "logic.h"
#include "protocol.h"

#include <algorithm>
#include <optional>

namespace scc {

namespace {

enum class Condition {
    UnboundRole = 0,
    LogicGoalReached,
    LogicHasInstance,
    LogicRuleAndFact,
    DialogDone,
    DialogCursorReady,
    CodeNeedFind,
    CodeNeedPatch,
    CodeNeedCompile,
    CodeCompileDone,
};

struct RuleRow {
    TaskKind task;
    NodeType active_type;
    int priority;
    CircuitKind circuit;
    const char* description;
    Condition condition;
};

const RuleRow kRows[] = {
    {TaskKind::Logic, NodeType::Goal, 130, CircuitKind::Verify,
     "goal conclusion is present", Condition::LogicGoalReached},
    {TaskKind::Logic, NodeType::Role, 120, CircuitKind::BindRole,
     "unfilled role", Condition::UnboundRole},
    {TaskKind::Logic, NodeType::State, 110, CircuitKind::ApplyRule,
     "rule instance is ready", Condition::LogicHasInstance},
    {TaskKind::Logic, NodeType::Rule, 100, CircuitKind::MatchRule,
     "rule + fact have no matched instance yet", Condition::LogicRuleAndFact},

    {TaskKind::Dialog, NodeType::State, 130, CircuitKind::Verify,
     "end-of-reply token reached", Condition::DialogDone},
    {TaskKind::Dialog, NodeType::Role, 120, CircuitKind::BindRole,
     "unfilled role", Condition::UnboundRole},
    {TaskKind::Dialog, NodeType::Token, 110, CircuitKind::NextToken,
     "cursor is bound and a next token exists", Condition::DialogCursorReady},

    {TaskKind::Code, NodeType::Tool, 130, CircuitKind::Verify,
     "compiler result is present", Condition::CodeCompileDone},
    {TaskKind::Code, NodeType::Goal, 120, CircuitKind::CallTool,
     "AST lookup is needed", Condition::CodeNeedFind},
    {TaskKind::Code, NodeType::Ast, 120, CircuitKind::PatchAst,
     "parsed AST needs the log edit", Condition::CodeNeedPatch},
    {TaskKind::Code, NodeType::Ast, 120, CircuitKind::CallTool,
     "patched AST needs compilation", Condition::CodeNeedCompile},
};

std::optional<std::string> node_text(const Blackboard& board, NodeId id) {
    const Node* node = board.get(id);
    if (node == nullptr) {
        return std::nullopt;
    }
    std::string value;
    if (!value_as_string(node->value, value)) {
        return std::nullopt;
    }
    return value;
}

bool has_state_kind(const Blackboard& board, std::string_view kind) {
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const auto text = node_text(board, id);
        if (text.has_value() && proto::is_kind(*text, kind)) {
            return true;
        }
    }
    return false;
}

bool has_tool(const Blackboard& board, std::string_view tool) {
    for (const NodeId id : board.find_nodes(NodeType::Tool)) {
        const auto text = node_text(board, id);
        if (text.has_value() && proto::get_or(*text, "tool", "") == tool) {
            return true;
        }
    }
    return false;
}

bool has_ast_with_patch(const Blackboard& board, bool patched) {
    for (const NodeId id : board.find_nodes(NodeType::Ast)) {
        const auto text = node_text(board, id);
        if (!text.has_value()) {
            continue;
        }
        if ((proto::get_or(*text, "patched", "0") == "1") == patched) {
            return true;
        }
    }
    return false;
}

bool unbound_role_exists(const Blackboard& board) {
    for (const NodeId id : board.find_nodes(NodeType::Role)) {
        if (board.get_neighbors(id, Direction::In, EdgeType::Role).empty()) {
            return true;
        }
    }
    return false;
}

bool goal_conclusion_present(const Blackboard& board) {
    for (const NodeId goal_id : board.find_nodes(NodeType::Goal)) {
        const auto goal_text = node_text(board, goal_id);
        logic::Atom goal;
        if (!goal_text.has_value() || !logic::parse_query(*goal_text, goal)) {
            continue;
        }
        const std::string wanted = logic::format_atom(goal);
        for (const NodeId fact_id : board.find_nodes(NodeType::Fact)) {
            const auto fact_text = node_text(board, fact_id);
            logic::Atom fact;
            if (fact_text.has_value() && logic::parse_atom(*fact_text, fact) &&
                logic::format_atom(fact) == wanted) {
                return true;
            }
        }
    }
    return false;
}

bool dialog_cursor_ready(const Blackboard& board, NodeId focus) {
    (void)focus;
    bool finished = false;
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const auto text = node_text(board, id);
        if (text.has_value() && proto::is_kind(*text, proto::kDialogDone)) {
            finished = true;
            break;
        }
    }
    if (finished) {
        return false;
    }
    for (const NodeId role_id : board.find_nodes(NodeType::Role)) {
        const auto text = node_text(board, role_id);
        if (!text.has_value() || proto::get_or(*text, proto::kRoleLabel, "") != "cursor") {
            continue;
        }
        const auto targets = board.get_neighbors(role_id, Direction::In, EdgeType::Role);
        if (targets.empty()) {
            continue;
        }
        const Node* target = board.get(targets.front());
        if (target == nullptr || target->type != NodeType::Token) {
            continue;
        }
        for (const NodeId next_id : board.get_neighbors(targets.front(), Direction::Out,
                                                       EdgeType::Next)) {
            const Node* next = board.get(next_id);
            if (next != nullptr && next->type == NodeType::Token) {
                return true;
            }
        }
    }
    return false;
}

bool condition_holds(Condition condition, const Blackboard& board, NodeId focus) {
    switch (condition) {
        case Condition::UnboundRole:
            return unbound_role_exists(board);
        case Condition::LogicGoalReached:
            return goal_conclusion_present(board);
        case Condition::LogicHasInstance:
            return has_state_kind(board, proto::kRuleInstance);
        case Condition::LogicRuleAndFact:
            return !board.find_nodes(NodeType::Rule).empty() &&
                   !board.find_nodes(NodeType::Fact).empty();
        case Condition::DialogDone:
            return has_state_kind(board, proto::kDialogDone);
        case Condition::DialogCursorReady:
            return dialog_cursor_ready(board, focus);
        case Condition::CodeNeedFind:
            return board.find_nodes(NodeType::Ast).empty() && !has_tool(board, "ast.find");
        case Condition::CodeNeedPatch:
            return has_ast_with_patch(board, false) && !has_ast_with_patch(board, true);
        case Condition::CodeNeedCompile:
            return has_ast_with_patch(board, true) && !has_tool(board, "compile");
        case Condition::CodeCompileDone:
            return has_tool(board, "compile");
    }
    return false;
}

}  // namespace

std::vector<RouterCandidate> Router::candidates(const Blackboard& board, TaskKind task,
                                                NodeId focus) const {
    std::vector<RouterCandidate> out;
    for (const RuleRow& row : kRows) {
        if (row.task != task || !condition_holds(row.condition, board, focus)) {
            continue;
        }
        out.push_back(RouterCandidate{row.circuit, row.priority, row.description,
                                      row.active_type});
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const RouterCandidate& a, const RouterCandidate& b) {
                         return a.priority > b.priority;
                     });
    if (out.size() > 3) {
        out.resize(3);
    }
    return out;
}

}  // namespace scc
