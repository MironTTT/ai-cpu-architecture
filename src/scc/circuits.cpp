#include "circuits.h"

#include "logic.h"
#include "protocol.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <utility>

namespace scc {

namespace {

constexpr const char* kLogStatement = "nodes=%zu inputs=%zu";
constexpr const char* kEosToken = "<eos>";

std::optional<std::string> node_text(const Blackboard& board, NodeId id) {
    const Node* node = board.get(id);
    if (node == nullptr) {
        return std::nullopt;
    }
    std::string text;
    if (!value_as_string(node->value, text)) {
        return std::nullopt;
    }
    return text;
}

std::optional<size_t> parse_size(const std::string& text) {
    try {
        size_t consumed = 0;
        const unsigned long long value = std::stoull(text, &consumed, 10);
        if (consumed != text.size()) {
            return std::nullopt;
        }
        return static_cast<size_t>(value);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<NodeId> parse_id(const std::string& text) {
    try {
        size_t consumed = 0;
        const unsigned long value = std::stoul(text, &consumed, 10);
        if (consumed != text.size() || value > kInvalidNode) {
            return std::nullopt;
        }
        return static_cast<NodeId>(value);
    } catch (...) {
        return std::nullopt;
    }
}

std::vector<NodeId> parse_id_list(const std::string& text) {
    std::vector<NodeId> ids;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string item = text.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) {
            if (const auto id = parse_id(item); id.has_value()) {
                ids.push_back(*id);
            }
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return ids;
}

std::string make_instance_value(NodeId rule_id, const std::vector<NodeId>& fact_ids) {
    std::string out = proto::make_field(proto::kKind, proto::kRuleInstance);
    proto::set(out, "rule", std::to_string(rule_id));
    std::string joined;
    for (size_t i = 0; i < fact_ids.size(); ++i) {
        if (i != 0) {
            joined.push_back(',');
        }
        joined += std::to_string(fact_ids[i]);
    }
    proto::set(out, "facts", joined);
    return out;
}

NodeId find_unbound_role(const Blackboard& board, const std::string& wanted) {
    for (const NodeId id : board.find_nodes(NodeType::Role)) {
        const Node* node = board.get(id);
        if (node == nullptr) {
            continue;
        }
        const auto value = node_text(board, id);
        if (!value.has_value()) {
            continue;
        }
        if (!wanted.empty() && proto::get_or(*value, proto::kRoleLabel, "") != wanted) {
            continue;
        }
        if (board.get_neighbors(id, Direction::In, EdgeType::Role).empty()) {
            return id;
        }
    }
    return kInvalidNode;
}

NodeId find_bound_role(const Blackboard& board, const std::string& wanted) {
    NodeId fallback = kInvalidNode;
    for (const NodeId id : board.find_nodes(NodeType::Role)) {
        const auto value = node_text(board, id);
        if (!value.has_value()) {
            continue;
        }
        const std::string label = proto::get_or(*value, proto::kRoleLabel, "");
        if (!wanted.empty() && label != wanted) {
            continue;
        }
        if (board.get_neighbors(id, Direction::In, EdgeType::Role).empty()) {
            continue;
        }
        if (wanted.empty() && label == "cursor") {
            return id;
        }
        if (fallback == kInvalidNode) {
            fallback = id;
        }
    }
    return fallback;
}

NodeId find_role_for_unbind(const Blackboard& board, const CircuitRequest& request) {
    if (request.node != kInvalidNode) {
        const Node* node = board.get(request.node);
        if (node != nullptr && node->type == NodeType::Role) {
            return request.node;
        }
    }
    for (const NodeId id : board.find_nodes(NodeType::Role)) {
        const auto value = node_text(board, id);
        if (!value.has_value()) {
            continue;
        }
        if (!request.role.empty() &&
            proto::get_or(*value, proto::kRoleLabel, "") != request.role) {
            continue;
        }
        if (!board.get_neighbors(id, Direction::In, EdgeType::Role).empty()) {
            return id;
        }
    }
    return kInvalidNode;
}

NodeId find_concept_or_create(Blackboard& board, const std::string& value) {
    for (const NodeId id : board.find_nodes(NodeType::Concept)) {
        const auto text = node_text(board, id);
        if (text.has_value() && *text == value) {
            return id;
        }
    }
    return board.add_string_node(NodeType::Concept, value);
}

NodeId find_state_kind(const Blackboard& board, const std::string& kind) {
    NodeId found = kInvalidNode;
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const auto value = node_text(board, id);
        if (value.has_value() && proto::is_kind(*value, kind)) {
            found = id;
        }
    }
    return found;
}

NodeId find_question_node(const Blackboard& board, NodeId focus) {
    const Node* focused = board.get(focus);
    if (focused != nullptr && focused->type == NodeType::Question) {
        return focus;
    }
    for (const NodeId id : board.find_nodes(NodeType::Question)) {
        return id;
    }
    return kInvalidNode;
}

std::optional<std::string> question_text(const Blackboard& board, NodeId focus) {
    return node_text(board, find_question_node(board, focus));
}

NodeId find_fact_node(const Blackboard& board, int fact_id) {
    for (const NodeId id : board.find_nodes(NodeType::Fact)) {
        const auto text = node_text(board, id);
        if (!text.has_value()) {
            continue;
        }
        const auto parsed = parse_id(proto::get_or(*text, "fact_id", ""));
        if (parsed.has_value() && static_cast<int>(*parsed) == fact_id) {
            return id;
        }
    }
    return kInvalidNode;
}

bool has_tool(const Blackboard& board, const std::string& tool) {
    for (const NodeId id : board.find_nodes(NodeType::Tool)) {
        const auto value = node_text(board, id);
        if (value.has_value() && proto::get_or(*value, "tool", "") == tool) {
            return true;
        }
    }
    return false;
}

std::optional<NodeId> find_patched_ast(const Blackboard& board) {
    std::optional<NodeId> found;
    for (const NodeId id : board.find_nodes(NodeType::Ast)) {
        const auto value = node_text(board, id);
        if (value.has_value() && proto::get_or(*value, "patched", "0") == "1") {
            found = id;
        }
    }
    return found;
}

std::optional<NodeId> find_unpatched_ast(const Blackboard& board) {
    for (const NodeId id : board.find_nodes(NodeType::Ast)) {
        const auto value = node_text(board, id);
        if (value.has_value() && proto::get_or(*value, "patched", "0") != "1") {
            return id;
        }
    }
    return std::nullopt;
}

std::optional<NodeId> find_code_state(const Blackboard& board) {
    const NodeId id = find_state_kind(board, std::string(proto::kCodeTask));
    if (id == kInvalidNode) {
        return std::nullopt;
    }
    return id;
}

struct RuleNode {
    NodeId id;
    logic::Rule rule;
};

struct FactNode {
    NodeId id;
    logic::Atom atom;
};

struct MatchCandidate {
    NodeId rule_id;
    std::vector<NodeId> fact_ids;
    logic::Substitution subst;
};

std::vector<MatchCandidate> rule_matches(const Blackboard& board) {
    std::vector<RuleNode> rules;
    for (const NodeId id : board.find_nodes(NodeType::Rule)) {
        const auto text = node_text(board, id);
        logic::Rule rule;
        if (text.has_value() && logic::parse_rule(*text, rule)) {
            rules.push_back(RuleNode{id, std::move(rule)});
        }
    }
    std::vector<FactNode> facts;
    for (const NodeId id : board.find_nodes(NodeType::Fact)) {
        const auto text = node_text(board, id);
        logic::Atom atom;
        if (text.has_value() && logic::parse_atom(*text, atom)) {
            facts.push_back(FactNode{id, std::move(atom)});
        }
    }
    std::vector<logic::Atom> fact_atoms;
    fact_atoms.reserve(facts.size());
    for (const FactNode& fact : facts) {
        fact_atoms.push_back(fact.atom);
    }

    std::set<std::string> existing;
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const auto value = node_text(board, id);
        if (value.has_value() && proto::is_kind(*value, proto::kRuleInstance)) {
            existing.insert(*value);
        }
    }

    std::vector<MatchCandidate> candidates;
    std::set<std::string> queued = existing;
    for (const RuleNode& rule : rules) {
        std::vector<logic::BodyMatch> matches;
        logic::match_body(rule.rule, fact_atoms, matches);
        for (const logic::BodyMatch& match : matches) {
            std::vector<NodeId> fact_ids;
            for (const size_t index : match.fact_indices) {
                if (index < facts.size()) {
                    fact_ids.push_back(facts[index].id);
                }
            }
            if (fact_ids.size() != rule.rule.body.size()) {
                continue;
            }
            const std::string value = make_instance_value(rule.id, fact_ids);
            if (!queued.insert(value).second) {
                continue;
            }
            candidates.push_back(MatchCandidate{rule.id, fact_ids, match.subst});
        }
    }
    return candidates;
}

struct RuleInstance {
    NodeId state_id;
    NodeId rule_id;
    std::vector<NodeId> fact_ids;
};

std::vector<RuleInstance> rule_instances(const Blackboard& board) {
    std::vector<RuleInstance> out;
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const auto value = node_text(board, id);
        if (!value.has_value() || !proto::is_kind(*value, proto::kRuleInstance)) {
            continue;
        }
        const auto rule = parse_id(proto::get_or(*value, "rule", ""));
        if (!rule.has_value()) {
            continue;
        }
        out.push_back(RuleInstance{id, *rule, parse_id_list(proto::get_or(*value, "facts", ""))});
    }
    return out;
}

bool derive_from_instance(const Blackboard& board, const RuleInstance& instance,
                          std::string& derived) {
    const Node* rule_node = board.get(instance.rule_id);
    if (rule_node == nullptr || rule_node->type != NodeType::Rule) {
        return false;
    }
    const auto rule_text = node_text(board, instance.rule_id);
    logic::Rule rule;
    if (!rule_text.has_value() || !logic::parse_rule(*rule_text, rule)) {
        return false;
    }
    logic::Substitution subst;
    for (const NodeId role_id : board.get_neighbors(instance.state_id, Direction::Out,
                                                    EdgeType::Next)) {
        const Node* role_node = board.get(role_id);
        if (role_node == nullptr || role_node->type != NodeType::Role) {
            continue;
        }
        const auto role_value = node_text(board, role_id);
        if (!role_value.has_value()) {
            return false;
        }
        const std::string label = proto::get_or(*role_value, proto::kRoleLabel, "");
        if (label.empty()) {
            return false;
        }
        const auto targets = board.get_neighbors(role_id, Direction::In, EdgeType::Role);
        if (targets.empty()) {
            return false;
        }
        const auto target_text = node_text(board, targets.front());
        if (!target_text.has_value()) {
            return false;
        }
        subst[label] = *target_text;
    }
    if (!logic::all_variables_bound(rule, subst)) {
        return false;
    }
    logic::Atom head;
    if (!logic::apply_substitution(rule.head, subst, head)) {
        return false;
    }
    derived = logic::format_atom(head);
    return true;
}

bool fact_exists(const Blackboard& board, const std::string& value) {
    for (const NodeId id : board.find_nodes(NodeType::Fact)) {
        const auto text = node_text(board, id);
        if (text.has_value() && *text == value) {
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

std::string read_file(const std::filesystem::path& path, bool& ok) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        ok = false;
        return {};
    }
    std::string data((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
    ok = true;
    return data;
}

bool write_file(const std::filesystem::path& path, const std::string& data) {
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(data.data(), static_cast<std::streamsize>(data.size()));
    return output.good();
}

std::optional<NodeId> next_token_node(const Blackboard& board, NodeId current) {
    for (const NodeId id : board.get_neighbors(current, Direction::Out, EdgeType::Next)) {
        const Node* node = board.get(id);
        if (node != nullptr && node->type == NodeType::Token) {
            return id;
        }
    }
    return std::nullopt;
}

NodeId last_answer_node(const Blackboard& board) {
    NodeId found = kInvalidNode;
    for (const NodeId id : board.find_nodes(NodeType::Answer)) {
        found = id;
    }
    return found;
}

}  // namespace

const char* circuit_name(CircuitKind kind) {
    switch (kind) {
        case CircuitKind::CopyNode: return "COPY_NODE";
        case CircuitKind::BindRole: return "BIND_ROLE";
        case CircuitKind::UnbindRole: return "UNBIND_ROLE";
        case CircuitKind::MatchRule: return "MATCH_RULE";
        case CircuitKind::ApplyRule: return "APPLY_RULE";
        case CircuitKind::CallTool: return "CALL_TOOL";
        case CircuitKind::CheckEq: return "CHECK_EQ";
        case CircuitKind::Count: return "COUNT";
        case CircuitKind::NextToken: return "NEXT_TOKEN";
        case CircuitKind::Verify: return "VERIFY";
        case CircuitKind::PatchAst: return "PATCH_AST";
        case CircuitKind::RetrieveAssoc: return "RETRIEVE_ASSOC";
        case CircuitKind::ComposeAnswer: return "COMPOSE_ANSWER";
    }
    return "UNKNOWN";
}

CircuitExecutor::CircuitExecutor(ToolRunner* tools, FactMemory* facts)
    : tools_(tools), facts_(facts), verifier_(tools, facts) {
    specs_ = {
        {CircuitKind::CopyNode, "COPY_NODE",
         {"source node"}, {"new node with copied value"},
         {"equals edge from the copy to the source"}},
        {CircuitKind::BindRole, "BIND_ROLE",
         {"unbound role node", "target node or target value"},
         {"role edge target -> role"},
         {"promotes the role and target into the hot pool"}},
        {CircuitKind::UnbindRole, "UNBIND_ROLE",
         {"bound role node"}, {"role edges removed"},
         {"touches only the role's incoming bindings"}},
        {CircuitKind::MatchRule, "MATCH_RULE",
         {"rule node", "fact nodes"}, {"rule-instance state", "role nodes"},
         {"one role node per rule variable; hot-pool promotion"}},
        {CircuitKind::ApplyRule, "APPLY_RULE",
         {"rule instance with bound roles", "rule node"},
         {"derived fact node"}, {"calls edge rule -> derived fact"}},
        {CircuitKind::CallTool, "CALL_TOOL",
         {"code_task state", "AST node for compile"},
         {"tool result node", "AST node for ast.find"},
         {"runs existing AST parser or compiler in a subprocess"}},
        {CircuitKind::CheckEq, "CHECK_EQ",
         {"two nodes"}, {"check_eq state with equal=0/1"},
         {"no file or process side effect"}},
        {CircuitKind::Count, "COUNT",
         {"node or node type"}, {"concept node with decimal count"},
         {"none"}},
        {CircuitKind::NextToken, "NEXT_TOKEN",
         {"bound role cursor", "token chain"}, {"answer token text", "EOS state"},
         {"advances the role edge along next edges"}},
        {CircuitKind::Verify, "VERIFY",
         {"goal, candidate answer, rule/fact/tool evidence"},
         {"answer node and verified state on success"},
         {"logic chainer, dialogue template check, or AST check + compiler result"}},
        {CircuitKind::PatchAst, "PATCH_AST",
         {"unpatched AST node", "source file"}, {"patched AST node", "patched file"},
         {"writes results/scc/code/patched/<file> and adds <cstdio> when needed"}},
        {CircuitKind::RetrieveAssoc, "RETRIEVE_ASSOC",
         {"question node", "BARE fact memory"}, {"facts_retrieved state", "top-k fact nodes"},
         {"queries BARE fuzzy memory by the current question context and promotes retrieved facts"}},
        {CircuitKind::ComposeAnswer, "COMPOSE_ANSWER",
         {"facts_verified state", "retrieved facts", "question node"}, {"answer node"},
         {"assembles an English sentence from the matching fact records"}},
    };
}

const CircuitSpec& CircuitExecutor::spec(CircuitKind kind) const {
    for (const CircuitSpec& item : specs_) {
        if (item.kind == kind) {
            return item;
        }
    }
    return specs_.front();
}

bool CircuitExecutor::can_apply(CircuitKind kind, const Blackboard& board,
                                const CircuitRequest& request) const {
    switch (kind) {
        case CircuitKind::CopyNode: return can_copy(board, request);
        case CircuitKind::BindRole: return can_bind_role(board, request);
        case CircuitKind::UnbindRole: return can_unbind_role(board, request);
        case CircuitKind::MatchRule: return can_match_rule(board);
        case CircuitKind::ApplyRule: return can_apply_rule(board);
        case CircuitKind::CallTool: return can_call_tool(board, request);
        case CircuitKind::CheckEq: return can_check_eq(board, request);
        case CircuitKind::Count: return can_count(board, request);
        case CircuitKind::NextToken: return can_next_token(board, request);
        case CircuitKind::Verify: return can_verify(board, request);
        case CircuitKind::PatchAst: return can_patch_ast(board, request);
        case CircuitKind::RetrieveAssoc: return can_retrieve_assoc(board, request);
        case CircuitKind::ComposeAnswer: return can_compose_answer(board, request);
    }
    return false;
}

CircuitResult CircuitExecutor::apply(CircuitKind kind, Blackboard& board,
                                     const CircuitRequest& request) const {
    switch (kind) {
        case CircuitKind::CopyNode: return do_copy(board, request);
        case CircuitKind::BindRole: return do_bind_role(board, request);
        case CircuitKind::UnbindRole: return do_unbind_role(board, request);
        case CircuitKind::MatchRule: return do_match_rule(board, request);
        case CircuitKind::ApplyRule: return do_apply_rule(board, request);
        case CircuitKind::CallTool: return do_call_tool(board, request);
        case CircuitKind::CheckEq: return do_check_eq(board, request);
        case CircuitKind::Count: return do_count(board, request);
        case CircuitKind::NextToken: return do_next_token(board, request);
        case CircuitKind::Verify: return do_verify(board, request);
        case CircuitKind::PatchAst: return do_patch_ast(board, request);
        case CircuitKind::RetrieveAssoc: return do_retrieve_assoc(board, request);
        case CircuitKind::ComposeAnswer: return do_compose_answer(board, request);
    }
    return CircuitResult{};
}

bool CircuitExecutor::can_copy(const Blackboard& board, const CircuitRequest& request) const {
    const NodeId source = request.node != kInvalidNode ? request.node : request.focus;
    return board.contains(source);
}

CircuitResult CircuitExecutor::do_copy(Blackboard& board, const CircuitRequest& request) const {
    CircuitResult result;
    const NodeId source = request.node != kInvalidNode ? request.node : request.focus;
    const Node* node = board.get(source);
    if (node == nullptr) {
        return result;
    }
    const NodeId copy = board.add_node(node->type, node->value);
    board.add_edge(copy, source, EdgeType::Equals);
    board.mark_hot(source);
    result.applied = true;
    result.outputs.push_back(copy);
    result.detail = "copied node " + std::to_string(source) + " to " +
                    std::to_string(copy);
    return result;
}

bool CircuitExecutor::can_bind_role(const Blackboard& board,
                                    const CircuitRequest& request) const {
    const NodeId role = find_unbound_role(board, request.role);
    if (role == kInvalidNode) {
        return false;
    }
    if (request.node != kInvalidNode) {
        return board.contains(request.node);
    }
    const auto value = node_text(board, role);
    if (value.has_value() && proto::has(*value, proto::kRoleCandidate)) {
        return true;
    }
    return request.focus != kInvalidNode && board.contains(request.focus);
}

CircuitResult CircuitExecutor::do_bind_role(Blackboard& board,
                                            const CircuitRequest& request) const {
    CircuitResult result;
    const NodeId role = find_unbound_role(board, request.role);
    if (role == kInvalidNode) {
        return result;
    }
    NodeId target = request.node;
    bool target_reported = false;
    if (target == kInvalidNode) {
        const auto role_value = node_text(board, role);
        const std::string candidate = role_value.has_value()
            ? proto::get_or(*role_value, proto::kRoleCandidate, "")
            : std::string();
        if (!candidate.empty()) {
            target = find_concept_or_create(board, candidate);
            result.outputs.push_back(target);
            target_reported = true;
        } else if (request.focus != kInvalidNode) {
            target = request.focus;
        }
    }
    if (target == kInvalidNode || !board.contains(target)) {
        return result;
    }
    if (board.add_edge(target, role, EdgeType::Role) == kInvalidEdge) {
        return result;
    }
    board.mark_hot(role);
    board.mark_hot(target);
    result.applied = true;
    result.outputs.push_back(role);
    if (!target_reported) {
        result.outputs.push_back(target);
    }
    result.detail = "bound role " + std::to_string(role) + " to node " +
                    std::to_string(target);
    return result;
}

bool CircuitExecutor::can_unbind_role(const Blackboard& board,
                                      const CircuitRequest& request) const {
    return find_role_for_unbind(board, request) != kInvalidNode;
}

CircuitResult CircuitExecutor::do_unbind_role(Blackboard& board,
                                              const CircuitRequest& request) const {
    CircuitResult result;
    const NodeId role = find_role_for_unbind(board, request);
    if (role == kInvalidNode) {
        return result;
    }
    int removed = 0;
    for (const NodeId target : board.get_neighbors(role, Direction::In, EdgeType::Role)) {
        if (board.remove_edge(target, role, EdgeType::Role)) {
            ++removed;
        }
    }
    if (removed == 0) {
        return result;
    }
    board.mark_hot(role);
    result.applied = true;
    result.outputs.push_back(role);
    result.detail = "removed " + std::to_string(removed) + " role binding(s)";
    return result;
}

bool CircuitExecutor::can_match_rule(const Blackboard& board) const {
    return !rule_matches(board).empty();
}

CircuitResult CircuitExecutor::do_match_rule(Blackboard& board,
                                             const CircuitRequest&) const {
    CircuitResult result;
    const std::vector<MatchCandidate> candidates = rule_matches(board);
    if (candidates.empty()) {
        return result;
    }
    for (const MatchCandidate& candidate : candidates) {
        const Node* rule_node = board.get(candidate.rule_id);
        if (rule_node == nullptr) {
            continue;
        }
        const auto rule_text = node_text(board, candidate.rule_id);
        logic::Rule rule;
        if (!rule_text.has_value() || !logic::parse_rule(*rule_text, rule)) {
            continue;
        }
        const NodeId state = board.add_string_node(
            NodeType::State, make_instance_value(candidate.rule_id, candidate.fact_ids));
        std::vector<std::string> variables;
        logic::collect_variables(rule, variables);
        for (const std::string& variable : variables) {
            std::string role_value = proto::make_field(proto::kRoleLabel, variable);
            const auto bound = candidate.subst.find(variable);
            if (bound != candidate.subst.end()) {
                proto::set(role_value, proto::kRoleCandidate, bound->second);
            }
            const NodeId role = board.add_string_node(NodeType::Role, role_value);
            board.add_edge(state, role, EdgeType::Next);
            result.outputs.push_back(role);
            board.mark_hot(role);
        }
        board.mark_hot(candidate.rule_id);
        for (const NodeId fact_id : candidate.fact_ids) {
            board.mark_hot(fact_id);
        }
        board.mark_hot(state);
        result.outputs.push_back(state);
    }
    result.applied = !result.outputs.empty();
    result.detail = "created " + std::to_string(result.outputs.size()) +
                    " match artifact(s)";
    return result;
}

bool CircuitExecutor::can_apply_rule(const Blackboard& board) const {
    for (const RuleInstance& instance : rule_instances(board)) {
        std::string derived;
        if (derive_from_instance(board, instance, derived) && !fact_exists(board, derived)) {
            return true;
        }
    }
    return false;
}

CircuitResult CircuitExecutor::do_apply_rule(Blackboard& board,
                                             const CircuitRequest&) const {
    CircuitResult result;
    for (const RuleInstance& instance : rule_instances(board)) {
        std::string derived;
        if (!derive_from_instance(board, instance, derived)) {
            continue;
        }
        if (fact_exists(board, derived)) {
            continue;
        }
        const NodeId fact = board.add_string_node(NodeType::Fact, derived);
        board.add_edge(instance.rule_id, fact, EdgeType::Calls);
        board.mark_hot(instance.rule_id);
        board.mark_hot(fact);
        result.applied = true;
        result.outputs.push_back(fact);
        result.detail = "derived " + derived;
        return result;
    }
    return result;
}

bool CircuitExecutor::can_call_tool(const Blackboard& board,
                                    const CircuitRequest& request) const {
    if (request.task != TaskKind::Code || tools_ == nullptr || !find_code_state(board).has_value()) {
        return false;
    }
    const bool has_ast = !board.find_nodes(NodeType::Ast).empty();
    const bool patched = find_patched_ast(board).has_value();
    const bool found = has_tool(board, "ast.find");
    const bool compiled = has_tool(board, "compile");
    if (!has_ast && !found) {
        return true;
    }
    return patched && !compiled;
}

CircuitResult CircuitExecutor::do_call_tool(Blackboard& board,
                                            const CircuitRequest& request) const {
    CircuitResult result;
    if (!can_call_tool(board, request)) {
        return result;
    }
    const auto code_state = find_code_state(board);
    if (!code_state.has_value()) {
        return result;
    }
    const auto code_text = node_text(board, *code_state);
    if (!code_text.has_value()) {
        return result;
    }

    if (board.find_nodes(NodeType::Ast).empty()) {
        const std::string file = proto::get_or(*code_text, "file", "");
        const std::string target = proto::get_or(*code_text, "target", "");
        if (file.empty() || target.empty()) {
            return result;
        }
        ToolResult tool = tools_->ast_find(file, target);
        std::string output = tool.output;
        if (output.empty()) {
            output = "ok=0\nerror=empty tool output";
        }
        proto::set(output, "tool", "ast.find");
        const NodeId tool_node = board.add_string_node(NodeType::Tool, output);
        result.outputs.push_back(tool_node);
        board.mark_hot(*code_state);
        if (proto::get_or(output, "ok", "0") == "1") {
            const NodeId ast = board.add_string_node(NodeType::Ast, tool.output);
            result.outputs.push_back(ast);
        }
        result.applied = true;
        result.detail = "ast.find ok=" + proto::get_or(output, "ok", "0");
        if (proto::get_or(output, "ok", "0") != "1") {
            result.detail += " error=" + proto::get_or(output, "error", "unknown");
        }
        return result;
    }

    const auto patched_ast = find_patched_ast(board);
    if (!patched_ast.has_value()) {
        return result;
    }
    const auto ast_text = node_text(board, *patched_ast);
    if (!ast_text.has_value()) {
        return result;
    }
    const std::string file = proto::get_or(*ast_text, "patched_file", "");
    const std::string target = proto::get_or(*ast_text, "target", "");
    if (file.empty() || target.empty()) {
        return result;
    }
    ToolResult tool = tools_->compile(file, target + "-log");
    std::string output = tool.output;
    if (output.empty()) {
        output = "ok=0\nerror=empty tool output";
    }
    proto::set(output, "tool", "compile");
    const NodeId tool_node = board.add_string_node(NodeType::Tool, output);
    board.mark_hot(*patched_ast);
    result.applied = true;
    result.outputs.push_back(tool_node);
    result.detail = "compile ok=" + proto::get_or(output, "ok", "0") +
                    " compiled=" + proto::get_or(output, "compiled", "0");
    return result;
}

bool CircuitExecutor::can_check_eq(const Blackboard& board,
                                   const CircuitRequest& request) const {
    const NodeId left = request.node != kInvalidNode ? request.node : request.focus;
    return left != kInvalidNode && request.other != kInvalidNode &&
           board.contains(left) && board.contains(request.other);
}

CircuitResult CircuitExecutor::do_check_eq(Blackboard& board,
                                           const CircuitRequest& request) const {
    CircuitResult result;
    const NodeId left = request.node != kInvalidNode ? request.node : request.focus;
    const Node* a = board.get(left);
    const Node* b = board.get(request.other);
    if (a == nullptr || b == nullptr) {
        return result;
    }
    const bool equal = a->type == b->type && a->value == b->value;
    std::string value = proto::make_field(proto::kKind, "check_eq");
    proto::set(value, "a", std::to_string(left));
    proto::set(value, "b", std::to_string(request.other));
    proto::set(value, "equal", equal ? "1" : "0");
    const NodeId state = board.add_string_node(NodeType::State, value);
    board.mark_hot(left);
    board.mark_hot(request.other);
    result.applied = true;
    result.outputs.push_back(state);
    result.detail = std::string("equal=") + (equal ? "1" : "0");
    return result;
}

bool CircuitExecutor::can_count(const Blackboard& board,
                                const CircuitRequest& request) const {
    if (request.by_type) {
        return true;
    }
    const NodeId target = request.node != kInvalidNode ? request.node : request.focus;
    return target != kInvalidNode && board.contains(target);
}

CircuitResult CircuitExecutor::do_count(Blackboard& board,
                                        const CircuitRequest& request) const {
    CircuitResult result;
    size_t count = 0;
    if (request.by_type) {
        count = board.find_nodes(request.node_type).size();
    } else {
        const NodeId target = request.node != kInvalidNode ? request.node : request.focus;
        if (target == kInvalidNode) {
            return result;
        }
        const auto neighbors = board.get_neighbors(target, request.direction, request.edge_type);
        count = neighbors.size();
        board.mark_hot(target);
    }
    const NodeId output = board.add_string_node(NodeType::Concept, std::to_string(count));
    result.applied = true;
    result.outputs.push_back(output);
    result.detail = "count=" + std::to_string(count);
    return result;
}

NodeId find_cursor_role(const Blackboard& board, const CircuitRequest& request) {
    if (request.node != kInvalidNode) {
        const Node* node = board.get(request.node);
        if (node != nullptr && node->type == NodeType::Role) {
            return request.node;
        }
    }
    return find_bound_role(board, request.role);
}

bool CircuitExecutor::can_next_token(const Blackboard& board,
                                     const CircuitRequest& request) const {
    const NodeId role = find_cursor_role(board, request);
    if (role == kInvalidNode) {
        return false;
    }
    const auto targets = board.get_neighbors(role, Direction::In, EdgeType::Role);
    if (targets.empty()) {
        return false;
    }
    const Node* current = board.get(targets.front());
    if (current == nullptr || current->type != NodeType::Token) {
        return false;
    }
    const auto next = next_token_node(board, targets.front());
    if (!next.has_value()) {
        return false;
    }
    const auto value = node_text(board, *next);
    if (value.has_value() && *value == kEosToken &&
        find_state_kind(board, std::string(proto::kDialogDone)) != kInvalidNode) {
        return false;
    }
    return true;
}

CircuitResult CircuitExecutor::do_next_token(Blackboard& board,
                                             const CircuitRequest& request) const {
    CircuitResult result;
    const NodeId role = find_cursor_role(board, request);
    if (role == kInvalidNode) {
        return result;
    }
    const auto targets = board.get_neighbors(role, Direction::In, EdgeType::Role);
    if (targets.empty()) {
        return result;
    }
    const NodeId current = targets.front();
    const auto next = next_token_node(board, current);
    if (!next.has_value()) {
        return result;
    }
    const auto token = node_text(board, *next);
    if (!token.has_value()) {
        return result;
    }

    board.mark_hot(role);
    board.mark_hot(current);
    board.mark_hot(*next);
    if (*token == kEosToken) {
        board.remove_edge(current, role, EdgeType::Role);
        board.add_edge(*next, role, EdgeType::Role);
        std::string value = proto::make_field(proto::kKind, proto::kDialogDone);
        if (request.focus != kInvalidNode) {
            proto::set(value, "user", std::to_string(request.focus));
        }
        const NodeId state = board.add_string_node(NodeType::State, value);
        result.applied = true;
        result.outputs.push_back(state);
        result.detail = "end of reply";
        return result;
    }

    std::string answer_text = *token;
    NodeId answer = last_answer_node(board);
    if (answer != kInvalidNode) {
        auto existing = node_text(board, answer);
        if (!existing.has_value()) {
            return result;
        }
        answer_text = *existing + *token;
        board.set_value(answer, Value{answer_text});
    } else {
        answer = board.add_string_node(NodeType::Answer, answer_text);
    }
    board.remove_edge(current, role, EdgeType::Role);
    board.add_edge(*next, role, EdgeType::Role);
    board.mark_hot(answer);
    result.applied = true;
    result.outputs.push_back(answer);
    result.detail = "token=" + *token;
    return result;
}

bool CircuitExecutor::can_verify(const Blackboard& board,
                                 const CircuitRequest& request) const {
    if (request.task == TaskKind::Dialog) {
        return find_state_kind(board, std::string(proto::kDialogDone)) != kInvalidNode &&
               last_answer_node(board) != kInvalidNode;
    }
    if (request.task == TaskKind::Logic) {
        return goal_conclusion_present(board);
    }
    if (request.task == TaskKind::Code) {
        return find_patched_ast(board).has_value() && has_tool(board, "compile");
    }
    if (request.task == TaskKind::Fact) {
        if (facts_ == nullptr || find_question_node(board, request.focus) == kInvalidNode ||
            find_state_kind(board, std::string(proto::kFactsRetrieved)) == kInvalidNode) {
            return false;
        }
        const bool evidence_present =
            find_state_kind(board, std::string(proto::kFactsVerified)) != kInvalidNode;
        const bool answer_present = last_answer_node(board) != kInvalidNode;
        return answer_present ? evidence_present : !evidence_present;
    }
    return false;
}

CircuitResult CircuitExecutor::do_verify(Blackboard& board,
                                         const CircuitRequest& request) const {
    CircuitResult result;
    const VerifyResult verified = verifier_.verify(request.task, board, request.focus);
    result.applied = true;
    result.verified = verified.ok;
    result.answer = verified.answer;
    result.detail = verified.detail;
    if (!verified.ok) {
        return result;
    }

    const bool fact_evidence =
        request.task == TaskKind::Fact && verified.answer.empty();
    if (request.task != TaskKind::Dialog && !verified.answer.empty() &&
        last_answer_node(board) == kInvalidNode) {
        const NodeId answer = board.add_string_node(NodeType::Answer, verified.answer);
        result.outputs.push_back(answer);
    }
    std::string checks;
    for (size_t i = 0; i < verified.checks.size(); ++i) {
        if (i != 0) {
            checks.push_back(',');
        }
        checks += verified.checks[i];
    }
    std::string value = proto::make_field(
        proto::kKind, fact_evidence ? proto::kFactsVerified : proto::kVerified);
    proto::set(value, "task", to_string(request.task));
    proto::set(value, "checks", checks);
    if (fact_evidence) {
        const auto question = question_text(board, request.focus);
        if (question.has_value()) {
            proto::set(value, "question", std::to_string(find_question_node(board, request.focus)));
        }
    }
    const NodeId state = board.add_string_node(NodeType::State, value);
    result.outputs.push_back(state);
    return result;
}

bool CircuitExecutor::can_patch_ast(const Blackboard& board,
                                    const CircuitRequest& request) const {
    if (tools_ == nullptr || !find_code_state(board).has_value()) {
        return false;
    }
    if (request.node != kInvalidNode && board.contains(request.node)) {
        const auto value = node_text(board, request.node);
        return value.has_value() && proto::get_or(*value, "patched", "0") != "1";
    }
    return find_unpatched_ast(board).has_value();
}

CircuitResult CircuitExecutor::do_patch_ast(Blackboard& board,
                                            const CircuitRequest& request) const {
    CircuitResult result;
    if (!can_patch_ast(board, request)) {
        return result;
    }
    NodeId ast_id = request.node;
    if (ast_id == kInvalidNode || !board.contains(ast_id)) {
        const auto found = find_unpatched_ast(board);
        if (!found.has_value()) {
            return result;
        }
        ast_id = *found;
    }
    auto ast_text = node_text(board, ast_id);
    if (!ast_text.has_value()) {
        return result;
    }
    const std::string file = proto::get_or(*ast_text, "file", "");
    const std::string target = proto::get_or(*ast_text, "target", "");
    const auto body_open = parse_size(proto::get_or(*ast_text, "body_open", ""));
    if (file.empty() || target.empty() || !body_open.has_value() || tools_ == nullptr) {
        return result;
    }
    const std::filesystem::path root = tools_->root();
    const std::filesystem::path source_path = root / file;
    bool ok = false;
    std::string source = read_file(source_path, ok);
    if (!ok || *body_open >= source.size() || source[*body_open] != '{') {
        return result;
    }

    bool inserted_log = false;
    if (proto::get_or(*ast_text, "has_log", "0") != "1") {
        const std::string log =
            "    std::fprintf(stderr, \"" + target + " " + kLogStatement +
            "\\n\", g.nodes.size(), g.inputs.size());";
        const size_t at = *body_open + 1;
        std::string insertion = "\n" + log;
        if (at < source.size() && source[at] != '\n' && source[at] != '\r') {
            insertion.push_back('\n');
        }
        source.insert(at, insertion);
        inserted_log = true;
    }

    bool added_include = false;
    if (source.find("#include <cstdio>") == std::string::npos &&
        source.find("#include <stdio.h>") == std::string::npos) {
        const size_t pragma = source.find("#pragma once");
        size_t at = 0;
        if (pragma != std::string::npos) {
            const size_t line_end = source.find('\n', pragma);
            at = line_end == std::string::npos ? source.size() : line_end + 1;
        }
        source.insert(at, "#include <cstdio>\n");
        added_include = true;
    }

    const std::filesystem::path patched_rel =
        std::filesystem::path("results") / "scc" / "code" / "patched" /
        source_path.filename();
    if (!write_file(root / patched_rel, source)) {
        return result;
    }

    proto::set(*ast_text, "patched", "1");
    proto::set(*ast_text, "patched_file", patched_rel.generic_string());
    proto::set(*ast_text, "log_inserted", inserted_log ? "1" : "0");
    proto::set(*ast_text, "has_log", "1");
    proto::set(*ast_text, "include_added", added_include ? "1" : "0");
    board.set_value(ast_id, Value{*ast_text});
    board.mark_hot(ast_id);
    result.applied = true;
    result.outputs.push_back(ast_id);
    result.detail = "patched " + patched_rel.generic_string();
    return result;
}

bool CircuitExecutor::can_retrieve_assoc(const Blackboard& board,
                                         const CircuitRequest& request) const {
    if (request.task != TaskKind::Fact || facts_ == nullptr) {
        return false;
    }
    if (!question_text(board, request.focus).has_value()) {
        return false;
    }
    return find_state_kind(board, std::string(proto::kFactsRetrieved)) == kInvalidNode;
}

CircuitResult CircuitExecutor::do_retrieve_assoc(Blackboard& board,
                                                 const CircuitRequest& request) const {
    CircuitResult result;
    if (!can_retrieve_assoc(board, request)) {
        return result;
    }
    const NodeId question_id = find_question_node(board, request.focus);
    const auto question = question_text(board, request.focus);
    if (!question.has_value()) {
        return result;
    }
    constexpr int kTopK = 8;
    const std::vector<RetrievedFact> retrieved = facts_->retrieve(*question, kTopK);
    std::string joined_nodes;
    std::string joined_ids;
    std::vector<NodeId> fact_nodes;
    for (const RetrievedFact& hit : retrieved) {
        const NodeId node = find_fact_node(board, hit.id);
        if (node == kInvalidNode) {
            continue;
        }
        if (!joined_nodes.empty()) {
            joined_nodes.push_back(',');
            joined_ids.push_back(',');
        }
        joined_nodes += std::to_string(node);
        joined_ids += std::to_string(hit.id);
        fact_nodes.push_back(node);
    }
    std::string state_value = proto::make_field(proto::kKind, proto::kFactsRetrieved);
    proto::set(state_value, "question", std::to_string(question_id));
    proto::set(state_value, "count", std::to_string(fact_nodes.size()));
    proto::set(state_value, "facts", joined_nodes);
    proto::set(state_value, "fact_ids", joined_ids);
    const NodeId state = board.add_string_node(NodeType::State, state_value);
    board.mark_hot(question_id);
    result.outputs.push_back(state);
    for (const NodeId node : fact_nodes) {
        board.mark_hot(node);
        result.outputs.push_back(node);
    }
    result.applied = true;
    result.detail = "retrieved " + std::to_string(fact_nodes.size()) +
                    " fact(s) from BARE memory";
    return result;
}

bool CircuitExecutor::can_compose_answer(const Blackboard& board,
                                         const CircuitRequest& request) const {
    if (request.task != TaskKind::Fact || facts_ == nullptr) {
        return false;
    }
    const auto question = question_text(board, request.focus);
    if (!question.has_value()) {
        return false;
    }
    if (find_state_kind(board, std::string(proto::kFactsVerified)) == kInvalidNode ||
        find_state_kind(board, std::string(proto::kFactsRetrieved)) == kInvalidNode ||
        last_answer_node(board) != kInvalidNode) {
        return false;
    }
    return !facts_->matching_facts(*question).empty();
}

CircuitResult CircuitExecutor::do_compose_answer(Blackboard& board,
                                                 const CircuitRequest& request) const {
    CircuitResult result;
    if (!can_compose_answer(board, request)) {
        return result;
    }
    const auto question = question_text(board, request.focus);
    if (!question.has_value()) {
        return result;
    }
    const std::string answer = facts_->compose_answer(*question);
    if (answer.empty()) {
        return result;
    }
    const NodeId answer_node = board.add_string_node(NodeType::Answer, answer);
    const NodeId question_id = find_question_node(board, request.focus);
    board.mark_hot(question_id);
    board.mark_hot(answer_node);
    result.applied = true;
    result.outputs.push_back(answer_node);
    result.detail = "composed answer from " +
                    std::to_string(facts_->matching_facts(*question).size()) + " fact(s)";
    return result;
}

}  // namespace scc
