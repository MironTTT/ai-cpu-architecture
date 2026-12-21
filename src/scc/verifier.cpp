#include "verifier.h"

#include "logic.h"
#include "protocol.h"

#include <algorithm>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>

namespace scc {

namespace {

std::optional<NodeId> parse_node_id(const std::string& text) {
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

std::optional<std::string> node_string(const Blackboard& board, NodeId id) {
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

NodeId find_state(const Blackboard& board, const std::string& kind, NodeId prefer = kInvalidNode) {
    NodeId best = kInvalidNode;
    if (prefer != kInvalidNode) {
        const Node* node = board.get(prefer);
        if (node != nullptr && node->type == NodeType::State) {
            std::string value;
            if (value_as_string(node->value, value) && proto::is_kind(value, kind)) {
                return prefer;
            }
        }
    }
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const Node* node = board.get(id);
        std::string value;
        if (node != nullptr && value_as_string(node->value, value) &&
            proto::is_kind(value, kind)) {
            best = id;
        }
    }
    return best;
}

std::optional<std::string> state_user(const Blackboard& board, NodeId state_id) {
    const auto text = node_string(board, state_id);
    if (!text.has_value()) {
        return std::nullopt;
    }
    return proto::get(*text, "user");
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

NodeId find_fact_node_by_id(const Blackboard& board, int fact_id) {
    for (const NodeId id : board.find_nodes(NodeType::Fact)) {
        const auto text = node_string(board, id);
        if (!text.has_value()) {
            continue;
        }
        const auto parsed = parse_node_id(proto::get_or(*text, "fact_id", ""));
        if (parsed.has_value() && static_cast<int>(*parsed) == fact_id) {
            return id;
        }
    }
    return kInvalidNode;
}

}  // namespace

VerifyResult Verifier::verify(TaskKind task, const Blackboard& board, NodeId focus) const {
    switch (task) {
        case TaskKind::Dialog: return verify_dialog(board, focus);
        case TaskKind::Logic: return verify_logic(board, focus);
        case TaskKind::Code: return verify_code(board, focus);
        case TaskKind::Fact: return verify_fact(board, focus);
    }
    return VerifyResult{};
}

VerifyResult Verifier::verify_logic(const Blackboard& board, NodeId focus) const {
    VerifyResult result;
    NodeId goal_id = focus;
    const Node* focus_node = board.get(focus);
    if (focus_node == nullptr || focus_node->type != NodeType::Goal) {
        goal_id = kInvalidNode;
        for (const NodeId id : board.find_nodes(NodeType::Goal)) {
            goal_id = id;
            break;
        }
    }
    const auto goal_text = node_string(board, goal_id);
    if (!goal_text.has_value()) {
        result.detail = "goal node is missing";
        return result;
    }
    logic::Atom goal;
    if (!logic::parse_query(*goal_text, goal)) {
        result.detail = "goal is not a predicate";
        return result;
    }
    result.checks.push_back("goal_parsed=1");

    std::vector<logic::Atom> base_facts;
    std::set<std::string> known;
    bool goal_asserted = false;
    for (const NodeId id : board.find_nodes(NodeType::Fact)) {
        const auto text = node_string(board, id);
        if (!text.has_value()) {
            continue;
        }
        logic::Atom atom;
        if (!logic::parse_atom(*text, atom)) {
            continue;
        }
        const std::string formatted = logic::format_atom(atom);
        if (formatted == logic::format_atom(goal)) {
            goal_asserted = true;
        }
        // Facts with an incoming Calls edge are circuit-produced conclusions;
        // the proof starts from asserted facts only.
        if (!board.get_neighbors(id, Direction::In, EdgeType::Calls).empty()) {
            continue;
        }
        if (known.insert(formatted).second) {
            base_facts.push_back(atom);
        }
    }
    if (!goal_asserted) {
        result.detail = "goal conclusion is not present on the blackboard";
        return result;
    }
    result.checks.push_back("conclusion_present=1");

    struct ParsedRule {
        logic::Rule rule;
        std::string text;
    };
    std::vector<ParsedRule> rules;
    for (const NodeId id : board.find_nodes(NodeType::Rule)) {
        const auto text = node_string(board, id);
        if (!text.has_value()) {
            continue;
        }
        logic::Rule rule;
        if (logic::parse_rule(*text, rule)) {
            rules.push_back(ParsedRule{std::move(rule), *text});
        }
    }
    result.checks.push_back("rules=" + std::to_string(rules.size()));
    result.checks.push_back("base_facts=" + std::to_string(base_facts.size()));

    std::vector<logic::Atom> facts = base_facts;
    constexpr size_t kMaxRounds = 32;
    size_t rounds = 0;
    bool changed = true;
    while (changed && rounds < kMaxRounds) {
        changed = false;
        ++rounds;
        const std::vector<logic::Atom> snapshot = facts;
        for (const ParsedRule& parsed : rules) {
            std::vector<logic::BodyMatch> matches;
            logic::match_body(parsed.rule, snapshot, matches);
            for (const logic::BodyMatch& match : matches) {
                if (!logic::all_variables_bound(parsed.rule, match.subst)) {
                    continue;
                }
                logic::Atom head;
                if (!logic::apply_substitution(parsed.rule.head, match.subst, head)) {
                    continue;
                }
                const std::string formatted = logic::format_atom(head);
                if (known.insert(formatted).second) {
                    facts.push_back(std::move(head));
                    changed = true;
                }
            }
        }
    }
    result.checks.push_back("rounds=" + std::to_string(rounds));

    const std::string goal_string = logic::format_atom(goal);
    if (known.find(goal_string) == known.end()) {
        result.detail = "goal does not follow from asserted facts and rules";
        return result;
    }
    result.ok = true;
    result.answer = "yes: " + goal_string;
    result.detail = "forward chain derived " + goal_string + " in " +
                    std::to_string(rounds) + " rounds";
    result.checks.push_back("derived_goal=1");
    return result;
}

VerifyResult Verifier::verify_dialog(const Blackboard& board, NodeId focus) const {
    VerifyResult result;
    const NodeId done_id = find_state(board, std::string(proto::kDialogDone));
    if (done_id == kInvalidNode) {
        result.detail = "dialogue EOS state is missing";
        return result;
    }
    result.checks.push_back("dialog_done=1");

    NodeId user_id = kInvalidNode;
    if (const auto user_field = state_user(board, done_id); user_field.has_value()) {
        if (const auto parsed = parse_node_id(*user_field); parsed.has_value()) {
            user_id = *parsed;
        }
    }
    if (user_id == kInvalidNode) {
        user_id = focus;
    }
    const auto user_text = node_string(board, user_id);
    if (!user_text.has_value()) {
        result.detail = "dialogue user token is missing";
        return result;
    }
    result.checks.push_back("user_token=1");

    NodeId answer_id = kInvalidNode;
    for (const NodeId id : board.find_nodes(NodeType::Answer)) {
        answer_id = id;
    }
    const auto answer_text = node_string(board, answer_id);
    if (!answer_text.has_value() || answer_text->empty()) {
        result.detail = "dialogue answer is empty";
        return result;
    }
    if (answer_text->find("<eos>") != std::string::npos) {
        result.detail = "dialogue answer contains EOS";
        return result;
    }
    result.checks.push_back("answer_nonempty=1");

    bool template_match = false;
    for (const NodeId id : board.find_nodes(NodeType::Fact)) {
        const auto text = node_string(board, id);
        if (!text.has_value() || !proto::is_kind(*text, proto::kDialogReply)) {
            continue;
        }
        if (proto::get_or(*text, "user", "") == *user_text &&
            proto::get_or(*text, "reply", "") == *answer_text) {
            template_match = true;
            break;
        }
    }
    if (!template_match) {
        result.detail = "answer does not match a reply fact";
        return result;
    }
    result.checks.push_back("template_match=1");
    result.ok = true;
    result.answer = *answer_text;
    result.detail = "dialogue reply is non-empty and matches the reply fact for the user turn";
    return result;
}

VerifyResult Verifier::verify_code(const Blackboard& board, NodeId) const {
    VerifyResult result;
    NodeId ast_id = kInvalidNode;
    std::string ast_text;
    for (const NodeId id : board.find_nodes(NodeType::Ast)) {
        const auto text = node_string(board, id);
        if (!text.has_value() || proto::get_or(*text, "patched", "0") != "1") {
            continue;
        }
        ast_id = id;
        ast_text = *text;
    }
    if (ast_id == kInvalidNode) {
        result.detail = "patched AST node is missing";
        return result;
    }
    const std::string target = proto::get_or(ast_text, "target", "");
    const std::string patched_file = proto::get_or(ast_text, "patched_file", "");
    if (target.empty() || patched_file.empty()) {
        result.detail = "patched AST is missing target or file";
        return result;
    }
    result.checks.push_back("patched_ast=1");

    bool compiled = false;
    std::string compiler = "unknown";
    for (const NodeId id : board.find_nodes(NodeType::Tool)) {
        const auto text = node_string(board, id);
        if (!text.has_value() || proto::get_or(*text, "tool", "") != "compile") {
            continue;
        }
        if (proto::get_or(*text, "compiled", "0") == "1" &&
            proto::get_or(*text, "file", "") == patched_file) {
            compiled = true;
            compiler = proto::get_or(*text, "compiler", "unknown");
            break;
        }
    }
    if (!compiled) {
        result.detail = "compiler result is missing or failed";
        return result;
    }
    result.checks.push_back("compiled=1");
    result.checks.push_back("compiler=" + compiler);

    if (tools_ == nullptr) {
        result.detail = "AST check tool is unavailable";
        return result;
    }
    const ToolResult checked = tools_->check_log(patched_file, target);
    if (!checked.launched) {
        result.detail = "AST check tool did not launch";
        return result;
    }
    if (proto::get_or(checked.output, "ok", "0") != "1" ||
        proto::get_or(checked.output, "has_log", "0") != "1") {
        result.detail = "patched function does not start with the requested log statement";
        return result;
    }
    result.checks.push_back("log_first=1");
    result.ok = true;
    result.answer = "log added to " + target + "; compiled";
    result.detail = "AST parser confirmed the log as the first body statement and the compiler accepted the header";
    return result;
}

VerifyResult Verifier::verify_fact(const Blackboard& board, NodeId focus) const {
    VerifyResult result;
    if (facts_ == nullptr) {
        result.detail = "fact memory is unavailable";
        return result;
    }
    const NodeId question_id = find_question_node(board, focus);
    const auto question = node_string(board, question_id);
    if (!question.has_value()) {
        result.detail = "question node is missing";
        return result;
    }
    result.checks.push_back("question_parsed=1");

    const NodeId retrieved_id = find_state(board, std::string(proto::kFactsRetrieved));
    if (retrieved_id == kInvalidNode) {
        result.detail = "retrieved facts state is missing";
        return result;
    }
    result.checks.push_back("retrieved_state=1");

    const std::vector<int> matching = facts_->matching_facts(*question);
    if (matching.empty()) {
        result.detail = "no fact record matches the question";
        return result;
    }
    result.checks.push_back("matching_facts=" + std::to_string(matching.size()));
    for (const int fact_id : matching) {
        const NodeId node = find_fact_node_by_id(board, fact_id);
        if (node == kInvalidNode || !board.is_hot(node)) {
            result.detail = "retrieved facts do not cover the question";
            return result;
        }
    }
    result.checks.push_back("facts_hot=1");

    NodeId answer_id = kInvalidNode;
    for (const NodeId id : board.find_nodes(NodeType::Answer)) {
        answer_id = id;
    }
    if (answer_id == kInvalidNode) {
        result.ok = true;
        result.detail = "BARE retrieved facts cover the question; template answer pending";
        return result;
    }
    if (find_state(board, std::string(proto::kFactsVerified)) == kInvalidNode) {
        result.detail = "verified fact evidence state is missing";
        return result;
    }
    const auto answer = node_string(board, answer_id);
    if (!answer.has_value() || answer->empty()) {
        result.detail = "template answer is empty";
        return result;
    }
    if (!facts_->answer_valid(*question, *answer)) {
        result.detail = "template answer does not match the fact records";
        return result;
    }
    result.checks.push_back("template_answer=1");
    result.ok = true;
    result.answer = *answer;
    result.detail = "BARE facts cover the question and the template answer matches the records";
    return result;
}

}  // namespace scc
