#include "selftest.h"

#include "blackboard.h"
#include "circuits.h"
#include "engine.h"
#include "facts.h"
#include "logic.h"
#include "protocol.h"
#include "verifier.h"

#include <optional>
#include <string>

namespace scc {

void SelfTestReport::check(bool condition, const std::string& name) {
    if (condition) {
        ++passed;
    } else {
        ++failed;
        failures.push_back(name);
    }
}

namespace {

std::optional<std::string> text_of(const Blackboard& board, NodeId id) {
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

void test_blackboard(SelfTestReport& report) {
    Blackboard board;
    const NodeId a = board.add_string_node(NodeType::Concept, "alpha");
    const NodeId b = board.add_string_node(NodeType::Concept, "beta", false);
    Hypervector vector;
    vector.words[0] = 0xDEADBEEFULL;
    const NodeId hyper = board.add_hypervector_node(NodeType::Concept, vector);
    const int sentinel = 7;
    const NodeId pointer = board.add_node(NodeType::Concept, Value{&sentinel});

    report.check(board.node_count() == 4, "blackboard: node count");
    report.check(board.hot_count() == 3 && board.cold_count() == 1, "blackboard: hot/cold tiers");
    report.check(board.add_edge(a, b, EdgeType::IsA) != kInvalidEdge, "blackboard: add edge");
    report.check(board.add_edge(a, b, EdgeType::IsA) == kInvalidEdge, "blackboard: duplicate edge rejected");
    report.check(board.get_neighbors(a, Direction::Out, EdgeType::IsA).size() == 1,
                 "blackboard: get_neighbors");
    report.check(board.get_neighbors(b, Direction::In, EdgeType::IsA).size() == 1,
                 "blackboard: reverse neighbors");

    const Blackboard snapshot = board.snapshot();
    report.check(snapshot.contains(b), "blackboard: snapshot contains cold node");
    report.check(board.mark_cold(a), "blackboard: mark_cold");
    report.check(!board.is_hot(a) && board.contains(a), "blackboard: cold lookup");
    report.check(board.mark_hot(b), "blackboard: mark_hot");
    report.check(board.is_hot(b) && text_of(board, b) == "beta", "blackboard: promoted value");

    const Node* hyper_node = board.get(hyper);
    const auto* stored = hyper_node == nullptr ? nullptr : std::get_if<Hypervector>(&hyper_node->value);
    report.check(stored != nullptr && *stored == vector, "blackboard: hypervector value");
    const Node* pointer_node = board.get(pointer);
    report.check(pointer_node != nullptr &&
                 std::holds_alternative<const void*>(pointer_node->value),
                 "blackboard: pointer value");
    Hypervector other = vector;
    other.words[0] ^= 12ULL;
    report.check(vector.hamming(other) == 2, "blackboard: hypervector hamming");

    report.check(board.remove_edge(a, b, EdgeType::IsA), "blackboard: remove edge");
    report.check(board.get_neighbors(a).empty(), "blackboard: removed edge absent");
    report.check(board.remove_node(a) && !board.contains(a), "blackboard: remove node");
    report.check(snapshot.contains(a), "blackboard: snapshot independence");
    board.restore(snapshot);
    report.check(board.contains(a) && board.get_neighbors(a).size() == 1,
                 "blackboard: snapshot restore");
    report.check(board.working_set_bytes() > 0 &&
                 board.working_set_bytes() < 12u * 1024u * 1024u,
                 "blackboard: active working set under 12 MiB");
}

void test_copy_and_role(SelfTestReport& report) {
    Blackboard board;
    CircuitExecutor circuits;
    Hypervector vector;
    vector.words[1] = 0x123456789ABCDEF0ULL;
    const NodeId source = board.add_hypervector_node(NodeType::Concept, vector);
    CircuitRequest copy;
    copy.node = source;
    report.check(circuits.can_apply(CircuitKind::CopyNode, board, copy),
                 "COPY_NODE: applicable");
    CircuitResult copied = circuits.apply(CircuitKind::CopyNode, board, copy);
    report.check(copied.applied && copied.outputs.size() == 1, "COPY_NODE: applied");
    const Node* copy_node = board.get(copied.outputs.front());
    const auto* copy_value = copy_node == nullptr ? nullptr : std::get_if<Hypervector>(&copy_node->value);
    report.check(copy_value != nullptr && *copy_value == vector, "COPY_NODE: hypervector copied");
    report.check(board.has_edge(copied.outputs.front(), source, EdgeType::Equals),
                 "COPY_NODE: equals edge");

    std::string role_value = proto::make_field(proto::kRoleLabel, "X");
    proto::set(role_value, proto::kRoleCandidate, "socrates");
    const NodeId role = board.add_string_node(NodeType::Role, role_value);
    CircuitRequest bind;
    bind.task = TaskKind::Logic;
    report.check(circuits.can_apply(CircuitKind::BindRole, board, bind),
                 "BIND_ROLE: applicable");
    CircuitResult bound = circuits.apply(CircuitKind::BindRole, board, bind);
    report.check(bound.applied, "BIND_ROLE: applied");
    report.check(board.get_neighbors(role, Direction::In, EdgeType::Role).size() == 1,
                 "BIND_ROLE: role edge");
    report.check(!circuits.can_apply(CircuitKind::BindRole, board, bind),
                 "BIND_ROLE: already filled role rejected");
    CircuitRequest unbind;
    unbind.node = role;
    report.check(circuits.apply(CircuitKind::UnbindRole, board, unbind).applied,
                 "UNBIND_ROLE: applied");
    report.check(board.get_neighbors(role, Direction::In, EdgeType::Role).empty(),
                 "UNBIND_ROLE: binding removed");
    report.check(circuits.can_apply(CircuitKind::BindRole, board, bind),
                 "BIND_ROLE: reusable after unbind");
}

void test_check_count(SelfTestReport& report) {
    Blackboard board;
    CircuitExecutor circuits;
    const NodeId a = board.add_string_node(NodeType::Concept, "same");
    const NodeId b = board.add_string_node(NodeType::Concept, "other");
    const NodeId c = board.add_string_node(NodeType::Concept, "same");
    board.add_edge(a, b, EdgeType::IsA);
    board.add_edge(a, c, EdgeType::IsA);

    CircuitRequest eq;
    eq.node = a;
    eq.other = c;
    report.check(circuits.can_apply(CircuitKind::CheckEq, board, eq), "CHECK_EQ: applicable");
    CircuitResult eq_result = circuits.apply(CircuitKind::CheckEq, board, eq);
    const auto eq_state = text_of(board, eq_result.outputs.front());
    report.check(eq_result.applied && eq_state.has_value() &&
                 proto::get_or(*eq_state, "equal", "0") == "1", "CHECK_EQ: equal values");
    eq.other = b;
    CircuitResult eq_false = circuits.apply(CircuitKind::CheckEq, board, eq);
    const auto neq_state = text_of(board, eq_false.outputs.front());
    report.check(neq_state.has_value() && proto::get_or(*neq_state, "equal", "1") == "0",
                 "CHECK_EQ: unequal values");

    CircuitRequest count;
    count.node = a;
    count.edge_type = EdgeType::IsA;
    CircuitResult counted = circuits.apply(CircuitKind::Count, board, count);
    report.check(counted.applied && text_of(board, counted.outputs.front()) == "2",
                 "COUNT: outgoing is_a neighbors");
}

void test_logic(SelfTestReport& report, const Router* router) {
    {
        Blackboard board;
        board.add_string_node(NodeType::Goal, "mortal(socrates)?");
        const NodeId rule = board.add_string_node(NodeType::Rule, "mortal(X) :- human(X)", false);
        board.add_string_node(NodeType::Fact, "human(socrates)", false);
        Engine engine(board, nullptr, nullptr, router);
        const SolveResult result = engine.solve(TaskKind::Logic, rule, 32);
        report.check(result.solved, "logic: solved");
        report.check(result.answer == "yes: mortal(socrates)", "logic: answer");
        report.check(result.steps.size() == 4, "logic: four circuit steps");
        const std::vector<std::string> expected = {
            "MATCH_RULE", "BIND_ROLE", "APPLY_RULE", "VERIFY"};
        bool chain_ok = result.steps.size() == expected.size();
        for (size_t i = 0; chain_ok && i < expected.size(); ++i) {
            chain_ok = result.steps[i].name == expected[i];
        }
        report.check(chain_ok, "logic: MATCH_RULE > BIND_ROLE > APPLY_RULE > VERIFY");
    }
    {
        Blackboard board;
        board.add_string_node(NodeType::Goal, "mortal(plato)?");
        board.add_string_node(NodeType::Rule, "mortal(X) :- human(X)", false);
        board.add_string_node(NodeType::Fact, "human(socrates)", false);
        Verifier verifier;
        const VerifyResult result = verifier.verify_logic(board, kInvalidNode);
        report.check(!result.ok, "logic verifier: rejects nonderivable goal");
    }
    {
        logic::Rule rule;
        report.check(logic::parse_rule("mortal(X) :- human(X)", rule), "logic parser: rule");
        logic::Atom fact;
        report.check(logic::parse_atom("human(socrates)", fact), "logic parser: fact");
        logic::Substitution subst;
        report.check(logic::unify(rule.body.front(), fact, subst) &&
                     subst["X"] == "socrates", "logic parser: unify");
        logic::Atom query;
        report.check(logic::parse_query("mortal(socrates)?", query) &&
                     logic::format_atom(query) == "mortal(socrates)", "logic parser: query");
    }
}

void test_dialog_verifier(SelfTestReport& report) {
    Blackboard board;
    const NodeId user = board.add_string_node(NodeType::Token, "Hello", false);
    std::string fact = proto::make_field(proto::kKind, proto::kDialogReply);
    proto::set(fact, "user", "Hello");
    proto::set(fact, "reply", "Hello! What's new?");
    board.add_string_node(NodeType::Fact, fact, false);
    std::string done = proto::make_field(proto::kKind, proto::kDialogDone);
    proto::set(done, "user", std::to_string(user));
    board.add_string_node(NodeType::State, done);
    const NodeId answer = board.add_string_node(NodeType::Answer, "Hello! What's new?");

    Verifier verifier;
    report.check(verifier.verify_dialog(board, user).ok, "dialog verifier: template match");
    board.set_value(answer, Value{std::string()});
    report.check(!verifier.verify_dialog(board, user).ok, "dialog verifier: rejects empty answer");
    board.set_value(answer, Value{std::string("Hello!")});
    report.check(!verifier.verify_dialog(board, user).ok, "dialog verifier: rejects wrong template");
}

void test_router(SelfTestReport& report, const Router* router) {
    RouterState state;
    state.active_type = NodeType::Role;
    state.last_circuit = CircuitKind::BindRole;
    state.has_last = true;
    state.last_success = true;
    const std::vector<double> features = router_features(state);
    report.check(static_cast<int>(features.size()) == router_input_dim(),
                 "router: feature vector size");
    report.check(features[static_cast<size_t>(NodeType::Role)] == 1.0,
                 "router: active node one-hot");
    report.check(features[static_cast<size_t>(router_node_types() +
                                             static_cast<int>(CircuitKind::BindRole))] == 1.0,
                 "router: last circuit one-hot");
    report.check(features.back() == 1.0, "router: success flag");

    RouterPolicy policy;
    policy.init(64, 7);
    report.check(policy.hidden() == 64 && policy.param_count() > 1000,
                 "router: parameter count is thousands");
    const std::vector<CircuitKind> applicable = {CircuitKind::BindRole,
                                                 CircuitKind::NextToken};
    const RouterDecision decision = policy.choose(features, applicable, false, 1.0, nullptr);
    report.check(decision.action == static_cast<int>(CircuitKind::BindRole) ||
                 decision.action == static_cast<int>(CircuitKind::NextToken),
                 "router: chooses an applicable circuit");
    double probability_sum = 0.0;
    for (const CircuitKind kind : applicable) {
        probability_sum += decision.probabilities[static_cast<size_t>(kind)];
    }
    report.check(probability_sum > 0.99 && probability_sum < 1.01,
                 "router: masked probabilities sum to one");
    const std::vector<double> before = policy.weights();
    policy.accumulate_gradient(features, applicable,
                               static_cast<CircuitKind>(decision.action), 1.0, 0.0, 1.0);
    policy.step_adam(0.01, 1);
    report.check(policy.weights() != before, "router: policy gradient updates weights");

    if (router != nullptr && router->loaded()) {
        report.check(router->metrics().param_count > 1000,
                     "router: loaded model has thousands of parameters");
        report.check(router->metrics().after_solved >= router->metrics().before_solved,
                     "router: training did not reduce eval solved rate");
    }
}

void test_facts(SelfTestReport& report, const std::filesystem::path& root) {
    FactMemory facts;
    std::string error;
    const bool loaded = facts.load_csv((root / "data" / "scc" / "facts.csv").string(), error);
    report.check(loaded, "facts: CSV loaded");
    if (!loaded) {
        return;
    }
    report.check(facts.size() >= 10, "facts: record count");
    const std::vector<RetrievedFact> vitamins =
        facts.retrieve("What vitamins are in an apple?", 8);
    report.check(vitamins.size() == 2, "facts: BARE retrieves two apple vitamins");
    bool zero_distance = !vitamins.empty();
    for (const RetrievedFact& hit : vitamins) {
        zero_distance = zero_distance && hit.distance == 0;
    }
    report.check(zero_distance, "facts: exact BARE context match");
    const std::string vitamin_answer = facts.compose_answer("What vitamins are in an apple?");
    report.check(vitamin_answer ==
                     "An apple contains vitamin C (4.6 mg/100g) and vitamin K (2.2 ug/100g).",
                 "facts: template answer lists vitamins");
    report.check(facts.compose_answer("How much fiber is in an apple?") ==
                     "An apple contains 2.4 g/100g of fiber.",
                 "facts: quantity template");
}

void test_fact_chain(SelfTestReport& report, const std::filesystem::path& root,
                     const Router* router) {
    if (router == nullptr) {
        report.check(false, "fact chain: trained router unavailable");
        return;
    }
    FactMemory facts;
    std::string error;
    if (!facts.load_csv((root / "data" / "scc" / "facts.csv").string(), error)) {
        report.check(false, "fact chain: CSV loaded");
        return;
    }
    Blackboard board;
    facts.attach_to_board(board, false);
    const NodeId question =
        board.add_string_node(NodeType::Question, "What vitamins are in an apple?");
    Engine engine(board, nullptr, &facts, router);
    const SolveResult result = engine.solve(TaskKind::Fact, question, 32);
    report.check(result.solved, "fact chain: solved");
    report.check(result.answer == facts.compose_answer("What vitamins are in an apple?"),
                 "fact chain: answer from facts");
    report.check(result.steps.size() == 4, "fact chain: four circuit steps");
    const std::vector<std::string> expected = {
        "RETRIEVE_ASSOC", "VERIFY", "COMPOSE_ANSWER", "VERIFY"};
    bool chain_ok = result.steps.size() == expected.size();
    for (size_t i = 0; chain_ok && i < expected.size(); ++i) {
        chain_ok = result.steps[i].name == expected[i];
    }
    report.check(chain_ok, "fact chain: RETRIEVE_ASSOC > VERIFY > COMPOSE_ANSWER > VERIFY");
    const std::vector<int> matching = facts.matching_facts("What vitamins are in an apple?");
    bool hot = !matching.empty();
    for (const int fact_id : matching) {
        bool found = false;
        for (const NodeId id : board.find_nodes(NodeType::Fact)) {
            const Node* node = board.get(id);
            std::string text;
            if (node != nullptr && value_as_string(node->value, text) &&
                proto::get_or(text, "fact_id", "") == std::to_string(fact_id)) {
                found = board.is_hot(id);
                break;
            }
        }
        hot = hot && found;
    }
    report.check(hot, "fact chain: retrieved facts are hot");
}

}  // namespace

SelfTestReport run_selftests(const std::filesystem::path& root, const Router* router) {
    Router local;
    const Router* active = router;
    if (active == nullptr) {
        std::string error;
        if (local.load((root / "results" / "scc" / "router.txt").string(), &error)) {
            active = &local;
        }
    }
    SelfTestReport report;
    test_blackboard(report);
    test_copy_and_role(report);
    test_check_count(report);
    test_router(report, active);
    test_facts(report, root);
    test_fact_chain(report, root, active);
    test_logic(report, active);
    test_dialog_verifier(report);
    return report;
}

}  // namespace scc
