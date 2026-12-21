#include "router.h"

#include "logic.h"
#include "protocol.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace scc {

int router_node_types() {
    return static_cast<int>(NodeType::Question) + 1;
}

int router_circuits() {
    return static_cast<int>(CircuitKind::ComposeAnswer) + 1;
}

int router_input_dim() {
    return router_node_types() + (router_circuits() + 1) + 1;
}

int router_output_dim() {
    return router_circuits();
}

std::vector<double> router_features(const RouterState& state) {
    std::vector<double> features(static_cast<size_t>(router_input_dim()), 0.0);
    const int active = static_cast<int>(state.active_type);
    if (active >= 0 && active < router_node_types()) {
        features[static_cast<size_t>(active)] = 1.0;
    }
    const int last_slot = state.has_last
                              ? static_cast<int>(state.last_circuit)
                              : router_circuits();
    const int last_offset = router_node_types();
    if (last_slot >= 0 && last_slot <= router_circuits()) {
        features[static_cast<size_t>(last_offset + last_slot)] = 1.0;
    }
    features.back() = state.last_success ? 1.0 : 0.0;
    return features;
}

RouterPolicy::RouterPolicy() {
    init(64, 1);
}

void RouterPolicy::init(int hidden, uint64_t seed) {
    hidden_ = std::max(1, hidden);
    const int input = router_input_dim();
    const int output = router_output_dim();
    const size_t w1 = static_cast<size_t>(hidden_) * input;
    const size_t b1 = static_cast<size_t>(hidden_);
    const size_t w2 = static_cast<size_t>(output) * hidden_;
    const size_t b2 = static_cast<size_t>(output);
    params_.assign(w1 + b1 + w2 + b2, 0.0);
    grads_.assign(params_.size(), 0.0);
    adam_m_.assign(params_.size(), 0.0);
    adam_v_.assign(params_.size(), 0.0);
    adam_t_ = 0;

    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    const double scale1 = std::sqrt(2.0 / static_cast<double>(input + hidden_));
    const double scale2 = std::sqrt(2.0 / static_cast<double>(hidden_ + output));
    std::normal_distribution<double> d1(0.0, scale1);
    std::normal_distribution<double> d2(0.0, scale2);
    for (size_t i = 0; i < w1; ++i) {
        params_[i] = d1(rng);
    }
    const size_t w2_offset = w1 + b1;
    for (size_t i = 0; i < w2; ++i) {
        params_[w2_offset + i] = d2(rng);
    }
}

void RouterPolicy::set_weights(const std::vector<double>& weights) {
    if (weights.size() != params_.size()) {
        return;
    }
    params_ = weights;
    grads_.assign(params_.size(), 0.0);
    adam_m_.assign(params_.size(), 0.0);
    adam_v_.assign(params_.size(), 0.0);
    adam_t_ = 0;
}

void RouterPolicy::forward(const std::vector<double>& features,
                           std::vector<double>& hidden,
                           std::vector<double>& logits) const {
    const int input = router_input_dim();
    const int output = router_output_dim();
    const size_t w1 = static_cast<size_t>(hidden_) * input;
    const size_t b1 = static_cast<size_t>(hidden_);
    const size_t w2 = static_cast<size_t>(output) * hidden_;
    hidden.assign(static_cast<size_t>(hidden_), 0.0);
    logits.assign(static_cast<size_t>(output), 0.0);
    for (int j = 0; j < hidden_; ++j) {
        double sum = params_[w1 + static_cast<size_t>(j)];
        const size_t row = static_cast<size_t>(j) * input;
        for (int k = 0; k < input; ++k) {
            sum += params_[row + static_cast<size_t>(k)] *
                   features[static_cast<size_t>(k)];
        }
        hidden[static_cast<size_t>(j)] = std::tanh(sum);
    }
    const size_t w2_offset = w1 + b1;
    const size_t b2_offset = w2_offset + w2;
    for (int i = 0; i < output; ++i) {
        double sum = params_[b2_offset + static_cast<size_t>(i)];
        const size_t row = w2_offset + static_cast<size_t>(i) * hidden_;
        for (int j = 0; j < hidden_; ++j) {
            sum += params_[row + static_cast<size_t>(j)] * hidden[static_cast<size_t>(j)];
        }
        logits[static_cast<size_t>(i)] = sum;
    }
}

RouterDecision RouterPolicy::choose(const std::vector<double>& features,
                                    const std::vector<CircuitKind>& applicable,
                                    bool sample, double temperature,
                                    std::mt19937_64* rng) const {
    RouterDecision decision;
    const int output = router_output_dim();
    decision.probabilities.assign(static_cast<size_t>(output), 0.0);
    if (applicable.empty()) {
        return decision;
    }
    std::vector<double> hidden;
    std::vector<double> logits;
    forward(features, hidden, logits);
    const double temp = std::max(1e-6, temperature);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (const CircuitKind kind : applicable) {
        max_logit = std::max(max_logit, logits[static_cast<size_t>(kind)] / temp);
    }
    double total = 0.0;
    for (const CircuitKind kind : applicable) {
        const double weight = std::exp(logits[static_cast<size_t>(kind)] / temp - max_logit);
        decision.probabilities[static_cast<size_t>(kind)] = weight;
        total += weight;
    }
    if (!(total > 0.0)) {
        const double uniform_p = 1.0 / static_cast<double>(applicable.size());
        for (const CircuitKind kind : applicable) {
            decision.probabilities[static_cast<size_t>(kind)] = uniform_p;
        }
        total = 1.0;
    }
    for (const CircuitKind kind : applicable) {
        decision.probabilities[static_cast<size_t>(kind)] /= total;
    }

    int best = -1;
    double best_probability = -1.0;
    for (const CircuitKind kind : applicable) {
        const double probability = decision.probabilities[static_cast<size_t>(kind)];
        if (probability > best_probability) {
            best_probability = probability;
            best = static_cast<int>(kind);
        }
    }
    if (sample && rng != nullptr) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double draw = distribution(*rng);
        for (const CircuitKind kind : applicable) {
            draw -= decision.probabilities[static_cast<size_t>(kind)];
            if (draw <= 0.0) {
                best = static_cast<int>(kind);
                break;
            }
        }
    }
    decision.action = best;
    if (best >= 0) {
        const double probability = decision.probabilities[static_cast<size_t>(best)];
        decision.logprob = std::log(std::max(probability, 1e-300));
    }
    return decision;
}

void RouterPolicy::accumulate_gradient(const std::vector<double>& features,
                                       const std::vector<CircuitKind>& applicable,
                                       CircuitKind action, double advantage,
                                       double entropy_coef, double temperature) {
    if (applicable.empty() || grads_.size() != params_.size()) {
        return;
    }
    const int input = router_input_dim();
    const int output = router_output_dim();
    const size_t w1 = static_cast<size_t>(hidden_) * input;
    const size_t b1 = static_cast<size_t>(hidden_);
    const size_t w2 = static_cast<size_t>(output) * hidden_;
    std::vector<double> hidden;
    std::vector<double> logits;
    forward(features, hidden, logits);

    const double temp = std::max(1e-6, temperature);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (const CircuitKind kind : applicable) {
        max_logit = std::max(max_logit, logits[static_cast<size_t>(kind)] / temp);
    }
    std::vector<double> probabilities(static_cast<size_t>(output), 0.0);
    double total = 0.0;
    for (const CircuitKind kind : applicable) {
        const double weight = std::exp(logits[static_cast<size_t>(kind)] / temp - max_logit);
        probabilities[static_cast<size_t>(kind)] = weight;
        total += weight;
    }
    if (!(total > 0.0)) {
        return;
    }
    double entropy = 0.0;
    for (const CircuitKind kind : applicable) {
        probabilities[static_cast<size_t>(kind)] /= total;
        const double p = probabilities[static_cast<size_t>(kind)];
        if (p > 0.0) {
            entropy -= p * std::log(p);
        }
    }

    const int chosen = static_cast<int>(action);
    std::vector<double> dlogits(static_cast<size_t>(output), 0.0);
    for (const CircuitKind kind : applicable) {
        const int index = static_cast<int>(kind);
        const double p = probabilities[static_cast<size_t>(index)];
        double gradient = advantage * (p - (index == chosen ? 1.0 : 0.0)) / temp;
        if (entropy_coef > 0.0 && p > 0.0) {
            gradient += entropy_coef * p * (std::log(p) + entropy) / temp;
        }
        dlogits[static_cast<size_t>(index)] = gradient;
    }

    const size_t w2_offset = w1 + b1;
    const size_t b2_offset = w2_offset + w2;
    std::vector<double> hidden_grad(static_cast<size_t>(hidden_), 0.0);
    for (int i = 0; i < output; ++i) {
        const double g = dlogits[static_cast<size_t>(i)];
        if (g == 0.0) {
            continue;
        }
        grads_[b2_offset + static_cast<size_t>(i)] += g;
        const size_t row = w2_offset + static_cast<size_t>(i) * hidden_;
        for (int j = 0; j < hidden_; ++j) {
            grads_[row + static_cast<size_t>(j)] +=
                g * hidden[static_cast<size_t>(j)];
            hidden_grad[static_cast<size_t>(j)] +=
                params_[row + static_cast<size_t>(j)] * g;
        }
    }
    for (int j = 0; j < hidden_; ++j) {
        const double activation_grad =
            hidden_grad[static_cast<size_t>(j)] *
            (1.0 - hidden[static_cast<size_t>(j)] * hidden[static_cast<size_t>(j)]);
        if (activation_grad == 0.0) {
            continue;
        }
        grads_[w1 + static_cast<size_t>(j)] += activation_grad;
        const size_t row = static_cast<size_t>(j) * input;
        for (int k = 0; k < input; ++k) {
            grads_[row + static_cast<size_t>(k)] +=
                activation_grad * features[static_cast<size_t>(k)];
        }
    }
}

void RouterPolicy::step_adam(double learning_rate, size_t batch_size) {
    if (batch_size == 0 || grads_.size() != params_.size()) {
        return;
    }
    ++adam_t_;
    const double beta1 = 0.9;
    const double beta2 = 0.999;
    const double epsilon = 1e-8;
    const double correction1 = 1.0 - std::pow(beta1, adam_t_);
    const double correction2 = 1.0 - std::pow(beta2, adam_t_);
    const double scale = 1.0 / static_cast<double>(batch_size);
    for (size_t i = 0; i < params_.size(); ++i) {
        const double g = grads_[i] * scale;
        adam_m_[i] = beta1 * adam_m_[i] + (1.0 - beta1) * g;
        adam_v_[i] = beta2 * adam_v_[i] + (1.0 - beta2) * g * g;
        const double m_hat = adam_m_[i] / correction1;
        const double v_hat = adam_v_[i] / correction2;
        params_[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
    }
    std::fill(grads_.begin(), grads_.end(), 0.0);
}

void RouterPolicy::zero_grad() {
    std::fill(grads_.begin(), grads_.end(), 0.0);
}

Router::Router() {
    metrics_.input_dim = router_input_dim();
    metrics_.output_dim = router_output_dim();
    metrics_.param_count = policy_.param_count();
    metrics_.hidden = policy_.hidden();
}

bool Router::load(const std::string& path, std::string* error) {
    std::ifstream input(path);
    if (!input) {
        if (error != nullptr) {
            *error = "cannot open router file: " + path;
        }
        return false;
    }
    std::string magic;
    int version = 0;
    if (!(input >> magic >> version) || magic != "SCCROUTER" || version != 1) {
        if (error != nullptr) {
            *error = "invalid router file: " + path;
        }
        return false;
    }
    RouterMetrics metrics;
    std::string key;
    bool weights_seen = false;
    while (input >> key) {
        if (key == "weights") {
            weights_seen = true;
            break;
        }
        if (key == "hidden") {
            input >> metrics.hidden;
        } else if (key == "input") {
            input >> metrics.input_dim;
        } else if (key == "output") {
            input >> metrics.output_dim;
        } else if (key == "params") {
            input >> metrics.param_count;
        } else if (key == "trained_episodes") {
            input >> metrics.trained_episodes;
        } else if (key == "train_seconds") {
            input >> metrics.train_seconds;
        } else if (key == "before_choice") {
            input >> metrics.before_choice;
        } else if (key == "after_choice") {
            input >> metrics.after_choice;
        } else if (key == "before_solved") {
            input >> metrics.before_solved;
        } else if (key == "after_solved") {
            input >> metrics.after_solved;
        } else if (key == "before_steps") {
            input >> metrics.before_steps;
        } else if (key == "after_steps") {
            input >> metrics.after_steps;
        } else if (key == "train_solved_rate") {
            input >> metrics.train_solved_rate;
        } else if (key == "train_avg_steps") {
            input >> metrics.train_avg_steps;
        } else {
            std::string ignored;
            input >> ignored;
        }
    }
    if (!weights_seen || metrics.hidden < 1 ||
        metrics.input_dim != router_input_dim() ||
        metrics.output_dim != router_output_dim()) {
        if (error != nullptr) {
            *error = "router file has incompatible geometry: " + path;
        }
        return false;
    }
    RouterPolicy policy;
    policy.init(metrics.hidden, 0);
    if (metrics.param_count != policy.param_count()) {
        if (error != nullptr) {
            *error = "router file parameter count does not match geometry: " + path;
        }
        return false;
    }
    std::vector<double> weights(static_cast<size_t>(metrics.param_count), 0.0);
    for (double& value : weights) {
        if (!(input >> value)) {
            if (error != nullptr) {
                *error = "router file is truncated: " + path;
            }
            return false;
        }
    }
    policy.set_weights(weights);
    policy_ = policy;
    metrics_ = metrics;
    loaded_ = true;
    return true;
}

bool Router::save(const std::string& path, const RouterMetrics& metrics) const {
    std::error_code error;
    const std::filesystem::path file(path);
    if (!file.parent_path().empty()) {
        std::filesystem::create_directories(file.parent_path(), error);
    }
    std::ofstream output(file, std::ios::trunc);
    if (!output) {
        return false;
    }
    output << "SCCROUTER 1\n";
    output << "hidden " << metrics.hidden << "\n";
    output << "input " << metrics.input_dim << "\n";
    output << "output " << metrics.output_dim << "\n";
    output << "params " << metrics.param_count << "\n";
    output << "trained_episodes " << metrics.trained_episodes << "\n";
    output << "train_seconds " << std::setprecision(17) << metrics.train_seconds << "\n";
    output << "before_choice " << metrics.before_choice << "\n";
    output << "after_choice " << metrics.after_choice << "\n";
    output << "before_solved " << metrics.before_solved << "\n";
    output << "after_solved " << metrics.after_solved << "\n";
    output << "before_steps " << metrics.before_steps << "\n";
    output << "after_steps " << metrics.after_steps << "\n";
    output << "train_solved_rate " << metrics.train_solved_rate << "\n";
    output << "train_avg_steps " << metrics.train_avg_steps << "\n";
    output << "weights\n";
    output << std::setprecision(17);
    const std::vector<double>& weights = policy_.weights();
    for (size_t i = 0; i < weights.size(); ++i) {
        if (i != 0) {
            output << ((i % 8 == 0) ? '\n' : ' ');
        }
        output << weights[i];
    }
    output << "\n";
    return output.good();
}

RouterDecision Router::decide(const RouterState& state,
                              const std::vector<CircuitKind>& applicable,
                              bool sample, double temperature,
                              std::mt19937_64* rng) const {
    const std::vector<double> features = router_features(state);
    return policy_.choose(features, applicable, sample, temperature, rng);
}

std::vector<double> Router::probabilities(const RouterState& state,
                                          double temperature) const {
    std::vector<CircuitKind> all;
    all.reserve(static_cast<size_t>(router_circuits()));
    for (int i = 0; i < router_circuits(); ++i) {
        all.push_back(static_cast<CircuitKind>(i));
    }
    const RouterDecision decision = decide(state, all, false, temperature, nullptr);
    return decision.probabilities;
}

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
    FactAnswerPresent,
    FactEvidencePresent,
    FactRetrievedPresent,
    FactQuestionReady,
};

struct RuleRow {
    TaskKind task;
    int priority;
    CircuitKind circuit;
    const char* description;
    Condition condition;
};

const RuleRow kRows[] = {
    {TaskKind::Logic, 130, CircuitKind::Verify,
     "goal conclusion is present", Condition::LogicGoalReached},
    {TaskKind::Logic, 120, CircuitKind::BindRole,
     "unfilled role", Condition::UnboundRole},
    {TaskKind::Logic, 110, CircuitKind::ApplyRule,
     "rule instance is ready", Condition::LogicHasInstance},
    {TaskKind::Logic, 100, CircuitKind::MatchRule,
     "rule + fact have no matched instance yet", Condition::LogicRuleAndFact},

    {TaskKind::Dialog, 130, CircuitKind::Verify,
     "end-of-reply token reached", Condition::DialogDone},
    {TaskKind::Dialog, 120, CircuitKind::BindRole,
     "unfilled role", Condition::UnboundRole},
    {TaskKind::Dialog, 110, CircuitKind::NextToken,
     "cursor is bound and a next token exists", Condition::DialogCursorReady},

    {TaskKind::Code, 130, CircuitKind::Verify,
     "compiler result is present", Condition::CodeCompileDone},
    {TaskKind::Code, 120, CircuitKind::CallTool,
     "AST lookup is needed", Condition::CodeNeedFind},
    {TaskKind::Code, 120, CircuitKind::PatchAst,
     "parsed AST needs the log edit", Condition::CodeNeedPatch},
    {TaskKind::Code, 120, CircuitKind::CallTool,
     "patched AST needs compilation", Condition::CodeNeedCompile},

    {TaskKind::Fact, 140, CircuitKind::Verify,
     "composed answer is present", Condition::FactAnswerPresent},
    {TaskKind::Fact, 130, CircuitKind::ComposeAnswer,
     "fact evidence verified, answer pending", Condition::FactEvidencePresent},
    {TaskKind::Fact, 120, CircuitKind::Verify,
     "retrieved facts await verification", Condition::FactRetrievedPresent},
    {TaskKind::Fact, 110, CircuitKind::RetrieveAssoc,
     "question has no retrieved facts", Condition::FactQuestionReady},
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
    if (has_state_kind(board, proto::kDialogDone)) {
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

bool any_answer(const Blackboard& board) {
    return !board.find_nodes(NodeType::Answer).empty();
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
        case Condition::FactAnswerPresent:
            return any_answer(board);
        case Condition::FactEvidencePresent:
            return has_state_kind(board, proto::kFactsVerified);
        case Condition::FactRetrievedPresent:
            return has_state_kind(board, proto::kFactsRetrieved);
        case Condition::FactQuestionReady:
            return !has_state_kind(board, proto::kFactsRetrieved) &&
                   !board.find_nodes(NodeType::Question).empty();
    }
    return false;
}

}  // namespace

std::vector<CircuitKind> reference_candidates(const Blackboard& board, TaskKind task,
                                              NodeId focus) {
    struct Candidate {
        int priority = 0;
        CircuitKind circuit = CircuitKind::Verify;
    };
    std::vector<Candidate> selected;
    for (const RuleRow& row : kRows) {
        if (row.task != task || !condition_holds(row.condition, board, focus)) {
            continue;
        }
        selected.push_back(Candidate{row.priority, row.circuit});
    }
    std::stable_sort(selected.begin(), selected.end(),
                     [](const Candidate& a, const Candidate& b) {
                         return a.priority > b.priority;
                     });
    std::vector<CircuitKind> out;
    out.reserve(selected.size());
    for (const Candidate& candidate : selected) {
        out.push_back(candidate.circuit);
    }
    return out;
}

bool reference_action(const Blackboard& board, TaskKind task, NodeId focus,
                      const CircuitExecutor& circuits, const CircuitRequest& request,
                      CircuitKind& out) {
    const std::vector<CircuitKind> candidates = reference_candidates(board, task, focus);
    for (const CircuitKind kind : candidates) {
        if (circuits.can_apply(kind, board, request)) {
            out = kind;
            return true;
        }
    }
    return false;
}

}  // namespace scc
