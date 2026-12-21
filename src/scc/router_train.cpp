#include "router_train.h"

#include "circuits.h"
#include "protocol.h"
#include "tools.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace scc {

namespace {

constexpr const char* kTrainingSource = "results/scc/train/router_source.h";

struct Instance {
    TaskKind kind = TaskKind::Logic;
    Blackboard board;
    NodeId focus = kInvalidNode;
};

struct SimToolRunner : ToolRunner {
    SimToolRunner(std::filesystem::path root, std::string file, size_t body_open)
        : ToolRunner(root), root_(std::move(root)), file_(std::move(file)),
          body_open_(body_open) {}

    ToolResult ast_find(const std::string&, const std::string& target) const override {
        ToolResult result;
        result.launched = true;
        result.exit_code = 0;
        result.output = "ok=1\nfile=" + file_ + "\ntarget=" + target +
                        "\nbody_open=" + std::to_string(body_open_) + "\nhas_log=0\n";
        return result;
    }

    ToolResult compile(const std::string& file, const std::string&) const override {
        ToolResult result;
        result.launched = true;
        result.exit_code = 0;
        result.output = "ok=1\ncompiled=1\nfile=" + file + "\ncompiler=sim\n";
        return result;
    }

    ToolResult check_log(const std::string&, const std::string&) const override {
        ToolResult result;
        result.launched = true;
        result.exit_code = 0;
        result.output = "ok=1\nhas_log=1\n";
        return result;
    }

    const std::filesystem::path& root() const override { return root_; }
    bool python_available() const override { return true; }

private:
    std::filesystem::path root_;
    std::string file_;
    size_t body_open_ = 0;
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

bool has_state_task(const Blackboard& board, std::string_view kind, TaskKind task) {
    for (const NodeId id : board.find_nodes(NodeType::State)) {
        const auto text = node_text(board, id);
        if (!text.has_value() || !proto::is_kind(*text, kind)) {
            continue;
        }
        if (proto::get_or(*text, "task", "") == to_string(task)) {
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

bool has_bound_cursor(const Blackboard& board) {
    for (const NodeId id : board.find_nodes(NodeType::Role)) {
        const auto text = node_text(board, id);
        if (!text.has_value() || proto::get_or(*text, proto::kRoleLabel, "") != "cursor") {
            continue;
        }
        if (!board.get_neighbors(id, Direction::In, EdgeType::Role).empty()) {
            return true;
        }
    }
    return false;
}

bool has_nonempty_answer(const Blackboard& board) {
    for (const NodeId id : board.find_nodes(NodeType::Answer)) {
        const auto text = node_text(board, id);
        if (text.has_value() && !text->empty()) {
            return true;
        }
    }
    return false;
}

bool has_fact_with_calls(const Blackboard& board) {
    for (const NodeId id : board.find_nodes(NodeType::Fact)) {
        if (!board.get_neighbors(id, Direction::In, EdgeType::Calls).empty()) {
            return true;
        }
    }
    return false;
}

bool has_ast(const Blackboard& board, bool patched) {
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

double progress_score(const Blackboard& board, TaskKind task) {
    if (task == TaskKind::Logic) {
        double score = 0.0;
        if (has_state_kind(board, proto::kRuleInstance)) {
            score += 0.2;
        }
        if (has_fact_with_calls(board)) {
            score += 0.3;
        }
        if (has_state_task(board, proto::kVerified, TaskKind::Logic)) {
            score += 0.5;
        }
        return score;
    }
    if (task == TaskKind::Dialog) {
        double score = 0.0;
        if (has_bound_cursor(board)) {
            score += 0.1;
        }
        if (has_nonempty_answer(board)) {
            score += 0.3;
        }
        if (has_state_kind(board, proto::kDialogDone)) {
            score += 0.6;
        }
        return score;
    }
    if (task == TaskKind::Fact) {
        double score = 0.0;
        if (has_state_kind(board, proto::kFactsRetrieved)) {
            score += 0.25;
        }
        if (has_state_kind(board, proto::kFactsVerified)) {
            score += 0.3;
        }
        if (has_nonempty_answer(board)) {
            score += 0.25;
        }
        if (has_state_task(board, proto::kVerified, TaskKind::Fact)) {
            score += 0.2;
        }
        return score;
    }
    double score = 0.0;
    if (has_ast(board, false) || has_ast(board, true)) {
        score += 0.2;
    }
    if (has_ast(board, true)) {
        score += 0.3;
    }
    if (has_tool(board, "compile")) {
        score += 0.5;
    }
    return score;
}

std::string article(const std::string& entity) {
    if (entity.empty()) {
        return "a";
    }
    const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(entity.front())));
    if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') {
        return "an";
    }
    return "a";
}

Instance build_logic_instance(std::mt19937_64& rng) {
    static const std::vector<std::string> predicates = {
        "p", "q", "r", "s", "t", "u", "v", "w"};
    static const std::vector<std::string> constants = {
        "socrates", "plato", "aristotle", "ada", "turing", "newton",
        "curie", "euler", "bob", "alice", "loki", "zeus"};
    std::uniform_int_distribution<size_t> predicate_dist(0, predicates.size() - 1);
    std::uniform_int_distribution<size_t> constant_dist(0, constants.size() - 1);
    std::string head = predicates[predicate_dist(rng)];
    std::string body = predicates[predicate_dist(rng)];
    while (body == head) {
        body = predicates[predicate_dist(rng)];
    }
    const std::string constant = constants[constant_dist(rng)];
    Instance instance;
    instance.kind = TaskKind::Logic;
    instance.board.add_string_node(NodeType::Goal, head + "(" + constant + ")?");
    instance.focus = instance.board.add_string_node(
        NodeType::Rule, head + "(X) :- " + body + "(X)", false);
    instance.board.add_string_node(NodeType::Fact, body + "(" + constant + ")", false);
    return instance;
}

Instance build_dialog_instance(std::mt19937_64& rng) {
    static const std::vector<std::string> users = {
        "Hello", "Hi", "How are you?", "What's new?", "Fine, and you?",
        "Nice to meet you.", "Good morning!"};
    static const std::vector<std::vector<std::string>> replies = {
        {"Great", "."},
        {"Hi", " ", "there", "!"},
        {"Nice", " ", "to", " ", "meet", " ", "you", "."},
        {"Sure", "!"},
        {"Thanks", " ", "a", " ", "lot", "!"}};
    std::uniform_int_distribution<size_t> user_dist(0, users.size() - 1);
    std::uniform_int_distribution<size_t> reply_dist(0, replies.size() - 1);
    const std::string& user = users[user_dist(rng)];
    const std::vector<std::string>& tokens = replies[reply_dist(rng)];
    Instance instance;
    instance.kind = TaskKind::Dialog;
    instance.board.add_string_node(NodeType::Goal, "dialog", false);
    std::vector<NodeId> chain;
    chain.push_back(instance.board.add_string_node(NodeType::Token, user, false));
    std::string reply;
    for (const std::string& token : tokens) {
        chain.push_back(instance.board.add_string_node(NodeType::Token, token, false));
        reply += token;
    }
    chain.push_back(instance.board.add_string_node(NodeType::Token, "<eos>", false));
    for (size_t i = 1; i < chain.size(); ++i) {
        instance.board.add_edge(chain[i - 1], chain[i], EdgeType::Next);
    }
    std::string fact = proto::make_field(proto::kKind, proto::kDialogReply);
    proto::set(fact, "user", user);
    proto::set(fact, "reply", reply);
    instance.board.add_string_node(NodeType::Fact, fact, false);
    instance.board.add_string_node(
        NodeType::Role, proto::make_field(proto::kRoleLabel, "cursor"));
    instance.focus = chain.front();
    return instance;
}

std::vector<std::string> fact_questions(const FactMemory& facts) {
    std::set<std::string> unique;
    for (const FactRecord& record : facts.records()) {
        const std::string article_word = article(record.entity);
        if (record.category == "vitamin") {
            unique.insert("What vitamins are in " + article_word + " " + record.entity + "?");
        } else if (record.category == "fiber") {
            unique.insert("How much fiber is in " + article_word + " " + record.entity + "?");
        } else if (record.category == "mineral") {
            unique.insert("What minerals are in " + article_word + " " + record.entity + "?");
        } else if (record.category == "sugar") {
            unique.insert("How much sugar is in " + article_word + " " + record.entity + "?");
        }
    }
    for (const FactRecord& record : facts.records()) {
        unique.insert("What nutrients are in " + article(record.entity) + " " +
                      record.entity + "?");
    }
    return std::vector<std::string>(unique.begin(), unique.end());
}

Instance build_fact_instance(FactMemory& facts, std::mt19937_64& rng,
                             const std::vector<std::string>& questions) {
    std::uniform_int_distribution<size_t> dist(0, questions.size() - 1);
    Instance instance;
    instance.kind = TaskKind::Fact;
    facts.attach_to_board(instance.board, false);
    instance.focus = instance.board.add_string_node(
        NodeType::Question, questions[dist(rng)]);
    return instance;
}

Instance build_code_instance() {
    Instance instance;
    instance.kind = TaskKind::Code;
    instance.board.add_string_node(NodeType::Goal, "add_log(execute)");
    std::string code_task = proto::make_field(proto::kKind, proto::kCodeTask);
    proto::set(code_task, "file", kTrainingSource);
    proto::set(code_task, "target", "execute");
    instance.focus = instance.board.add_string_node(NodeType::State, code_task);
    return instance;
}

bool prepare_code_source(const std::filesystem::path& root, size_t& body_open) {
    const std::string source = "void execute() {\n}\n";
    body_open = source.find('{');
    const std::filesystem::path path = root / kTrainingSource;
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(source.data(), static_cast<std::streamsize>(source.size()));
    return output.good();
}

struct StepSample {
    std::vector<double> features;
    std::vector<CircuitKind> applicable;
    CircuitKind action = CircuitKind::Verify;
    double reward = 0.0;
};

struct EpisodeTrace {
    bool solved = false;
    int steps = 0;
    std::vector<StepSample> samples;
    double total_reward = 0.0;
};

EpisodeTrace run_episode(const RouterPolicy& policy, Blackboard& board, NodeId focus,
                         TaskKind task, CircuitExecutor& circuits,
                         std::mt19937_64& rng, double temperature) {
    EpisodeTrace trace;
    RouterState state;
    const Node* focus_node = board.get(focus);
    state.active_type = focus_node == nullptr ? NodeType::Concept : focus_node->type;
    double potential = progress_score(board, task);
    constexpr size_t kMaxSteps = 32;
    bool terminal = false;
    for (size_t step = 0; step < kMaxSteps; ++step) {
        CircuitRequest request;
        request.task = task;
        request.focus = focus;
        std::vector<CircuitKind> applicable;
        for (int index = 0; index < router_circuits(); ++index) {
            const CircuitKind kind = static_cast<CircuitKind>(index);
            if (circuits.can_apply(kind, board, request)) {
                applicable.push_back(kind);
            }
        }
        if (applicable.empty()) {
            break;
        }
        const std::vector<double> features = router_features(state);
        const RouterDecision decision =
            policy.choose(features, applicable, true, temperature, &rng);
        if (decision.action < 0) {
            break;
        }
        const CircuitKind action = static_cast<CircuitKind>(decision.action);
        const CircuitResult applied = circuits.apply(action, board, request);
        ++trace.steps;

        const double next_potential = progress_score(board, task);
        double reward = next_potential - potential - 0.01;
        potential = next_potential;
        if (action == CircuitKind::Verify) {
            if (applied.verified && !applied.answer.empty()) {
                reward += 2.0;
                trace.solved = true;
                terminal = true;
            } else if (applied.verified) {
                reward += 0.1;
            } else {
                reward -= 1.0;
                terminal = true;
            }
        } else if (!applied.applied) {
            reward -= 1.0;
            terminal = true;
        }
        trace.samples.push_back(StepSample{features, applicable, action, reward});

        NodeType next_active = state.active_type;
        if (!applied.outputs.empty()) {
            const Node* output = board.get(applied.outputs.back());
            if (output != nullptr) {
                next_active = output->type;
            }
        }
        const bool step_success =
            applied.applied && (action != CircuitKind::Verify || applied.verified);
        state = RouterState{next_active, action, true, step_success};
        if (terminal) {
            break;
        }
    }
    if (!trace.solved && !trace.samples.empty()) {
        trace.samples.back().reward -= 0.25;
    }
    for (const StepSample& sample : trace.samples) {
        trace.total_reward += sample.reward;
    }
    return trace;
}

struct EvalOutcome {
    bool solved = false;
    int steps = 0;
    int matches = 0;
    int reference_steps = 0;
};

EvalOutcome evaluate_instance(const RouterPolicy& policy, const Instance& instance,
                              CircuitExecutor& circuits) {
    EvalOutcome outcome;
    Blackboard board = instance.board;
    const NodeId focus = instance.focus;
    const TaskKind task = instance.kind;
    RouterState state;
    const Node* focus_node = board.get(focus);
    state.active_type = focus_node == nullptr ? NodeType::Concept : focus_node->type;
    constexpr size_t kMaxSteps = 32;
    for (size_t step = 0; step < kMaxSteps; ++step) {
        CircuitRequest request;
        request.task = task;
        request.focus = focus;
        std::vector<CircuitKind> applicable;
        for (int index = 0; index < router_circuits(); ++index) {
            const CircuitKind kind = static_cast<CircuitKind>(index);
            if (circuits.can_apply(kind, board, request)) {
                applicable.push_back(kind);
            }
        }
        if (applicable.empty()) {
            break;
        }
        CircuitKind reference = CircuitKind::Verify;
        const bool has_reference =
            reference_action(board, task, focus, circuits, request, reference);
        if (has_reference) {
            ++outcome.reference_steps;
        }
        const std::vector<double> features = router_features(state);
        const RouterDecision decision =
            policy.choose(features, applicable, false, 1.0, nullptr);
        if (decision.action < 0) {
            break;
        }
        const CircuitKind action = static_cast<CircuitKind>(decision.action);
        if (has_reference && reference == action) {
            ++outcome.matches;
        }
        const CircuitResult applied = circuits.apply(action, board, request);
        ++outcome.steps;
        if (!applied.applied) {
            break;
        }
        NodeType next_active = state.active_type;
        if (!applied.outputs.empty()) {
            const Node* output = board.get(applied.outputs.back());
            if (output != nullptr) {
                next_active = output->type;
            }
        }
        const bool step_success =
            applied.applied && (action != CircuitKind::Verify || applied.verified);
        state = RouterState{next_active, action, true, step_success};
        if (action == CircuitKind::Verify) {
            outcome.solved = applied.verified;
            if (task == TaskKind::Fact && applied.verified && applied.answer.empty()) {
                continue;
            }
            break;
        }
    }
    return outcome;
}

struct EvalAggregate {
    double choice = 0.0;
    double solved = 0.0;
    double avg_steps = 0.0;
};

EvalAggregate evaluate_set(const RouterPolicy& policy,
                           const std::vector<Instance>& instances,
                           CircuitExecutor& circuits) {
    EvalAggregate aggregate;
    if (instances.empty()) {
        return aggregate;
    }
    int solved = 0;
    int steps = 0;
    int matches = 0;
    for (const Instance& instance : instances) {
        const EvalOutcome outcome = evaluate_instance(policy, instance, circuits);
        if (outcome.solved) {
            ++solved;
        }
        steps += outcome.steps;
        matches += outcome.matches;
    }
    aggregate.choice = steps == 0 ? 0.0 : static_cast<double>(matches) / steps;
    aggregate.solved = static_cast<double>(solved) / instances.size();
    aggregate.avg_steps = static_cast<double>(steps) / instances.size();
    return aggregate;
}

void cleanup_code_source(const std::filesystem::path& root) {
    std::error_code error;
    std::filesystem::remove(root / kTrainingSource, error);
    std::filesystem::remove(root / "results" / "scc" / "code" / "patched" /
                                "router_source.h",
                            error);
    std::filesystem::remove(root / "results" / "scc" / "train", error);
}

}  // namespace

RouterTrainingResult train_router(const std::filesystem::path& root, FactMemory* facts,
                                  const RouterTrainingOptions& options, Router& router) {
    RouterTrainingResult result;
    const auto started = std::chrono::steady_clock::now();
    size_t body_open = 0;
    const bool code_available = prepare_code_source(root, body_open);
    SimToolRunner simulated(root, kTrainingSource, body_open);
    ToolRunner* tools = code_available ? &simulated : nullptr;

    std::vector<std::string> questions;
    if (facts != nullptr && facts->size() > 0) {
        questions = fact_questions(*facts);
    }

    CircuitExecutor circuits(tools, facts);

    std::vector<Instance> eval_instances;
    {
        std::mt19937_64 logic_rng(0x1001ULL);
        std::mt19937_64 dialog_rng(0x2001ULL);
        for (int i = 0; i < 3; ++i) {
            eval_instances.push_back(build_logic_instance(logic_rng));
            eval_instances.push_back(build_dialog_instance(dialog_rng));
        }
        if (!questions.empty()) {
            std::vector<std::string> picked;
            for (const std::string& question : questions) {
                if (picked.empty() && question.find("vitamin") != std::string::npos) {
                    picked.push_back(question);
                } else if (picked.size() == 1 && question.find("fiber") != std::string::npos) {
                    picked.push_back(question);
                } else if (picked.size() == 2 && question.find("nutrients") != std::string::npos) {
                    picked.push_back(question);
                }
            }
            if (picked.empty()) {
                picked.push_back(questions.front());
            }
            for (const std::string& question : picked) {
                Instance instance;
                instance.kind = TaskKind::Fact;
                facts->attach_to_board(instance.board, false);
                instance.focus = instance.board.add_string_node(NodeType::Question, question);
                eval_instances.push_back(std::move(instance));
            }
        }
        if (code_available) {
            for (int i = 0; i < 2; ++i) {
                eval_instances.push_back(build_code_instance());
            }
        }
    }

    RouterPolicy& policy = router.policy();
    policy.init(options.hidden, options.seed);
    const EvalAggregate before = evaluate_set(policy, eval_instances, circuits);

    const int episodes = std::max(1, options.episodes);
    const int batch_size = std::max(1, options.batch_size);
    const int report_every = std::max(1, episodes / 10);
    const bool fact_available = facts != nullptr && !questions.empty();
    std::mt19937_64 rng(options.seed ^ 0x5EEDULL);
    std::uniform_int_distribution<int> kind_dist(0, fact_available ? 3 : 2);
    std::array<double, 4> baseline{};
    std::array<bool, 4> baseline_set{};
    int pending = 0;
    int solved_count = 0;
    long long total_steps = 0;
    int batch_episodes = 0;

    result.curve_episodes.push_back(0);
    result.curve_choice.push_back(before.choice);
    result.curve_solved.push_back(before.solved);
    result.curve_steps.push_back(before.avg_steps);

    for (int episode = 1; episode <= episodes; ++episode) {
        const int kind_index = kind_dist(rng);
        Instance instance;
        if (kind_index == 0) {
            instance = build_logic_instance(rng);
        } else if (kind_index == 1) {
            instance = build_dialog_instance(rng);
        } else if (kind_index == 2) {
            instance = build_code_instance();
        } else {
            instance = build_fact_instance(*facts, rng, questions);
        }
        if (instance.kind == TaskKind::Code && tools == nullptr) {
            continue;
        }
        EpisodeTrace trace = run_episode(policy, instance.board, instance.focus,
                                         instance.kind, circuits, rng,
                                         options.temperature);
        const int kind_slot = static_cast<int>(instance.kind);
        if (!baseline_set[static_cast<size_t>(kind_slot)]) {
            baseline[static_cast<size_t>(kind_slot)] = trace.total_reward;
            baseline_set[static_cast<size_t>(kind_slot)] = true;
        } else {
            baseline[static_cast<size_t>(kind_slot)] =
                0.95 * baseline[static_cast<size_t>(kind_slot)] +
                0.05 * trace.total_reward;
        }
        double return_value = 0.0;
        for (size_t i = trace.samples.size(); i-- > 0;) {
            const StepSample& sample = trace.samples[i];
            return_value = sample.reward + options.gamma * return_value;
            double advantage = return_value - baseline[static_cast<size_t>(kind_slot)];
            advantage = std::max(-5.0, std::min(5.0, advantage));
            policy.accumulate_gradient(sample.features, sample.applicable, sample.action,
                                       advantage, options.entropy_coef,
                                       options.temperature);
        }
        ++pending;
        ++batch_episodes;
        if (trace.solved) {
            ++solved_count;
        }
        total_steps += trace.steps;
        if (pending >= batch_size) {
            policy.step_adam(options.learning_rate, static_cast<size_t>(pending));
            pending = 0;
        }
        if (episode % report_every == 0 || episode == episodes) {
            if (pending > 0 && episode == episodes) {
                policy.step_adam(options.learning_rate, static_cast<size_t>(pending));
                pending = 0;
            }
            const EvalAggregate checkpoint = evaluate_set(policy, eval_instances, circuits);
            result.curve_episodes.push_back(episode);
            result.curve_choice.push_back(checkpoint.choice);
            result.curve_solved.push_back(checkpoint.solved);
            result.curve_steps.push_back(checkpoint.avg_steps);
            std::cout << "[scc] router_train ep=" << episode
                      << " solved=" << checkpoint.solved
                      << " choice=" << checkpoint.choice
                      << " steps=" << checkpoint.avg_steps << "\n";
        }
    }
    if (pending > 0) {
        policy.step_adam(options.learning_rate, static_cast<size_t>(pending));
    }
    const EvalAggregate after = evaluate_set(policy, eval_instances, circuits);
    const auto finished = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(finished - started).count();

    RouterMetrics metrics;
    metrics.hidden = policy.hidden();
    metrics.input_dim = router_input_dim();
    metrics.output_dim = router_output_dim();
    metrics.param_count = policy.param_count();
    metrics.trained_episodes = batch_episodes;
    metrics.train_seconds = seconds;
    metrics.before_choice = before.choice;
    metrics.after_choice = after.choice;
    metrics.before_solved = before.solved;
    metrics.after_solved = after.solved;
    metrics.before_steps = before.avg_steps;
    metrics.after_steps = after.avg_steps;
    router.set_metrics(metrics);

    result.metrics = metrics;
    result.seconds = seconds;
    result.episodes_per_second =
        seconds > 0.0 ? static_cast<double>(batch_episodes) / seconds : 0.0;
    result.train_solved_rate =
        batch_episodes == 0 ? 0.0
                            : static_cast<double>(solved_count) /
                                  static_cast<double>(batch_episodes);
    result.train_avg_steps =
        batch_episodes == 0 ? 0.0
                            : static_cast<double>(total_steps) /
                                  static_cast<double>(batch_episodes);
    metrics.train_solved_rate = result.train_solved_rate;
    metrics.train_avg_steps = result.train_avg_steps;
    router.set_metrics(metrics);
    result.metrics = metrics;

    cleanup_code_source(root);
    return result;
}

}  // namespace scc
