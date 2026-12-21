#include "engine.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace scc {

Engine::Engine(Blackboard& board, ToolRunner* tools, FactMemory* facts,
               const Router* router)
    : board_(board), router_(router != nullptr ? router : &owned_router_),
      circuits_(tools, facts) {
    if (router == nullptr) {
        router_ = &owned_router_;
    }
}

SolveResult Engine::solve(TaskKind task, NodeId focus, size_t max_steps) {
    SolveResult result;
    const auto started = std::chrono::steady_clock::now();
    result.max_active_bytes = board_.working_set_bytes();

    RouterState state;
    const Node* focus_node = board_.get(focus);
    state.active_type = focus_node == nullptr ? NodeType::Concept : focus_node->type;
    state.has_last = false;
    state.last_success = false;

    for (size_t step = 0; step < max_steps; ++step) {
        CircuitRequest request;
        request.task = task;
        request.focus = focus;

        std::vector<CircuitKind> applicable;
        for (int index = 0; index < router_circuits(); ++index) {
            const CircuitKind kind = static_cast<CircuitKind>(index);
            if (circuits_.can_apply(kind, board_, request)) {
                applicable.push_back(kind);
            }
        }
        if (applicable.empty()) {
            result.detail = "no applicable route";
            break;
        }

        const RouterDecision decision = router_->decide(state, applicable, false, 1.0, nullptr);
        if (decision.action < 0) {
            result.detail = "router returned no action";
            break;
        }
        const CircuitKind choice = static_cast<CircuitKind>(decision.action);

        std::vector<std::pair<double, CircuitKind>> ranked;
        ranked.reserve(applicable.size());
        for (const CircuitKind kind : applicable) {
            ranked.emplace_back(decision.probabilities[static_cast<size_t>(kind)], kind);
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });

        const auto step_started = std::chrono::steady_clock::now();
        CircuitResult applied = circuits_.apply(choice, board_, request);
        const auto step_finished = std::chrono::steady_clock::now();
        if (!applied.applied) {
            result.detail = "routed circuit could not apply";
            break;
        }

        StepRecord record;
        record.index = result.steps.size() + 1;
        record.turn = 1;
        record.circuit = choice;
        record.name = circuit_name(choice);
        record.condition = "learned";
        record.active_type = to_string(state.active_type);
        record.probability = decision.probabilities[static_cast<size_t>(choice)];
        for (size_t i = 0; i < ranked.size() && i < 3; ++i) {
            record.route.push_back(circuit_name(ranked[i].second));
        }
        record.outputs = applied.outputs;
        record.verified = applied.verified;
        record.answer_present = !applied.answer.empty();
        record.detail = applied.detail;
        record.answer = applied.answer;
        record.active_bytes = board_.working_set_bytes();
        record.milliseconds = std::chrono::duration<double, std::milli>(
                                  step_finished - step_started)
                                  .count();
        result.steps.push_back(std::move(record));
        result.max_active_bytes =
            std::max(result.max_active_bytes, board_.working_set_bytes());

        NodeType next_active = state.active_type;
        if (!applied.outputs.empty()) {
            const Node* output = board_.get(applied.outputs.back());
            if (output != nullptr) {
                next_active = output->type;
            }
        }
        const bool step_success =
            applied.applied && (choice != CircuitKind::Verify || applied.verified);
        const bool fact_evidence =
            task == TaskKind::Fact && choice == CircuitKind::Verify &&
            applied.verified && applied.answer.empty();
        state = RouterState{next_active, choice, true, step_success};

        if (choice == CircuitKind::Verify) {
            if (fact_evidence) {
                continue;
            }
            result.solved = applied.verified;
            result.answer = applied.answer;
            result.detail = applied.detail;
            const auto finished = std::chrono::steady_clock::now();
            result.seconds = std::chrono::duration<double>(finished - started).count();
            result.final_active_bytes = board_.working_set_bytes();
            result.hot_nodes = board_.hot_count();
            result.cold_nodes = board_.cold_count();
            result.edges = board_.edge_count();
            return result;
        }
        if (result.steps.size() >= max_steps) {
            result.detail = "step limit reached";
            break;
        }
    }

    const auto finished = std::chrono::steady_clock::now();
    result.seconds = std::chrono::duration<double>(finished - started).count();
    result.final_active_bytes = board_.working_set_bytes();
    result.hot_nodes = board_.hot_count();
    result.cold_nodes = board_.cold_count();
    result.edges = board_.edge_count();
    return result;
}

}  // namespace scc
