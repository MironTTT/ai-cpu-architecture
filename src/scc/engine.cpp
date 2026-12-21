#include "engine.h"

#include <algorithm>
#include <chrono>

namespace scc {

Engine::Engine(Blackboard& board, ToolRunner* tools)
    : board_(board), circuits_(tools) {}

SolveResult Engine::solve(TaskKind task, NodeId focus, size_t max_steps) {
    SolveResult result;
    const auto started = std::chrono::steady_clock::now();
    result.max_active_bytes = board_.working_set_bytes();

    for (size_t step = 0; step < max_steps; ++step) {
        const auto candidates = router_.candidates(board_, task, focus);
        if (candidates.empty()) {
            result.detail = "no applicable route";
            break;
        }
        CircuitRequest request;
        request.task = task;
        request.focus = focus;

        bool acted = false;
        for (const RouterCandidate& candidate : candidates) {
            if (!circuits_.can_apply(candidate.circuit, board_, request)) {
                continue;
            }
            const auto step_started = std::chrono::steady_clock::now();
            const size_t active_before = board_.working_set_bytes();
            CircuitResult applied = circuits_.apply(candidate.circuit, board_, request);
            const auto step_finished = std::chrono::steady_clock::now();
            if (!applied.applied) {
                continue;
            }
            StepRecord record;
            record.index = result.steps.size() + 1;
            record.turn = 1;
            record.circuit = candidate.circuit;
            record.name = circuit_name(candidate.circuit);
            record.condition = candidate.condition;
            for (const RouterCandidate& option : candidates) {
                record.route.push_back(circuit_name(option.circuit));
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
            (void)active_before;
            result.steps.push_back(std::move(record));
            result.max_active_bytes = std::max(result.max_active_bytes, board_.working_set_bytes());
            acted = true;

            if (candidate.circuit == CircuitKind::Verify) {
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
            break;
        }
        if (!acted) {
            result.detail = "routed circuits could not apply";
            break;
        }
        if (result.steps.size() >= max_steps) {
            result.detail = "step limit reached";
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
