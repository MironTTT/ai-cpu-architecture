#pragma once
// Learned SCC router. A two-layer MLP maps the active node type, the previous
// circuit, and the previous step outcome to circuit probabilities. Applicability
// is still checked by the executor; the router chooses only among valid
// circuits. The reference priority rules below are kept for evaluation and
// diagnostics and do not drive the runtime engine.

#include "blackboard.h"
#include "circuits.h"
#include "types.h"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace scc {

struct RouterState {
    NodeType active_type = NodeType::Concept;
    CircuitKind last_circuit = CircuitKind::Verify;
    bool has_last = false;
    bool last_success = false;
};

struct RouterDecision {
    int action = -1;
    double logprob = 0.0;
    std::vector<double> probabilities;
};

struct RouterMetrics {
    int hidden = 64;
    int input_dim = 0;
    int output_dim = 0;
    int param_count = 0;
    int trained_episodes = 0;
    double train_seconds = 0.0;
    double before_choice = 0.0;
    double after_choice = 0.0;
    double before_solved = 0.0;
    double after_solved = 0.0;
    double before_steps = 0.0;
    double after_steps = 0.0;
    double train_solved_rate = 0.0;
    double train_avg_steps = 0.0;
};

int router_node_types();
int router_circuits();
int router_input_dim();
int router_output_dim();
std::vector<double> router_features(const RouterState& state);

class RouterPolicy {
public:
    RouterPolicy();

    void init(int hidden, uint64_t seed);
    int hidden() const { return hidden_; }
    int param_count() const { return static_cast<int>(params_.size()); }
    const std::vector<double>& weights() const { return params_; }
    void set_weights(const std::vector<double>& weights);

    RouterDecision choose(const std::vector<double>& features,
                          const std::vector<CircuitKind>& applicable,
                          bool sample, double temperature,
                          std::mt19937_64* rng) const;
    void accumulate_gradient(const std::vector<double>& features,
                             const std::vector<CircuitKind>& applicable,
                             CircuitKind action, double advantage,
                             double entropy_coef, double temperature);
    void step_adam(double learning_rate, size_t batch_size);
    void zero_grad();

private:
    void forward(const std::vector<double>& features, std::vector<double>& hidden,
                 std::vector<double>& logits) const;

    int hidden_ = 64;
    std::vector<double> params_;
    std::vector<double> grads_;
    std::vector<double> adam_m_;
    std::vector<double> adam_v_;
    int adam_t_ = 0;
};

class Router {
public:
    Router();

    bool load(const std::string& path, std::string* error = nullptr);
    bool save(const std::string& path, const RouterMetrics& metrics) const;
    bool loaded() const { return loaded_; }
    const RouterPolicy& policy() const { return policy_; }
    RouterPolicy& policy() { return policy_; }
    const RouterMetrics& metrics() const { return metrics_; }
    void set_metrics(const RouterMetrics& metrics) { metrics_ = metrics; }

    RouterDecision decide(const RouterState& state,
                          const std::vector<CircuitKind>& applicable,
                          bool sample, double temperature,
                          std::mt19937_64* rng) const;
    std::vector<double> probabilities(const RouterState& state,
                                      double temperature = 1.0) const;

    static const char* default_relative_path() { return "results/scc/router.txt"; }

private:
    RouterPolicy policy_;
    RouterMetrics metrics_;
    bool loaded_ = false;
};

std::vector<CircuitKind> reference_candidates(const Blackboard& board, TaskKind task,
                                              NodeId focus);
bool reference_action(const Blackboard& board, TaskKind task, NodeId focus,
                      const CircuitExecutor& circuits, const CircuitRequest& request,
                      CircuitKind& out);

}  // namespace scc
