#pragma once
// Policy-gradient training for the learned SCC router. Episodes are built from
// the four task families; the terminal reward comes from the verifier result,
// with potential-based shaping from blackboard progress.

#include "facts.h"
#include "router.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace scc {

struct RouterTrainingOptions {
    int episodes = 6000;
    int hidden = 64;
    int batch_size = 32;
    double learning_rate = 0.01;
    double entropy_coef = 0.02;
    double gamma = 0.97;
    double temperature = 1.0;
    uint64_t seed = 42;
};

struct RouterTrainingResult {
    RouterMetrics metrics;
    double seconds = 0.0;
    double episodes_per_second = 0.0;
    double train_solved_rate = 0.0;
    double train_avg_steps = 0.0;
    std::vector<int> curve_episodes;
    std::vector<double> curve_choice;
    std::vector<double> curve_solved;
    std::vector<double> curve_steps;
};

RouterTrainingResult train_router(const std::filesystem::path& root, FactMemory* facts,
                                  const RouterTrainingOptions& options, Router& router);

}  // namespace scc
