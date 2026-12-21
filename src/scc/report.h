#pragma once
// Metrics and JSON report for the SCC prototype.

#include "circuits.h"
#include "demos.h"
#include "router.h"
#include "router_train.h"

#include <cstddef>
#include <string>
#include <vector>

namespace scc {

struct Metrics {
    size_t tasks = 0;
    size_t solved_tasks = 0;
    double solved_pct = 0.0;
    size_t total_steps = 0;
    double avg_steps = 0.0;
    double total_seconds = 0.0;
    double steps_per_second = 0.0;
    double avg_latency_ms = 0.0;
    size_t max_active_bytes = 0;
    size_t process_working_set_bytes = 0;
    bool active_within_target = true;
};

struct ReportExtras {
    bool router_present = false;
    RouterMetrics router;
    double episodes_per_second = 0.0;
    double train_solved_rate = 0.0;
    double train_avg_steps = 0.0;
    std::vector<int> curve_episodes;
    std::vector<double> curve_choice;
    std::vector<double> curve_solved;
    std::vector<double> curve_steps;
    size_t fact_records = 0;
    size_t fact_bare_bytes = 0;
};

Metrics compute_metrics(const std::vector<DemoTask>& tasks);

std::string summary_json(const std::vector<DemoTask>& tasks,
                         const std::vector<CircuitSpec>& specs,
                         const Metrics& metrics,
                         const ReportExtras& extras);

std::string compressed_chain(const DemoTask& task);
void print_report(const std::vector<DemoTask>& tasks, const Metrics& metrics,
                  bool trace, const ReportExtras& extras);
std::string router_report_json(const RouterTrainingResult& training,
                               const RouterMetrics& metrics);

}  // namespace scc
