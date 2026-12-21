#include "report.h"

#include "platform.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <string_view>

namespace scc {

namespace {

constexpr size_t kTargetActiveBytes = 12u * 1024u * 1024u;

std::string json_escape(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::ostringstream hex;
                    hex << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c);
                    out += hex.str();
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string number(double value, int precision = 6) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

const char* json_bool(bool value) {
    return value ? "true" : "false";
}

}  // namespace

Metrics compute_metrics(const std::vector<DemoTask>& tasks) {
    Metrics metrics;
    metrics.tasks = tasks.size();
    size_t solved_steps = 0;
    for (const DemoTask& task : tasks) {
        metrics.total_steps += task.steps.size();
        metrics.total_seconds += task.seconds;
        metrics.max_active_bytes = std::max(metrics.max_active_bytes, task.max_active_bytes);
        if (task.solved) {
            ++metrics.solved_tasks;
            solved_steps += task.steps.size();
        }
    }
    metrics.solved_pct = metrics.tasks == 0
        ? 0.0
        : 100.0 * static_cast<double>(metrics.solved_tasks) /
              static_cast<double>(metrics.tasks);
    metrics.avg_steps = metrics.solved_tasks == 0
        ? 0.0
        : static_cast<double>(solved_steps) / static_cast<double>(metrics.solved_tasks);
    metrics.steps_per_second = metrics.total_seconds > 0.0
        ? static_cast<double>(metrics.total_steps) / metrics.total_seconds
        : 0.0;
    metrics.avg_latency_ms = metrics.tasks == 0
        ? 0.0
        : 1000.0 * metrics.total_seconds / static_cast<double>(metrics.tasks);
    metrics.process_working_set_bytes = process_working_set_bytes();
    metrics.active_within_target = metrics.max_active_bytes < kTargetActiveBytes;
    return metrics;
}

std::string compressed_chain(const DemoTask& task) {
    std::string out;
    for (size_t i = 0; i < task.steps.size();) {
        size_t count = 1;
        while (i + count < task.steps.size() &&
               task.steps[i + count].name == task.steps[i].name) {
            ++count;
        }
        if (!out.empty()) {
            out.push_back('>');
        }
        out += task.steps[i].name;
        if (count > 1) {
            out += "x" + std::to_string(count);
        }
        i += count;
    }
    return out;
}

std::string summary_json(const std::vector<DemoTask>& tasks,
                         const std::vector<CircuitSpec>& specs,
                         const Metrics& metrics) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\n";
    out << "  \"schema\": 1,\n";
    out << "  \"prototype\": \"scc\",\n";
    out << "  \"circuit_count\": " << specs.size() << ",\n";
    out << "  \"circuits\": [\n";
    for (size_t i = 0; i < specs.size(); ++i) {
        const CircuitSpec& spec = specs[i];
        out << "    {\"name\": \"" << json_escape(spec.name) << "\", ";
        out << "\"inputs\": [";
        for (size_t j = 0; j < spec.inputs.size(); ++j) {
            if (j != 0) {
                out << ", ";
            }
            out << "\"" << json_escape(spec.inputs[j]) << "\"";
        }
        out << "], \"outputs\": [";
        for (size_t j = 0; j < spec.outputs.size(); ++j) {
            if (j != 0) {
                out << ", ";
            }
            out << "\"" << json_escape(spec.outputs[j]) << "\"";
        }
        out << "], \"side_effects\": [";
        for (size_t j = 0; j < spec.side_effects.size(); ++j) {
            if (j != 0) {
                out << ", ";
            }
            out << "\"" << json_escape(spec.side_effects[j]) << "\"";
        }
        out << "]}" << (i + 1 == specs.size() ? "" : ",") << "\n";
    }
    out << "  ],\n";

    out << "  \"tasks\": [\n";
    for (size_t t = 0; t < tasks.size(); ++t) {
        const DemoTask& task = tasks[t];
        out << "    {\n";
        out << "      \"id\": \"" << json_escape(task.id) << "\",\n";
        out << "      \"kind\": \"" << to_string(task.kind) << "\",\n";
        out << "      \"solved\": " << json_bool(task.solved) << ",\n";
        out << "      \"steps\": " << task.steps.size() << ",\n";
        out << "      \"seconds\": " << number(task.seconds) << ",\n";
        out << "      \"steps_per_second\": "
            << number(task.seconds > 0.0
                          ? static_cast<double>(task.steps.size()) / task.seconds
                          : 0.0)
            << ",\n";
        out << "      \"answer\": \"" << json_escape(task.answer) << "\",\n";
        out << "      \"detail\": \"" << json_escape(task.detail) << "\",\n";
        out << "      \"max_active_bytes\": " << task.max_active_bytes << ",\n";
        out << "      \"final_active_bytes\": " << task.final_active_bytes << ",\n";
        out << "      \"hot_nodes\": " << task.hot_nodes << ",\n";
        out << "      \"cold_nodes\": " << task.cold_nodes << ",\n";
        out << "      \"edges\": " << task.edges << ",\n";
        out << "      \"chain\": [";
        for (size_t i = 0; i < task.steps.size(); ++i) {
            if (i != 0) {
                out << ", ";
            }
            out << "\"" << json_escape(task.steps[i].name) << "\"";
        }
        out << "],\n";
        out << "      \"turn_answers\": [";
        for (size_t i = 0; i < task.turn_answers.size(); ++i) {
            if (i != 0) {
                out << ", ";
            }
            out << "\"" << json_escape(task.turn_answers[i]) << "\"";
        }
        out << "],\n";
        out << "      \"trace\": [\n";
        for (size_t i = 0; i < task.steps.size(); ++i) {
            const StepRecord& step = task.steps[i];
            out << "        {\"step\": " << step.index;
            out << ", \"turn\": " << step.turn;
            out << ", \"circuit\": \"" << json_escape(step.name) << "\"";
            out << ", \"condition\": \"" << json_escape(step.condition) << "\"";
            out << ", \"route\": [";
            for (size_t j = 0; j < step.route.size(); ++j) {
                if (j != 0) {
                    out << ", ";
                }
                out << "\"" << json_escape(step.route[j]) << "\"";
            }
            out << "]";
            out << ", \"verified\": " << json_bool(step.verified);
            out << ", \"active_bytes\": " << step.active_bytes;
            out << ", \"milliseconds\": " << number(step.milliseconds, 4);
            out << ", \"detail\": \"" << json_escape(step.detail) << "\"";
            out << ", \"answer\": \"" << json_escape(step.answer) << "\"";
            out << ", \"outputs\": [";
            for (size_t j = 0; j < step.outputs.size(); ++j) {
                if (j != 0) {
                    out << ", ";
                }
                out << step.outputs[j];
            }
            out << "]}";
            out << (i + 1 == task.steps.size() ? "" : ",") << "\n";
        }
        out << "      ]\n";
        out << "    }" << (t + 1 == tasks.size() ? "" : ",") << "\n";
    }
    out << "  ],\n";

    out << "  \"metrics\": {\n";
    out << "    \"tasks\": " << metrics.tasks << ",\n";
    out << "    \"solved_tasks\": " << metrics.solved_tasks << ",\n";
    out << "    \"solved_pct\": " << number(metrics.solved_pct, 2) << ",\n";
    out << "    \"total_steps\": " << metrics.total_steps << ",\n";
    out << "    \"avg_steps\": " << number(metrics.avg_steps, 4) << ",\n";
    out << "    \"total_seconds\": " << number(metrics.total_seconds) << ",\n";
    out << "    \"steps_per_second\": " << number(metrics.steps_per_second, 2) << ",\n";
    out << "    \"avg_latency_ms\": " << number(metrics.avg_latency_ms, 3) << ",\n";
    out << "    \"max_active_bytes\": " << metrics.max_active_bytes << ",\n";
    out << "    \"max_active_mb\": " << number(
               static_cast<double>(metrics.max_active_bytes) / (1024.0 * 1024.0), 6)
        << ",\n";
    out << "    \"target_active_bytes\": " << kTargetActiveBytes << ",\n";
    out << "    \"active_within_target\": "
        << json_bool(metrics.active_within_target) << ",\n";
    out << "    \"process_working_set_bytes\": " << metrics.process_working_set_bytes << ",\n";
    out << "    \"process_working_set_mb\": "
        << number(static_cast<double>(metrics.process_working_set_bytes) /
                      (1024.0 * 1024.0),
                  3)
        << "\n";
    out << "  },\n";

    out << "  \"limits\": [\n";
    const char* limits[] = {
        "Hand-written circuits and a priority router only; no learned router.",
        "Dialogue replies are composed by NEXT_TOKEN from authored token chains; unknown input has no chain.",
        "Logic covers positive rules over flat predicate atoms with variables; no negation, equality, functions, or cycle guard.",
        "The code demo edits one function in one header and validates compilation of that header, not a full project build.",
        "Compiler and Python subprocess startup are included in code task latency.",
        "Active working set is the hot-pool estimate plus incident edges; process_working_set_bytes is reported separately.",
    };
    for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); ++i) {
        out << "    \"" << limits[i] << "\"" << (i + 1 == sizeof(limits) / sizeof(limits[0]) ? "" : ",")
            << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    return out.str();
}

void print_report(const std::vector<DemoTask>& tasks, const Metrics& metrics, bool trace) {
    std::cout << "[scc] tasks=" << metrics.tasks
              << " solved=" << metrics.solved_tasks
              << " pct=" << number(metrics.solved_pct, 1)
              << " total_steps=" << metrics.total_steps
              << " avg_steps=" << number(metrics.avg_steps, 2) << "\n";
    std::cout << "[scc] steps_per_s=" << number(metrics.steps_per_second, 1)
              << " total_s=" << number(metrics.total_seconds, 6)
              << " avg_ms=" << number(metrics.avg_latency_ms, 3) << "\n";
    std::cout << "[scc] active_max=" << metrics.max_active_bytes
              << " B (" << number(static_cast<double>(metrics.max_active_bytes) /
                                      (1024.0 * 1024.0),
                                  6)
              << " MB) target=12.000000 MB active_ok="
              << (metrics.active_within_target ? 1 : 0)
              << " process_ws=" << metrics.process_working_set_bytes << " B\n";

    for (const DemoTask& task : tasks) {
        std::cout << "[scc] task=" << task.id
                  << " kind=" << to_string(task.kind)
                  << " solved=" << (task.solved ? 1 : 0)
                  << " steps=" << task.steps.size()
                  << " ms=" << number(task.seconds * 1000.0, 3)
                  << " active_max=" << task.max_active_bytes
                  << " chain=" << compressed_chain(task) << "\n";
        if (!task.answer.empty()) {
            std::cout << "[scc] answer[" << task.id << "]=" << task.answer << "\n";
        }
        if (!task.detail.empty()) {
            std::cout << "[scc] detail[" << task.id << "]=" << task.detail << "\n";
        }
        if (trace) {
            for (const StepRecord& step : task.steps) {
                std::cout << "[scc] step task=" << task.id
                          << " turn=" << step.turn
                          << " n=" << step.index
                          << " circuit=" << step.name
                          << " verified=" << (step.verified ? 1 : 0)
                          << " active=" << step.active_bytes
                          << " ms=" << number(step.milliseconds, 4)
                          << " detail=" << step.detail << "\n";
            }
        }
    }
}

}  // namespace scc
