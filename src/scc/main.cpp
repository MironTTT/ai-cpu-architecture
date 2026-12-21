#include "circuits.h"
#include "demos.h"
#include "facts.h"
#include "report.h"
#include "router.h"
#include "router_train.h"
#include "selftest.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::filesystem::path detect_root(const char* argv0) {
    namespace fs = std::filesystem;
    std::error_code error;
    const fs::path executable = fs::absolute(argv0, error);
    if (!error) {
        const fs::path candidate = executable.parent_path().parent_path().parent_path();
        if (fs::exists(candidate / "src" / "scc" / "scc_ast_tool.py") &&
            fs::exists(candidate / "src" / "cpp" / "graph.h")) {
            return fs::weakly_canonical(candidate, error);
        }
    }
    const fs::path cwd = fs::current_path(error);
    if (!error && fs::exists(cwd / "src" / "scc" / "scc_ast_tool.py")) {
        return cwd;
    }
    return executable.parent_path().parent_path().parent_path();
}

void print_usage() {
    std::cout
        << "scc.exe [--demo] [--selftest] [--circuits] [--train-router] [--trace] "
           "[--episodes N] [--hidden N] [--seed N] [--router PATH] "
           "[--router-report PATH] [--facts PATH] [--json PATH] [--no-json] "
           "[--root PATH]\n";
}

void print_circuits(const std::vector<scc::CircuitSpec>& specs) {
    std::cout << "[scc] circuits=" << specs.size() << "\n";
    for (const scc::CircuitSpec& spec : specs) {
        std::cout << "[scc] circuit=" << spec.name << " inputs=[";
        for (size_t i = 0; i < spec.inputs.size(); ++i) {
            if (i != 0) {
                std::cout << "; ";
            }
            std::cout << spec.inputs[i];
        }
        std::cout << "] outputs=[";
        for (size_t i = 0; i < spec.outputs.size(); ++i) {
            if (i != 0) {
                std::cout << "; ";
            }
            std::cout << spec.outputs[i];
        }
        std::cout << "] effects=[";
        for (size_t i = 0; i < spec.side_effects.size(); ++i) {
            if (i != 0) {
                std::cout << "; ";
            }
            std::cout << spec.side_effects[i];
        }
        std::cout << "]\n";
    }
}

bool write_text(const std::filesystem::path& path, const std::string& text) {
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    return output.good();
}

std::filesystem::path resolve_path(const std::filesystem::path& root,
                                   const std::filesystem::path& value) {
    return value.is_absolute() ? value : (root / value);
}

bool parse_int(const char* text, int& out) {
    try {
        size_t consumed = 0;
        const int value = std::stoi(text, &consumed, 10);
        if (consumed != std::string(text).size()) {
            return false;
        }
        out = value;
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u64(const char* text, uint64_t& out) {
    try {
        size_t consumed = 0;
        const unsigned long long value = std::stoull(text, &consumed, 10);
        if (consumed != std::string(text).size()) {
            return false;
        }
        out = static_cast<uint64_t>(value);
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    bool run_demo = false;
    bool run_selftest = false;
    bool show_circuits = false;
    bool train_router_flag = false;
    bool trace = false;
    bool write_json = true;
    bool help = false;
    fs::path root_override;
    fs::path json_path = "results/scc/summary.json";
    fs::path router_override;
    fs::path router_report_path = "results/scc/router_train.json";
    fs::path facts_override;
    scc::RouterTrainingOptions training_options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const char* option) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "[scc] error=missing path after " << option << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--demo") {
            run_demo = true;
        } else if (arg == "--selftest") {
            run_selftest = true;
        } else if (arg == "--circuits") {
            show_circuits = true;
        } else if (arg == "--train-router") {
            train_router_flag = true;
        } else if (arg == "--trace") {
            trace = true;
        } else if (arg == "--no-json") {
            write_json = false;
        } else if (arg == "--json") {
            const char* value = require_value("--json");
            if (value == nullptr) {
                return 2;
            }
            json_path = value;
        } else if (arg == "--root") {
            const char* value = require_value("--root");
            if (value == nullptr) {
                return 2;
            }
            root_override = value;
        } else if (arg == "--router") {
            const char* value = require_value("--router");
            if (value == nullptr) {
                return 2;
            }
            router_override = value;
        } else if (arg == "--router-report") {
            const char* value = require_value("--router-report");
            if (value == nullptr) {
                return 2;
            }
            router_report_path = value;
        } else if (arg == "--facts") {
            const char* value = require_value("--facts");
            if (value == nullptr) {
                return 2;
            }
            facts_override = value;
        } else if (arg == "--episodes") {
            const char* value = require_value("--episodes");
            if (value == nullptr || !parse_int(value, training_options.episodes)) {
                std::cerr << "[scc] error=invalid --episodes value\n";
                return 2;
            }
        } else if (arg == "--hidden") {
            const char* value = require_value("--hidden");
            if (value == nullptr || !parse_int(value, training_options.hidden)) {
                std::cerr << "[scc] error=invalid --hidden value\n";
                return 2;
            }
        } else if (arg == "--seed") {
            const char* value = require_value("--seed");
            if (value == nullptr || !parse_u64(value, training_options.seed)) {
                std::cerr << "[scc] error=invalid --seed value\n";
                return 2;
            }
        } else if (arg == "--help" || arg == "-h") {
            help = true;
        } else {
            std::cerr << "[scc] error=unknown argument " << arg << "\n";
            print_usage();
            return 2;
        }
    }
    if (help) {
        print_usage();
        return 0;
    }
    if (!run_demo && !run_selftest && !show_circuits && !train_router_flag) {
        run_demo = true;
    }

    std::error_code error;
    fs::path root = root_override.empty() ? detect_root(argv[0])
                                          : fs::absolute(root_override, error);
    if (!fs::exists(root / "src" / "scc" / "scc_ast_tool.py")) {
        std::cerr << "[scc] error=project root not found: " << root.string() << "\n";
        return 2;
    }

    const fs::path router_file = router_override.empty()
                                     ? resolve_path(root, scc::Router::default_relative_path())
                                     : resolve_path(root, router_override);
    const fs::path router_report = resolve_path(root, router_report_path);
    const fs::path facts_file = facts_override.empty()
                                    ? resolve_path(root, "data/scc/facts.csv")
                                    : resolve_path(root, facts_override);

    scc::FactMemory facts;
    std::string facts_error;
    const bool facts_loaded = facts.load_csv(facts_file.string(), facts_error);
    if (facts_loaded) {
        std::cout << "[scc] facts=loaded records=" << facts.size()
                  << " bare_bytes=" << facts.bare_bytes() << "\n";
    } else {
        std::cout << "[scc] facts=unavailable error=" << facts_error << "\n";
    }

    scc::Router router;
    std::string router_error;
    bool router_loaded = router.load(router_file.string(), &router_error);
    const bool needs_router = run_demo || run_selftest;
    const bool do_train = train_router_flag || (needs_router && !router_loaded);
    scc::RouterTrainingResult training;
    bool trained_now = false;
    int exit_code = 0;

    if (do_train) {
        if (!router_loaded && !router_error.empty() && fs::exists(router_file)) {
            std::cout << "[scc] router=reload_needed reason=" << router_error << "\n";
        }
        training = scc::train_router(root, facts_loaded ? &facts : nullptr,
                                     training_options, router);
        trained_now = true;
        if (!router.save(router_file.string(), training.metrics)) {
            std::cerr << "[scc] error=router save failed: " << router_file.string() << "\n";
            exit_code = 1;
        } else {
            std::cout << "[scc] router_file="
                      << fs::relative(router_file, root, error).generic_string() << "\n";
            std::cout << "[scc] router_train seconds=" << training.seconds
                      << " episodes_per_s=" << training.episodes_per_second
                      << " solved=" << training.train_solved_rate
                      << " steps=" << training.train_avg_steps << "\n";
        }
        if (write_json) {
            if (!write_text(router_report,
                            scc::router_report_json(training, training.metrics))) {
                std::cerr << "[scc] error=router report write failed: "
                          << router_report.string() << "\n";
                exit_code = 1;
            }
        }
        std::string load_error;
        router_loaded = router.load(router_file.string(), &load_error);
        if (!router_loaded) {
            std::cerr << "[scc] error=router reload failed: " << load_error << "\n";
            exit_code = 1;
        }
    }
    if (router_loaded) {
        std::cout << "[scc] router=loaded params=" << router.metrics().param_count
                  << " hidden=" << router.metrics().hidden
                  << " input=" << router.metrics().input_dim
                  << " output=" << router.metrics().output_dim << "\n";
    }

    if (show_circuits) {
        scc::CircuitExecutor executor(nullptr);
        print_circuits(executor.specs());
    }

    if (run_selftest) {
        const scc::SelfTestReport report =
            scc::run_selftests(root, router_loaded ? &router : nullptr);
        std::cout << "[scc] selftest passed=" << report.passed
                  << " failed=" << report.failed << "\n";
        for (const std::string& failure : report.failures) {
            std::cout << "[scc] selftest_failure=" << failure << "\n";
        }
        if (report.failed != 0) {
            exit_code = 1;
        }
    }

    if (run_demo) {
        const std::vector<scc::DemoTask> tasks =
            scc::run_demos(root, router_loaded ? &router : nullptr,
                           facts_loaded ? &facts : nullptr);
        const scc::Metrics metrics = scc::compute_metrics(tasks);
        scc::ReportExtras extras;
        extras.router_present = router_loaded;
        extras.router = router.metrics();
        extras.episodes_per_second =
            extras.router.train_seconds > 0.0
                ? static_cast<double>(extras.router.trained_episodes) /
                      extras.router.train_seconds
                : 0.0;
        extras.train_solved_rate = extras.router.train_solved_rate;
        extras.train_avg_steps = extras.router.train_avg_steps;
        extras.fact_records = facts_loaded ? facts.size() : 0;
        extras.fact_bare_bytes = facts_loaded ? facts.bare_bytes() : 0;
        if (trained_now) {
            extras.curve_episodes = training.curve_episodes;
            extras.curve_choice = training.curve_choice;
            extras.curve_solved = training.curve_solved;
            extras.curve_steps = training.curve_steps;
        }
        scc::print_report(tasks, metrics, trace, extras);
        if (write_json) {
            const fs::path destination = resolve_path(root, json_path);
            scc::CircuitExecutor executor(nullptr);
            const std::string json =
                scc::summary_json(tasks, executor.specs(), metrics, extras);
            if (!write_text(destination, json)) {
                std::cerr << "[scc] error=json write failed: " << destination.string() << "\n";
                exit_code = 1;
            } else {
                fs::path display = destination;
                const fs::path relative = fs::relative(destination, root, error);
                if (!error && !relative.empty()) {
                    display = relative;
                }
                std::cout << "[scc] json=" << display.generic_string() << "\n";
            }
        }
        if (metrics.solved_tasks != metrics.tasks || !metrics.active_within_target) {
            exit_code = 1;
        }
    }
    return exit_code;
}
