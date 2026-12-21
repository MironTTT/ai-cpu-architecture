#include "circuits.h"
#include "demos.h"
#include "report.h"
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
        << "scc.exe [--demo] [--selftest] [--circuits] [--trace] [--json PATH] "
           "[--no-json] [--root PATH]\n";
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

}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    bool run_demo = false;
    bool run_selftest = false;
    bool show_circuits = false;
    bool trace = false;
    bool write_json = true;
    bool help = false;
    fs::path root_override;
    fs::path json_path = "results/scc/summary.json";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--demo") {
            run_demo = true;
        } else if (arg == "--selftest") {
            run_selftest = true;
        } else if (arg == "--circuits") {
            show_circuits = true;
        } else if (arg == "--trace") {
            trace = true;
        } else if (arg == "--no-json") {
            write_json = false;
        } else if (arg == "--json") {
            if (i + 1 >= argc) {
                std::cerr << "[scc] error=missing path after --json\n";
                return 2;
            }
            json_path = argv[++i];
        } else if (arg == "--root") {
            if (i + 1 >= argc) {
                std::cerr << "[scc] error=missing path after --root\n";
                return 2;
            }
            root_override = argv[++i];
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
    if (!run_demo && !run_selftest && !show_circuits) {
        run_demo = true;
    }


    std::error_code error;
    fs::path root = root_override.empty() ? detect_root(argv[0]) : fs::absolute(root_override, error);
    if (!fs::exists(root / "src" / "scc" / "scc_ast_tool.py")) {
        std::cerr << "[scc] error=project root not found: " << root.string() << "\n";
        return 2;
    }

    int exit_code = 0;
    if (show_circuits) {
        scc::CircuitExecutor executor(nullptr);
        print_circuits(executor.specs());
    }

    if (run_selftest) {
        const scc::SelfTestReport report = scc::run_selftests();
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
        const std::vector<scc::DemoTask> tasks = scc::run_demos(root);
        const scc::Metrics metrics = scc::compute_metrics(tasks);
        scc::print_report(tasks, metrics, trace);
        if (write_json) {
            const fs::path destination = json_path.is_absolute() ? json_path : (root / json_path);
            scc::CircuitExecutor executor(nullptr);
            const std::string json = scc::summary_json(tasks, executor.specs(), metrics);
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
