#pragma once
// Subprocess bridge for CALL_TOOL. The bridge reuses the existing Python AST
// parser and MSVC/g++ compiler through scc_ast_tool.py.

#include <filesystem>
#include <string>
#include <vector>

namespace scc {

struct ToolResult {
    bool launched = false;
    int exit_code = -1;
    std::string output;
};

class ToolRunner {
public:
    explicit ToolRunner(std::filesystem::path root);

    ToolResult ast_find(const std::string& file, const std::string& target) const;
    ToolResult compile(const std::string& file, const std::string& label) const;
    ToolResult check_log(const std::string& file, const std::string& target) const;

    const std::filesystem::path& root() const { return root_; }
    bool python_available() const;

private:
    ToolResult run_python(const std::vector<std::string>& args) const;

    std::filesystem::path root_;
    std::filesystem::path tool_;
    std::string python_;
};

}  // namespace scc
