#include "tools.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#define SCC_POPEN popen
#define SCC_PCLOSE pclose
#endif

namespace scc {

namespace {

#ifdef _WIN32

std::wstring widen(const std::string& text) {
    if (text.empty()) {
        return {};
    }
    const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(),
                                         static_cast<int>(text.size()), nullptr, 0);
    if (size <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                        out.data(), size);
    return out;
}

std::wstring quote_windows_arg(const std::wstring& arg) {
    if (arg.empty()) {
        return L"\"\"";
    }
    if (arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out = L"\"";
    size_t backslashes = 0;
    for (const wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        if (c == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
            backslashes = 0;
            continue;
        }
        out.append(backslashes, L'\\');
        backslashes = 0;
        out.push_back(c);
    }
    out.append(backslashes * 2, L'\\');
    out.push_back(L'"');
    return out;
}

ToolResult run_process(const std::vector<std::string>& argv, const std::filesystem::path& cwd) {
    ToolResult result;
    if (argv.empty()) {
        result.output = "ok=0\nerror=empty tool command";
        return result;
    }
    std::wstring command;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i != 0) {
            command.push_back(L' ');
        }
        command += quote_windows_arg(widen(argv[i]));
    }

    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE read_handle = nullptr;
    HANDLE write_handle = nullptr;
    if (CreatePipe(&read_handle, &write_handle, &security, 0) == 0) {
        result.output = "ok=0\nerror=CreatePipe failed";
        return result;
    }
    SetHandleInformation(read_handle, HANDLE_FLAG_INHERIT, 0);

    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = nul == INVALID_HANDLE_VALUE ? GetStdHandle(STD_INPUT_HANDLE) : nul;
    startup.hStdOutput = write_handle;
    startup.hStdError = write_handle;

    PROCESS_INFORMATION process{};
    const std::wstring cwd_wide = cwd.wstring();
    std::vector<wchar_t> mutable_command(command.begin(), command.end());
    mutable_command.push_back(L'\0');
    const BOOL created = CreateProcessW(
        nullptr, mutable_command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
        nullptr, cwd_wide.empty() ? nullptr : cwd_wide.c_str(), &startup, &process);
    const DWORD create_error = created == 0 ? GetLastError() : 0;
    CloseHandle(write_handle);
    if (nul != INVALID_HANDLE_VALUE) {
        CloseHandle(nul);
    }
    if (created == 0) {
        CloseHandle(read_handle);
        result.output = "ok=0\nerror=CreateProcess failed code=" +
                        std::to_string(static_cast<unsigned long>(create_error));
        return result;
    }

    char buffer[4096];
    DWORD read = 0;
    while (ReadFile(read_handle, buffer, sizeof(buffer), &read, nullptr) != 0 && read > 0) {
        result.output.append(buffer, read);
    }
    CloseHandle(read_handle);
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 0;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    result.exit_code = static_cast<int>(exit_code);
    result.launched = true;
    return result;
}

#else

std::string quote_posix(const std::string& value) {
    std::string out = "'";
    for (const char c : value) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out += "'";
    return out;
}

ToolResult run_process(const std::vector<std::string>& argv, const std::filesystem::path& cwd) {
    ToolResult result;
    if (argv.empty()) {
        result.output = "ok=0\nerror=empty tool command";
        return result;
    }
    std::string command;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i != 0) {
            command.push_back(' ');
        }
        command += quote_posix(argv[i]);
    }
    command += " 2>&1";
    FILE* pipe = SCC_POPEN(command.c_str(), "rb");
    if (pipe == nullptr) {
        result.output = "ok=0\nerror=tool process launch failed";
        return result;
    }
    char buffer[4096];
    while (true) {
        const size_t read = std::fread(buffer, 1, sizeof(buffer), pipe);
        if (read == 0) {
            break;
        }
        result.output.append(buffer, read);
    }
    result.exit_code = SCC_PCLOSE(pipe);
    result.launched = true;
    (void)cwd;
    return result;
}

#endif

}  // namespace

ToolRunner::ToolRunner(std::filesystem::path root)
    : root_(std::move(root)),
      tool_(root_ / "src" / "scc" / "scc_ast_tool.py") {
    const auto venv_win = root_ / ".venv" / "Scripts" / "python.exe";
    const auto venv_posix = root_ / ".venv" / "bin" / "python";
    if (std::filesystem::exists(venv_win)) {
        python_ = venv_win.u8string();
    } else if (std::filesystem::exists(venv_posix)) {
        python_ = venv_posix.u8string();
    } else {
        python_ = "python";
    }
}

bool ToolRunner::python_available() const {
    return !python_.empty() && std::filesystem::exists(tool_);
}

ToolResult ToolRunner::run_python(const std::vector<std::string>& args) const {
    if (!python_available()) {
        ToolResult result;
        result.output = "ok=0\nerror=python or scc_ast_tool.py not found";
        return result;
    }
    std::vector<std::string> argv = {python_, "-X", "utf8", tool_.u8string()};
    argv.insert(argv.end(), args.begin(), args.end());
    return run_process(argv, root_);
}

ToolResult ToolRunner::ast_find(const std::string& file, const std::string& target) const {
    return run_python({"find", "--file", file, "--target", target});
}

ToolResult ToolRunner::compile(const std::string& file, const std::string& label) const {
    return run_python({"compile", "--file", file, "--label", label});
}

ToolResult ToolRunner::check_log(const std::string& file, const std::string& target) const {
    return run_python({"check-log", "--file", file, "--target", target});
}

}  // namespace scc
