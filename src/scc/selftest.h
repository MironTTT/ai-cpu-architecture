#pragma once

#include "router.h"

#include <filesystem>
#include <string>
#include <vector>

namespace scc {

struct SelfTestReport {
    int passed = 0;
    int failed = 0;
    std::vector<std::string> failures;

    void check(bool condition, const std::string& name);
};

SelfTestReport run_selftests(const std::filesystem::path& root,
                             const Router* router = nullptr);

}  // namespace scc
