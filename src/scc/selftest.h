#pragma once

#include <string>
#include <vector>

namespace scc {

struct SelfTestReport {
    int passed = 0;
    int failed = 0;
    std::vector<std::string> failures;

    void check(bool condition, const std::string& name);
};

SelfTestReport run_selftests();

}  // namespace scc
