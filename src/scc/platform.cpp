#include "platform.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <cstdio>
#include <cstring>
#endif

namespace scc {

size_t process_working_set_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) == 0) {
        return 0;
    }
    return static_cast<size_t>(counters.WorkingSetSize);
#else
    FILE* status = std::fopen("/proc/self/status", "r");
    if (status == nullptr) {
        return 0;
    }
    char line[256];
    size_t bytes = 0;
    while (std::fgets(line, sizeof(line), status) != nullptr) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long kb = 0;
            if (std::sscanf(line + 6, "%lu", &kb) == 1) {
                bytes = static_cast<size_t>(kb) * 1024u;
            }
            break;
        }
    }
    std::fclose(status);
    return bytes;
#endif
}

}  // namespace scc
