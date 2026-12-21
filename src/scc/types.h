#pragma once

namespace scc {

enum class TaskKind {
    Dialog = 0,
    Logic,
    Code,
    Fact,
};

inline const char* to_string(TaskKind task) {
    switch (task) {
        case TaskKind::Dialog: return "dialog";
        case TaskKind::Logic: return "logic";
        case TaskKind::Code: return "code";
        case TaskKind::Fact: return "fact";
    }
    return "unknown";
}

}  // namespace scc
