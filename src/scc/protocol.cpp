#include "protocol.h"

#include <vector>

namespace scc::proto {

namespace {

std::string_view trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' ||
                             text.front() == '\r' || text.front() == '\n')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' ||
                             text.back() == '\r' || text.back() == '\n')) {
        text.remove_suffix(1);
    }
    return text;
}

}  // namespace

std::optional<std::string> get(std::string_view text, std::string_view key) {
    size_t line_start = 0;
    while (line_start <= text.size()) {
        const size_t line_end = text.find('\n', line_start);
        const std::string_view line = text.substr(
            line_start, line_end == std::string_view::npos ? std::string_view::npos
                                                           : line_end - line_start);
        const size_t eq = line.find('=');
        if (eq != std::string_view::npos) {
            const std::string_view name = trim(line.substr(0, eq));
            if (name == key) {
                return std::string(trim(line.substr(eq + 1)));
            }
        }
        if (line_end == std::string_view::npos) {
            break;
        }
        line_start = line_end + 1;
    }
    return std::nullopt;
}

std::string get_or(std::string_view text, std::string_view key, std::string_view fallback) {
    const auto found = get(text, key);
    return found.has_value() ? *found : std::string(fallback);
}

bool has(std::string_view text, std::string_view key) {
    return get(text, key).has_value();
}

void set(std::string& text, std::string_view key, std::string_view value) {
    const std::string replacement = make_field(key, value);
    size_t line_start = 0;
    while (line_start <= text.size()) {
        const size_t line_end = text.find('\n', line_start);
        const std::string_view line = std::string_view(text).substr(
            line_start, line_end == std::string::npos ? std::string::npos : line_end - line_start);
        const size_t eq = line.find('=');
        if (eq != std::string_view::npos &&
            trim(line.substr(0, eq)) == key) {
            text.replace(line_start, line.size(), replacement);
            return;
        }
        if (line_end == std::string::npos) {
            break;
        }
        line_start = line_end + 1;
    }
    if (!text.empty() && text.back() != '\n') {
        text.push_back('\n');
    }
    text += replacement;
}

std::string make_field(std::string_view key, std::string_view value) {
    std::string out;
    out.reserve(key.size() + value.size() + 1);
    out.append(key);
    out.push_back('=');
    out.append(value);
    return out;
}

}  // namespace scc::proto
