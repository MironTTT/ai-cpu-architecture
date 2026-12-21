#pragma once
// Shared value conventions for circuits and the verifier.
//
// Structured node values use one "key=value" line per field. Rule atoms and
// goal queries are plain strings and are parsed by logic.h instead.

#include <optional>
#include <string>
#include <string_view>

namespace scc::proto {

inline constexpr std::string_view kRoleLabel = "label";
inline constexpr std::string_view kRoleCandidate = "candidate";
inline constexpr std::string_view kKind = "kind";
inline constexpr std::string_view kRuleInstance = "rule_instance";
inline constexpr std::string_view kDialogReply = "dialog_reply";
inline constexpr std::string_view kDialogDone = "dialog_done";
inline constexpr std::string_view kDialogVerified = "dialog_verified";
inline constexpr std::string_view kCodeTask = "code_task";
inline constexpr std::string_view kVerified = "verified";
inline constexpr std::string_view kFactTriple = "fact_triple";
inline constexpr std::string_view kFactsRetrieved = "facts_retrieved";
inline constexpr std::string_view kFactsVerified = "facts_verified";

std::optional<std::string> get(std::string_view text, std::string_view key);
std::string get_or(std::string_view text, std::string_view key, std::string_view fallback);
bool has(std::string_view text, std::string_view key);
void set(std::string& text, std::string_view key, std::string_view value);
std::string make_field(std::string_view key, std::string_view value);

inline bool starts_with(std::string_view text, std::string_view prefix) {
    return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

inline bool is_kind(std::string_view value, std::string_view kind) {
    return get(value, kKind) == kind;
}

}  // namespace scc::proto
