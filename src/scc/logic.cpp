#include "logic.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <iterator>

namespace scc::logic {

namespace {

std::string trim_copy(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
        text.remove_suffix(1);
    }
    return std::string(text);
}

std::vector<std::string> split_top_level(std::string_view text, char delimiter) {
    std::vector<std::string> parts;
    int depth = 0;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '(') {
            ++depth;
        } else if (c == ')') {
            --depth;
        } else if (c == delimiter && depth == 0) {
            parts.push_back(trim_copy(text.substr(start, i - start)));
            start = i + 1;
        }
    }
    parts.push_back(trim_copy(text.substr(start)));
    return parts;
}

void add_variable(const std::string& term, std::vector<std::string>& out) {
    if (is_variable(term) &&
        std::find(out.begin(), out.end(), term) == out.end()) {
        out.push_back(term);
    }
}

}  // namespace

bool is_variable(std::string_view term) {
    return !term.empty() && std::isupper(static_cast<unsigned char>(term.front())) != 0;
}

bool parse_atom(std::string_view text, Atom& out) {
    const std::string trimmed = trim_copy(text);
    if (trimmed.empty()) {
        return false;
    }
    Atom atom;
    const size_t open = trimmed.find('(');
    if (open == std::string::npos) {
        atom.predicate = trimmed;
        out = std::move(atom);
        return true;
    }
    if (trimmed.back() != ')') {
        return false;
    }
    atom.predicate = trim_copy(std::string_view(trimmed).substr(0, open));
    if (atom.predicate.empty()) {
        return false;
    }
    const std::string_view inside(trimmed.data() + open + 1,
                                  trimmed.size() - open - 2);
    if (!inside.empty()) {
        for (const std::string& part : split_top_level(inside, ',')) {
            if (part.empty()) {
                return false;
            }
            atom.args.push_back(part);
        }
    }
    out = std::move(atom);
    return true;
}

bool parse_query(std::string_view text, Atom& out) {
    std::string trimmed = trim_copy(text);
    while (!trimmed.empty() && (trimmed.back() == '?' || std::isspace(
               static_cast<unsigned char>(trimmed.back())))) {
        trimmed.pop_back();
    }
    return parse_atom(trimmed, out);
}

bool parse_rule(std::string_view text, Rule& out) {
    const std::string trimmed = trim_copy(text);
    const size_t separator = trimmed.find(":-");
    if (separator == std::string::npos) {
        return false;
    }
    Rule rule;
    if (!parse_atom(std::string_view(trimmed).substr(0, separator), rule.head)) {
        return false;
    }
    const std::string body_text = trimmed.substr(separator + 2);
    if (trim_copy(body_text).empty()) {
        return false;
    }
    for (const std::string& part : split_top_level(body_text, ',')) {
        Atom atom;
        if (!parse_atom(part, atom)) {
            return false;
        }
        rule.body.push_back(std::move(atom));
    }
    out = std::move(rule);
    return true;
}

std::string format_atom(const Atom& atom) {
    std::string out = atom.predicate;
    if (!atom.args.empty()) {
        out.push_back('(');
        for (size_t i = 0; i < atom.args.size(); ++i) {
            if (i != 0) {
                out += ", ";
            }
            out += atom.args[i];
        }
        out.push_back(')');
    }
    return out;
}

bool unify(const Atom& pattern, const Atom& fact, Substitution& subst) {
    if (pattern.predicate != fact.predicate || pattern.args.size() != fact.args.size()) {
        return false;
    }
    for (size_t i = 0; i < pattern.args.size(); ++i) {
        const std::string& term = pattern.args[i];
        if (is_variable(term)) {
            const auto found = subst.find(term);
            if (found == subst.end()) {
                subst.emplace(term, fact.args[i]);
            } else if (found->second != fact.args[i]) {
                return false;
            }
        } else if (term != fact.args[i]) {
            return false;
        }
    }
    return true;
}

bool apply_substitution(const Atom& atom, const Substitution& subst, Atom& out) {
    Atom result;
    result.predicate = atom.predicate;
    result.args.reserve(atom.args.size());
    for (const std::string& term : atom.args) {
        if (is_variable(term)) {
            const auto it = subst.find(term);
            if (it == subst.end()) {
                return false;
            }
            result.args.push_back(it->second);
        } else {
            result.args.push_back(term);
        }
    }
    out = std::move(result);
    return true;
}

bool all_variables_bound(const Atom& atom, const Substitution& subst) {
    for (const std::string& term : atom.args) {
        if (is_variable(term) && subst.find(term) == subst.end()) {
            return false;
        }
    }
    return true;
}

bool all_variables_bound(const Rule& rule, const Substitution& subst) {
    if (!all_variables_bound(rule.head, subst)) {
        return false;
    }
    for (const Atom& atom : rule.body) {
        if (!all_variables_bound(atom, subst)) {
            return false;
        }
    }
    return true;
}

void collect_variables(const Rule& rule, std::vector<std::string>& out) {
    for (const std::string& arg : rule.head.args) {
        add_variable(arg, out);
    }
    for (const Atom& atom : rule.body) {
        for (const std::string& arg : atom.args) {
            add_variable(arg, out);
        }
    }
}

void match_body(const Rule& rule, const std::vector<Atom>& facts,
                std::vector<BodyMatch>& out) {
    std::function<void(size_t, const Substitution&, const std::vector<size_t>&)> recurse =
        [&](size_t depth, const Substitution& current, const std::vector<size_t>& chosen) {
            if (depth == rule.body.size()) {
                out.push_back(BodyMatch{current, chosen});
                return;
            }
            for (size_t i = 0; i < facts.size(); ++i) {
                Substitution next = current;
                if (!unify(rule.body[depth], facts[i], next)) {
                    continue;
                }
                std::vector<size_t> next_chosen = chosen;
                next_chosen.push_back(i);
                recurse(depth + 1, next, next_chosen);
            }
        };
    recurse(0, Substitution{}, {});
}

}  // namespace scc::logic
