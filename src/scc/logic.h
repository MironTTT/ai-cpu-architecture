#pragma once
// Minimal unary/binary predicate logic for the SCC prototype.
//
// Facts:  human(socrates)
// Rules:  mortal(X) :- human(X)
// Queries: mortal(socrates)?
// Terms are plain strings. Variables start with an uppercase ASCII letter.
// There are no function symbols, negation, or equality in this parser.

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace scc::logic {

struct Atom {
    std::string predicate;
    std::vector<std::string> args;
};

struct Rule {
    Atom head;
    std::vector<Atom> body;
};

using Substitution = std::unordered_map<std::string, std::string>;

struct BodyMatch {
    Substitution subst;
    std::vector<size_t> fact_indices;
};

bool parse_atom(std::string_view text, Atom& out);
bool parse_query(std::string_view text, Atom& out);
bool parse_rule(std::string_view text, Rule& out);
std::string format_atom(const Atom& atom);
bool is_variable(std::string_view term);
bool unify(const Atom& pattern, const Atom& fact, Substitution& subst);
bool apply_substitution(const Atom& atom, const Substitution& subst, Atom& out);
bool all_variables_bound(const Atom& atom, const Substitution& subst);
bool all_variables_bound(const Rule& rule, const Substitution& subst);
void collect_variables(const Rule& rule, std::vector<std::string>& out);
void match_body(const Rule& rule, const std::vector<Atom>& facts,
                std::vector<BodyMatch>& out);

}  // namespace scc::logic
