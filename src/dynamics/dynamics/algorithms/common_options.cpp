// common_options - the rules across the common options, checked for every algorithm that has them
//
// The rules of common_options.h hold across options: tensor_order 3 needs error_order and
// intermediate_order. A rule applies to an algorithm, built in or one's own, whose fields have all
// its options; the options are matched by their kind (the common option they are), never by the
// names of the fields. validate_options checks the rules after the limits of each field and
// before the algorithm's own validate_across(). The message names the values that are missing
// and how to set them, with the examples of the options.
//
// Syntax:
//           std::vector<option::Rule> rules = option::cross_option_rules();
//           option::check_rules(label, given);
//
// Inputs:
//           label - what the message names, LinearSys.reach("standard")
//           given - the kind, field name and value of each common option of the algorithm
//
// Outputs:
//           rules - the rules of common_options.h
//
// See also: cora/dynamics/dynamics/algorithms/common_options.h, cora/global/options.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA checks these rules in the code of each algorithm.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string>
#include <vector>

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using option::Described;
using option::fail_option;
using option::Given;
using option::Rule;
using option::show_number;

/// The given value of the kind, or none.
const Given *aux_find(const std::vector<Given> &given, const char *kind) {
    const auto it = std::find_if(given.begin(), given.end(),
                                 [&](const Given &g) { return kind != nullptr && g.kind == kind; });
    return it == given.end() ? nullptr : &*it;
}

/// "a", "a and b", "a, b and c".
std::string aux_and(const std::vector<std::string> &names) {
    std::string out;
    for (std::size_t k = 0; k < names.size(); ++k) {
        out += (k == 0 ? "" : k + 1 == names.size() ? " and " : ", ") + names[k];
    }
    return out;
}

/// Refuses the values that break `rule`, if the algorithm has all its options.
void aux_check(const std::string &label, const Rule &rule, const std::vector<Given> &given) {
    // 1. the option of the condition, and whether the rule applies
    const Given *when = aux_find(given, rule.when.kind);
    if (when == nullptr || when->value != rule.when.value) {
        return;
    }
    // 2. the needed options the algorithm has; a rule with one it lacks does not apply
    std::vector<std::string> missing, examples;
    for (const Described &need : rule.needs) {
        if (need.name == nullptr) {
            continue;
        }
        const Given *g = aux_find(given, need.name);
        if (g == nullptr) {
            return;
        }
        if (g->value <= 0) {
            missing.push_back(g->name);
            examples.push_back(g->name + "=" + (need.doc != nullptr ? need.doc : "..."));
        }
    }
    // 3. the message: what is needed, and how to fix it
    if (!missing.empty()) {
        const std::string which = missing.size() == 1   ? "it"
                                  : missing.size() == 2 ? "both"
                                                        : "them";
        std::string fix = "Set " + which + ", e.g. ";
        for (std::size_t k = 0; k < examples.size(); ++k) {
            fix += (k == 0 ? "" : ", ") + examples[k];
        }
        if (rule.instead) {
            fix += ", or use " + when->name + "=" + show_number(*rule.instead);
        }
        fail_option(label + ": " + when->name + "=" + show_number(when->value) + " needs " +
                    aux_and(missing) + ".\n  " + fix + ".");
    }
}

} // namespace

} // namespace cora::dynamics::alg


// ===========================================  MAIN  =========================================== //

std::vector<cora::option::Rule> cora::option::cross_option_rules() {
    // 1. result: the rules of common_options.h
    return {std::begin(dynamics::alg::options::rules), std::end(dynamics::alg::options::rules)};
}

void cora::option::check_rules(const std::string &label, const std::vector<Given> &given) {
    // 1. each rule whose options the algorithm has
    for (const Rule &rule : dynamics::alg::options::rules) {
        dynamics::alg::aux_check(label, rule, given);
    }
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
