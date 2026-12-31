// cora_names - the name in CORA++ of a name written as in MATLAB's CORA
//
// Most names follow a rule: a function in camelCase is the same word in snake_case (simulateRandom
// is simulate_random). The table holds those that do not, and the fields of params and options with
// the member they became; docs/naming.md describes them all. A name that is neither stays as it is.
//
// Syntax:
//           name = library_spelling(cora);
//
// Inputs:
//           cora - a name with dots, "zonotope.supportFunc", "params.R0"
//
// Outputs:
//           name - the name in CORA++, "zonotope.support_function", "ReachProblem.initial_set"
//
// See also: help_text.h, docs/naming.md

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has one spelling.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/help_text.h"

#include <cctype>
#include <cstddef>
#include <map>
#include <sstream>
#include <string>

namespace cora::detail {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names that no rule gives, a line each: the MATLAB name, then the one here. A field that
/// several algorithms have stands at the standard one.
constexpr const char *kNames = "params.R0 ReachProblem.initial_set\n"
                               "params.U ReachProblem.input_set\n"
                               "params.W ReachProblem.disturbance_set\n"
                               "params.V ReachProblem.noise_set\n"
                               "params.uTransVec ReachProblem.input\n"
                               "params.tFinal ReachProblem.t_final\n"
                               "params.paramInt ReachProblem.parameter_set\n"
                               "params.x0 SimulationProblem.initial_state\n"
                               "params.u SimulationProblem.input\n"
                               "params.startLoc HybridReachProblem.start_location\n"
                               "params.finalLoc HybridReachProblem.final_locations\n"
                               "params ReachProblem\n"
                               // the fields of options, then the functions
                               "options.timeStep Standard.time_step\n"
                               "options.taylorTerms Standard.taylor_terms\n"
                               "options.zonotopeOrder Standard.zonotope_order\n"
                               "options.linAlg LinearSys.reach\n"
                               "options.error Adaptive.error\n"
                               "options.verifyAlg LinearSys.verify\n"
                               "options.alg NonlinearSys.reach\n"
                               "options.tensorOrder Linearization.tensor_order\n"
                               "options.errorOrder Linearization.error_order\n"
                               "options.intermediateOrder Linearization.intermediate_order\n"
                               "options.guardIntersect HybridAutomaton.reach\n"
                               "supportFunc support_function\n"
                               "convHull convex_hull\n"
                               "rad half_width\n"
                               "radius ball_radius\n"
                               "and intersect\n"
                               "or unite\n";

/// The lines of kNames as a map.
const std::map<std::string, std::string> &aux_names() {
    static const std::map<std::string, std::string> names = [] {
        std::map<std::string, std::string> out;
        std::istringstream lines(kNames);
        for (std::string cora, library; lines >> cora >> library;) {
            out[cora] = library;
        }
        return out;
    }();
    return names;
}

/// A word in snake_case; a word that starts with a capital letter, and one without any, stays.
std::string aux_snake(const std::string &word) {
    const auto upper = [](char c) { return std::isupper(static_cast<unsigned char>(c)) != 0; };
    if (word.empty() || upper(word[0])) {
        return word;
    }
    std::string out;
    for (std::size_t k = 0; k < word.size(); ++k) {
        // one underscore in front of a run of capital letters
        if (upper(word[k]) && !upper(word[k - 1])) {
            out += '_';
        }
        out += static_cast<char>(std::tolower(static_cast<unsigned char>(word[k])));
    }
    return out;
}

/// A word by the table, else by the rule.
std::string aux_word(const std::string &word) {
    const auto known = aux_names().find(word);
    return known != aux_names().end() ? known->second : aux_snake(word);
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string library_spelling(const std::string &cora) {
    // 1. the last part is the function, unless the table has the whole name (params.R0)
    const std::size_t dot = aux_names().count(cora) != 0 ? std::string::npos : cora.rfind('.');
    const std::size_t split = dot == std::string::npos ? 0 : dot + 1;
    // 2. it by the table, else by the rule
    return cora.substr(0, split) + aux_word(cora.substr(split));
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
