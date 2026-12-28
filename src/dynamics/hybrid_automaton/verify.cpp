// verify - whether every run of a hybrid automaton satisfies a signal temporal logic formula
//
// Computes the reachable sets of the problem by the algorithm and checks the formula on all
// branches by model checking ("signals" by default, see Stl::model_check_reach_set): true means the
// formula is shown to hold for every run. False means that it is not shown: the sets
// over-approximate the runs, or a visit of a location stopped early (livelock, a step limit), so
// that the runs beyond it are unknown. The time step is not refined: run it again with a smaller
// one. Raises Error::wrong_value for another method, Error::not_supported for final_locations,
// which cut the runs.
//
// Syntax:
//           bool ok = sys.verify(problem, spec, alg);
//           bool ok = sys.verify(problem, spec, alg, method);
//
// Inputs:
//           sys - a hybrid automaton
//           problem - the problem of reach: initial_set, start_location, t_final, input_set
//           spec - the formula, an Stl whose time horizon fits t_final
//           alg - an algorithm of HybridAutomaton::reach
//           method - how the formula is checked; optional, default: "signals"
//             "signals" (default)   Kleene signals, any number of branches
//             "rtl"                 reachset temporal logic, one branch
//             "incremental"         the online analysis, one branch
//
// Outputs:
//           ok - whether the formula is shown to hold
//
// See also: reach, Stl::model_check_reach_set

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: hybridDynamics/@hybridDynamics/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include <algorithm>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The method is one of the model checks, and no location ends the analysis.
void aux_check_inputs(const HybridReachProblem &problem, const std::string &method) {
    if (!(method == "rtl" || method == "signals" || method == "incremental")) {
        CORA_FAIL(Error::wrong_value,
                  "method must be \"rtl\", \"signals\" or \"incremental\", not \"" + method + "\"");
    }
    if (!problem.final_locations.empty()) {
        CORA_FAIL(Error::not_supported,
                  std::string("verify does not take final_locations: they cut the runs"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_verify_branches(const HybridReachSet &R, const specification::Stl &spec,
                          const std::string &method) {
    // 1. a branch that stopped early leaves runs unknown
    const bool complete = std::all_of(R.branches.begin(), R.branches.end(),
                                      [](const auto &b) { return b.completed; });
    // 2. whether the formula holds on the branches
    return complete && spec.model_check_reach_set(R.branches, method);
}

bool HybridAutomaton::verify(const HybridReachProblem &problem, const specification::Stl &spec,
                             const alg::HybridReach &alg, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, method);
    }
    // 1. the reachable sets, then the formula on them
    return priv_verify_branches(reach(problem, alg), spec, method);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
