// verify - whether every run of a hybrid automaton satisfies a signal temporal logic formula
//
// Computes the reachable sets of the problem by the algorithm and checks the formula on all
// branches by model checking ("signals" by default, see Stl::model_check_reach_set): true means the
// formula is shown to hold for every run. False means that it is not shown: the sets
// over-approximate the runs, or a visit of a location stopped early (livelock, a step limit), so
// that the runs beyond it are unknown. While the formula is not shown, the reach is repeated with
// half the time steps, at most `refinements` times (not if a flow names its own step). Raises
// Error::wrong_value for another method, Error::not_supported for final_locations, which cut the
// runs.
//
// Syntax:
//           bool ok = sys.verify(problem, spec, alg);
//           bool ok = sys.verify(problem, spec, alg, method);
//           bool ok = sys.verify(problem, spec, alg, method, refinements);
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
//           refinements - how often the time steps are halved at most; optional, default: 0
//             (CORA halves 4 times; finer steps can multiply the branches)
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
#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_standard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <functional>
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

bool priv_verify_refined(const std::function<HybridReachSet(const alg::HybridReach &)> &reach,
                         const specification::Stl &spec, alg::HybridReach alg,
                         const std::string &method, int64_t refinements) {
    // 1. whether a flow names a step size, which halving would contradict
    alg::HybridStandard &standard = std::get<alg::HybridStandard>(alg);
    const bool fixed = std::any_of(standard.flow.begin(), standard.flow.end(),
                                   [](const auto &f) { return f.time_step() != 0; });
    // 2. the verdict, with half the steps while the formula is not shown
    bool shown = priv_verify_branches(reach(alg), spec, method);
    // 3. the halvings
    for (int64_t i = 0; i < refinements && !shown && !fixed; ++i) {
        // a. half of every step
        for (double &step : standard.time_step) {
            step /= 2;
        }
        // b. the verdict of the finer reach
        shown = priv_verify_branches(reach(alg), spec, method);
    }
    // 4. the last verdict
    return shown;
}

bool HybridAutomaton::verify(const HybridReachProblem &problem, const specification::Stl &spec,
                             const alg::HybridReach &alg, const std::string &method,
                             int64_t refinements) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, method);
    }
    // 1. the reachable sets, then the formula on them, refined
    return priv_verify_refined([&](const alg::HybridReach &a) { return reach(problem, a); }, spec,
                               alg, method, refinements);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
