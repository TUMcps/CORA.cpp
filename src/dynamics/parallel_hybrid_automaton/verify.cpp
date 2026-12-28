// verify - whether every run of a parallel hybrid automaton satisfies a temporal logic formula
//
// As HybridAutomaton::verify: the reachable sets of the location products, then model checking on
// all branches. True means shown to hold; false that it is not shown. Raises Error::wrong_value
// for another method, Error::not_supported for final_locations, which cut the runs.
//
// Syntax:
//           bool ok = sys.verify(problem, spec, alg);
//           bool ok = sys.verify(problem, spec, alg, method);
//           bool ok = sys.verify(problem, spec, alg, method, refinements);
//
// Inputs:
//           sys - a parallel hybrid automaton
//           problem - the problem of reach
//           spec - the formula, an Stl over the joint state whose horizon fits t_final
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
// See also: HybridAutomaton::verify, reach

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: hybridDynamics/@hybridDynamics/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_reach.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for final_locations, which cut the runs.
void aux_check_inputs(const ParallelReachProblem &problem) {
    if (!problem.final_locations.empty()) {
        CORA_FAIL(Error::not_supported,
                  std::string("verify does not take final_locations: they cut the runs"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool ParallelHybridAutomaton::verify(const ParallelReachProblem &problem,
                                     const specification::Stl &spec, const alg::HybridReach &alg,
                                     const std::string &method, int64_t refinements) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem);
    }
    // 1. the reachable sets, then the formula on them, refined
    return priv_verify_refined([&](const alg::HybridReach &a) { return reach(problem, a); }, spec,
                               alg, method, refinements);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
