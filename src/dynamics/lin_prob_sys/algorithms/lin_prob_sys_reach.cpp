// lin_prob_sys_reach - the algorithms of LinProbSys::reach by their names
//
// One line per algorithm; the first is the default. reach with a name makes the algorithm through
// this registry.
//
// Syntax:
//           ReachSet<ProbZonotope> R = sys.reach(problem, name, options);
//
// Inputs:
//           sys - a linear system driven by white noise
//           problem - the reach problem
//           name - the name of an algorithm:
//             "prob_standard"
//           options - its options by name; optional, default: those of the algorithm
//
// Outputs:
//           R - the laws
//
// See also: LinProbSys::reach, cora::choices

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the registry of the algorithms

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/options_by_name.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_lin_prob_sys_reach() {
    // 1. prob_standard (the default)
    register_algorithm<alg::ProbStandard>(&LinProbSys::reach, "prob_standard");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<sets::ProbZonotope> LinProbSys::reach(const ReachProblem<sets::ProbZonotope> &problem,
                                               std::string_view name,
                                               const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::LinProbSysReach>(name, options,
                                             [&](const auto &a) { return reach(problem, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
