// nonlinear_sys_dt_reach - the algorithms of NonlinearSysDT.reach, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of NonlinearSysDT.reach
// that takes the name of an algorithm and its options makes the algorithm through the registry, so
// a name registered later (one's own) works as well.
//
// Syntax:
//           register_nonlinear_sys_dt_reach();
//           result = sys.reach(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, nonlinear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/options_by_name.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlinear_sys_dt_reach() {
    // 1. linearization (the default)
    register_algorithm<alg::DiscreteLinearization>(&NonlinearSysDT::reach, "linearization");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<> NonlinearSysDT::reach(const ReachProblem<> &problem, std::string_view name,
                                 const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinearSysDTReach>(name, options,
                                                 [&](const auto &a) { return reach(problem, a); });
}

template <>
ReachSet<sets::PolyZonotope> NonlinearSysDT::reach(const ReachProblem<sets::PolyZonotope> &problem,
                                                   std::string_view name,
                                                   const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinearSysDTReachPoly>(
        name, options, [&](const auto &a) { return reach(problem, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
