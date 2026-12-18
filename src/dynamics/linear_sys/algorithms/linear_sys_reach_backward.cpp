// linear_sys_reach_backward - the algorithms of LinearSys.reach_backward, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of
// LinearSys.reach_backward that takes the name of an algorithm and its options makes the algorithm
// through the registry, so a name registered later (one's own) works as well.
//
// Syntax:
//           register_linear_sys_reach_backward();
//           result = sys.reach_backward(problem, "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, linear_sys.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/backward_ae.h"
#include "cora/dynamics/linear_sys/algorithms/backward_ea.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/options_by_name.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_linear_sys_reach_backward() {
    // 1. backward_ae (the default)
    register_algorithm<alg::BackwardAe>(&LinearSys::reach_backward, "backward_ae");
    // 2. backward_ea
    register_algorithm<alg::BackwardEa>(&LinearSys::reach_backward, "backward_ea");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<sets::Set> LinearSys::reach_backward(const BackwardProblem &problem, std::string_view name,
                                              const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::LinearSysReachBackward>(
        name, options, [&](const auto &a) { return reach_backward(problem, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
