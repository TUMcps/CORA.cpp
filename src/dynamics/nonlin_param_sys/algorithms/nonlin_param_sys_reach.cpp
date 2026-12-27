// nonlin_param_sys_reach - the algorithms of NonlinParamSys::reach by their names
//
// One line per algorithm; the first is the default. reach with a name makes the algorithm through
// this registry.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, name, options);
//
// Inputs:
//           sys - a nonlinear system with uncertain parameters
//           problem - the reach problem
//           name - the name of an algorithm:
//             "linearization"
//             "linearization_adaptive"
//             "param_linearization"
//           options - its options by name
//
// Outputs:
//           R - the reachable sets
//
// See also: NonlinParamSys::reach, cora::choices

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the registry of the algorithms

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/algorithms/param_linearization.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/global/options_by_name.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlin_param_sys_reach() {
    // 1. linearization (the default)
    register_algorithm<alg::Linearization>(&NonlinParamSys::reach, "linearization");
    // 2. linearization_adaptive
    register_algorithm<alg::LinearizationAdaptive>(&NonlinParamSys::reach,
                                                   "linearization_adaptive");
    // 3. param_linearization
    register_algorithm<alg::ParamLinearization>(&NonlinParamSys::reach, "param_linearization");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<> NonlinParamSys::reach(const ReachProblem<> &problem, std::string_view name,
                                 const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinParamSysReach>(name, options,
                                                 [&](const auto &a) { return reach(problem, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
