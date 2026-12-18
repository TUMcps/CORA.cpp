// linear_sys_dt_isconform - the algorithms of LinearSysDT.isconform, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of
// LinearSysDT.isconform that takes the name of an algorithm and its options makes the algorithm
// through the registry, so a name registered later (one's own) works as well.
//
// Syntax:
//           register_linear_sys_dt_isconform();
//           result = sys.isconform(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, linear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_dyn.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_linear_sys_dt_isconform() {
    // 1. dyn (the default), then brute_force
    register_algorithm<alg::IsconformDyn>(&LinearSysDT::isconform, "dyn");
    register_algorithm<alg::IsconformBruteForce>(&LinearSysDT::isconform, "brute_force");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ConformCheck LinearSysDT::isconform(const Trajectory &test_suite, const ReachProblem<> &problem,
                                    std::string_view name, const Options &options, Tol tol) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::LinearSysDTIsconform>(
        name, options, [&](const auto &a) { return isconform(test_suite, problem, a, tol); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
