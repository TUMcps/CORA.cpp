// linear_sys_verify - the algorithms of LinearSys.verify, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of LinearSys.verify that
// takes the name of an algorithm and its options makes the algorithm through the registry, so a
// name registered later (one's own) works as well.
//
// Syntax:
//           register_linear_sys_verify();
//           result = sys.verify(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_krylov.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_zonotope.h"
#include "cora/dynamics/linear_sys/algorithms/stl_kochdumper.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/options_by_name.h"
#include "cora/specification/specification.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>
#include <vector>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_linear_sys_verify() {
    // 1. reach_avoid_support_function (the default)
    register_algorithm<alg::ReachAvoidSupportFunction>(&LinearSys::verify,
                                                       "reach_avoid_support_function");
    // 2. reach_avoid_zonotope
    register_algorithm<alg::ReachAvoidZonotope>(&LinearSys::verify, "reach_avoid_zonotope");
    // 3. reach_avoid_krylov
    register_algorithm<alg::ReachAvoidKrylov>(&LinearSys::verify, "reach_avoid_krylov");
    // 4. stl_kochdumper, for logic specifications
    register_algorithm<alg::StlKochdumper>(&LinearSys::verify, "stl_kochdumper");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

VerifyResult LinearSys::verify(const ReachProblem<> &problem,
                               const std::vector<specification::Specification> &specs,
                               std::string_view name, const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::LinearSysVerify, op::LinearSysVerifyOwn>(
        name, options, [&](const auto &a) { return verify(problem, specs, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
