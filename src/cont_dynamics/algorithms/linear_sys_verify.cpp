// linear_sys_verify - the built-in algorithms of LinearSys.verify, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_linear_sys_verify();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/reach_avoid_krylov.h"
#include "cora/cont_dynamics/algorithms/reach_avoid_support_function.h"
#include "cora/cont_dynamics/algorithms/reach_avoid_zonotope.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"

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
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
