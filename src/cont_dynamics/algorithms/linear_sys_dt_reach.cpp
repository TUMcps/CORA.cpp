// linear_sys_dt_reach - the built-in algorithms of LinearSysDT.reach, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_linear_sys_dt_reach();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, linear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/discrete_standard.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_linear_sys_dt_reach() {
    // 1. standard (the default)
    register_algorithm<alg::DiscreteStandard>(&LinearSysDT::reach, "standard");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
