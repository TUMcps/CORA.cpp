// linear_sys_simulate - the built-in algorithms of LinearSys.simulate, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_linear_sys_simulate();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/exact.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_linear_sys_simulate() {
    // 1. exact (the default)
    register_algorithm<alg::Exact>(&LinearSys::simulate, "exact");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
