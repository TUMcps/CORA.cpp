// lin_param_sys_reach - the built-in algorithms of LinParamSys.reach, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_lin_param_sys_reach();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, lin_param_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/lin_param_standard.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/lin_param_sys/lin_param_sys.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_lin_param_sys_reach() {
    // 1. standard (the default)
    register_algorithm<alg::LinParamStandard>(&LinParamSys::reach, "standard");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
