// nonlin_das_sys_reach - the built-in algorithms of NonlinDASys.reach, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_nonlin_das_sys_reach();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, nonlin_das_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/dae_linearization.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlin_das_sys_reach() {
    // 1. dae_linearization (the default)
    register_algorithm<alg::DaeLinearization>(&NonlinDASys::reach, "dae_linearization");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
