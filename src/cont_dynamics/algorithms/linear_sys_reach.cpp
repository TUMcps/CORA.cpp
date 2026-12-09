// linear_sys_reach - the built-in algorithms of LinearSys.reach, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_linear_sys_reach();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/decomposition.h"
#include "cora/cont_dynamics/algorithms/from_start.h"
#include "cora/cont_dynamics/algorithms/krylov.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/algorithms/standard.h"
#include "cora/cont_dynamics/algorithms/wrapping_free.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_linear_sys_reach() {
    // 1. standard (the default)
    register_algorithm<alg::Standard>(&LinearSys::reach, "standard");
    // 2. wrapping_free
    register_algorithm<alg::WrappingFree>(&LinearSys::reach, "wrapping_free");
    // 3. from_start
    register_algorithm<alg::FromStart>(&LinearSys::reach, "from_start");
    // 4. decomposition
    register_algorithm<alg::Decomposition>(&LinearSys::reach, "decomposition");
    // 5. krylov
    register_algorithm<alg::Krylov>(&LinearSys::reach, "krylov");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
