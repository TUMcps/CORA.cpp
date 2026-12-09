// nonlinear_sys_dt_conform - the built-in algorithms of NonlinearSysDT.conform, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_nonlinear_sys_dt_conform();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, nonlinear_sys_dt.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/conform_white.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlinear_sys_dt_conform() {
    // 1. white (the default)
    register_algorithm<alg::ConformWhite>(&NonlinearSysDT::conform, "white");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
