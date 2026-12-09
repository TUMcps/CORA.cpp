// nonlinear_sys_reach - the built-in algorithms of NonlinearSys.reach, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_nonlinear_sys_reach();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, nonlinear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/linearization.h"
#include "cora/cont_dynamics/algorithms/linearization_adaptive.h"
#include "cora/cont_dynamics/algorithms/polynomialization.h"
#include "cora/cont_dynamics/algorithms/polynomialization_adaptive.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlinear_sys_reach() {
    // 1. linearization (the default)
    register_algorithm<alg::Linearization>(&NonlinearSys::reach, "linearization");
    // 2. linearization_adaptive
    register_algorithm<alg::LinearizationAdaptive>(&NonlinearSys::reach, "linearization_adaptive");
    // 3. polynomialization
    register_algorithm<alg::Polynomialization>(&NonlinearSys::reach, "polynomialization");
    // 4. polynomialization_adaptive
    register_algorithm<alg::PolynomializationAdaptive>(&NonlinearSys::reach,
                                                       "polynomialization_adaptive");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
