// nonlinear_sys_identify - the built-in algorithms of NonlinearSys.identify, registered by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library.
//
// Syntax:
//           register_nonlinear_sys_identify();
//
// See also: cora/cont_dynamics/algorithms/register_algorithm.h, nonlinear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/algorithms/built_in.h"
#include "cora/cont_dynamics/algorithms/dmd.h"
#include "cora/cont_dynamics/algorithms/nested.h"
#include "cora/cont_dynamics/algorithms/register_algorithm.h"
#include "cora/cont_dynamics/algorithms/simulation_fit.h"
#include "cora/cont_dynamics/algorithms/sparse.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlinear_sys_identify() {
    // 1. dmd (the default)
    register_algorithm<alg::Dmd>(&NonlinearSys::identify, "dmd");
    // 2. opt
    register_algorithm<alg::SimulationFit>(&NonlinearSys::identify, "opt");
    // 3. sparse
    register_algorithm<alg::Sparse>(&NonlinearSys::identify, "sparse");
    // 4. nested
    register_algorithm<alg::Nested>(&NonlinearSys::identify, "nested");
}

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
