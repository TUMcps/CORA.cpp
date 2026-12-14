// nonlinear_arx_identify - the algorithms of NonlinearARX.identify, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of NonlinearARX.identify
// that takes the name of an algorithm and its options makes the algorithm through the registry, so
// a name registered later (one's own) works as well.
//
// Syntax:
//           register_nonlinear_arx_identify();
//           sys = NonlinearARX::identify(trajectories, "name", ...);
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, nonlinear_arx.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/dynamics/algorithms/nested.h"
#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/algorithms/simulation_fit.h"
#include "cora/dynamics/dynamics/algorithms/sparse.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <cstdint>
#include <optional>
#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlinear_arx_identify() {
    // 1. dmd (the default)
    register_algorithm<alg::Dmd>(&NonlinearARX::identify, "dmd");
    // 2. opt
    register_algorithm<alg::SimulationFit>(&NonlinearARX::identify, "opt");
    // 3. sparse
    register_algorithm<alg::Sparse>(&NonlinearARX::identify, "sparse");
    // 4. nested
    register_algorithm<alg::Nested>(&NonlinearARX::identify, "nested");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

NonlinearARX NonlinearARX::identify(const Trajectory &trajectories, std::string_view name,
                                    int64_t order, const IdentifyBasis &basis,
                                    std::optional<double> time_step, const Options &options) {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinearARXIdentify>(name, options, [&](const auto &a) {
        return identify(trajectories, a, order, basis, time_step);
    });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
