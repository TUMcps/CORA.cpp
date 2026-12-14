// linear_sys_identify - the algorithms of LinearSys.identify, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of LinearSys.identify
// that takes the name of an algorithm and its options makes the algorithm through the registry, so
// a name registered later (one's own) works as well.
//
// Syntax:
//           register_linear_sys_identify();
//           sys = LinearSys::identify(trajectories, "name", ...);
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/dmd.h"
#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/algorithms/simulation_fit.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/options_by_name.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_linear_sys_identify() {
    // 1. dmd (the default)
    register_algorithm<alg::Dmd>(&LinearSys::identify, "dmd");
    // 2. opt
    register_algorithm<alg::SimulationFit>(&LinearSys::identify, "opt");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

LinearFit LinearSys::identify(const Trajectory &trajectories, std::string_view name,
                              const Options &options) {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::LinearSysIdentify, op::LinearSysIdentifyOwn>(
        name, options, [&](const auto &a) { return identify(trajectories, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
