// nonlin_das_sys_reach - the algorithms of NonlinDASys.reach, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of NonlinDASys.reach that
// takes the name of an algorithm and its options makes the algorithm through the registry, so a
// name registered later (one's own) works as well.
//
// Syntax:
//           register_nonlin_das_sys_reach();
//           result = sys.reach(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, nonlin_das_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_adaptive.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_split.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/options_by_name.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

namespace cora::dynamics::detail {


// ===========================================  MAIN  =========================================== //

void register_nonlin_das_sys_reach() {
    // 1. dae_linearization (the default)
    register_algorithm<alg::DaeLinearization>(&NonlinDASys::reach, "dae_linearization");
    // 2. dae_linearization_adaptive
    register_algorithm<alg::DaeLinearizationAdaptive>(&NonlinDASys::reach,
                                                      "dae_linearization_adaptive");
    // 3. dae_linearization_split
    register_algorithm<alg::DaeLinearizationSplit>(&NonlinDASys::reach, "dae_linearization_split");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<> NonlinDASys::reach(const ReachProblem<> &problem, std::string_view name,
                              const DaeDecomposition *decomposition, const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinDASysReach>(
        name, options, [&](const auto &a) { return reach(problem, a, decomposition); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
