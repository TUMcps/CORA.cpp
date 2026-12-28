// linear_sys_reach - the algorithms of LinearSys.reach, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of LinearSys.reach that
// takes the name of an algorithm and its options makes the algorithm through the registry, so a
// name registered later (one's own) works as well.
//
// Syntax:
//           register_linear_sys_reach();
//           result = sys.reach(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, linear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/adaptive.h"
#include "cora/dynamics/linear_sys/algorithms/decomposition.h"
#include "cora/dynamics/linear_sys/algorithms/from_start.h"
#include "cora/dynamics/linear_sys/algorithms/inner.h"
#include "cora/dynamics/linear_sys/algorithms/krylov.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/options_by_name.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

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
    // 6. inner
    register_algorithm<alg::Inner>(&LinearSys::reach, "inner");
    // 7. adaptive
    register_algorithm<alg::Adaptive>(&LinearSys::reach, "adaptive");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<> LinearSys::reach(const ReachProblem<> &problem, std::string_view name,
                            const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::LinearSysReach>(name, options,
                                            [&](const auto &a) { return reach(problem, a); });
}

template <>
ReachSet<sets::PolyZonotope> LinearSys::reach(const ReachProblem<sets::PolyZonotope> &problem,
                                              std::string_view name, const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::LinearSysReachPoly>(name, options,
                                                [&](const auto &a) { return reach(problem, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
