// nonlinear_sys_reach - the algorithms of NonlinearSys.reach, by name
//
// One line per algorithm, the first the default of the operation. The registry of the algorithms
// calls this function once, when it is first used (register_algorithm.h): a file that registered
// itself could be dropped by the linker of a static library. The overload of NonlinearSys.reach
// that takes the name of an algorithm and its options makes the algorithm through the registry, so
// a name registered later (one's own) works as well.
//
// Syntax:
//           register_nonlinear_sys_reach();
//           result = sys.reach(..., "name", {{"option", value}});
//
// See also: cora/dynamics/dynamics/algorithms/register_algorithm.h, nonlinear_sys.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/register_algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_parallelotope.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_projection.h"
#include "cora/dynamics/nonlinear_sys/algorithms/inner_scaling.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_split.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/options_by_name.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/algorithms/built_in.h"

#include <string_view>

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
    // 5. inner_minkdiff, an inner approximation from a polytope
    register_algorithm<alg::InnerMinkdiff>(&NonlinearSys::reach, "inner_minkdiff");
    // 6. inner_scaling, the parts of the outer approximation that are inside
    register_algorithm<alg::InnerScaling>(&NonlinearSys::reach, "inner_scaling");
    // 7. inner_projection, by a Taylor method and the mean value theorem
    register_algorithm<alg::InnerProjection>(&NonlinearSys::reach, "inner_projection");
    // 8. inner_parallelotope, by the reach of the sensitivity
    register_algorithm<alg::InnerParallelotope>(&NonlinearSys::reach, "inner_parallelotope");
    // 9. linearization_split, the sets split where the error is too large
    register_algorithm<alg::LinearizationSplit>(&NonlinearSys::reach, "linearization_split");
}

} // namespace cora::dynamics::detail

namespace cora::dynamics {

ReachSet<> NonlinearSys::reach(const ReachProblem<> &problem, std::string_view name,
                               const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinearSysReach>(name, options,
                                               [&](const auto &a) { return reach(problem, a); });
}

ReachSet<sets::PolyZonotope> NonlinearSys::reach(const ReachProblem<sets::PolyZonotope> &problem,
                                                 std::string_view name,
                                                 const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinearSysReachPoly>(
        name, options, [&](const auto &a) { return reach(problem, a); });
}

ReachSet<sets::Set> NonlinearSys::reach(const ReachProblem<sets::Polytope> &problem,
                                        std::string_view name, const Options &options) const {
    // 1. result: the operation with the algorithm of the name, built in or one's own
    return call_by_name<op::NonlinearSysReachInner>(
        name, options, [&](const auto &a) { return reach(problem, a); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
