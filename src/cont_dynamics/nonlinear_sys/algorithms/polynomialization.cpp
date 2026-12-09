// polynomialization - the steps of the algorithm "polynomialization" of NonlinearSys::reach
//
// As Linearization at tensor order 3, but the static linearization error (the Hessian at the
// expansion point) is a polynomial zonotope that keeps its dependency on the initial set; only the
// rest is enclosed. The first step starts from the initial set with the error 0 and is not
// reduced; later steps start from the set at the end of the step before, both sets reduced to
// zonotope_order.
//
// Syntax:
//           alg::Steps<sets::PolyZonotope> steps = alg.start(sys, problem);
//
// Inputs:
//           sys - the system
//           problem - initial_set (a polynomial zonotope), input_set and t_final
//
// Outputs:
//           step - the set at the end of the step and the set over it
//
// See also: polynomialization.h, steps.h, NonlinearSys::reach
//
// References:
//    [1] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@nonlinearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/polynomialization.h"
#include "cont_dynamics/nonlinear_sys/private/priv.h"
#include "cont_dynamics/nonlinear_sys/private/priv_poly_steps.h"
#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

using namespace cora::sets;

namespace cora::dynamics::alg {


// ===========================================  MAIN  =========================================== //

Steps<PolyZonotope> Polynomialization::start(const NonlinearSys &sys,
                                             const ReachProblem<PolyZonotope> &problem) const {
    // 1. the steps of a fixed size: a step from the set and the error, both sets reduced
    const auto step = [this](const NonlinearSys &s, const PolyZonotope &X, const Tensor &error,
                             const std::optional<Zonotope> &U) {
        return priv_poly_reach(s, X, error, U, *this);
    };
    const auto reduce = [this](const PolyNonlinearStep &next) {
        return PolyNonlinearStep{next.time_interval.reduce(zonotope_order),
                                 next.time_point.reduce(zonotope_order), next.error};
    };
    // 2. the first step is computed at the first call of next
    return Steps<PolyZonotope>(PolyFixedSteps(sys, problem, *this, step, reduce));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
