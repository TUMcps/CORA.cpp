// polynomialization - the steps of the algorithm "polynomialization" of NonlinearSys::reach
//
// A step is one pass of the adaptive algorithm at the fixed step size (priv_poly_reach): the static
// linearization error stays a polynomial in the factors of the start set, the dynamic error is
// enclosed. The first step starts from the initial set with the error 0, later steps from the set
// at the end of the step before; both sets of every step are reduced to zonotope_order.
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
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@nonlinearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_poly_steps.h"
#include "global/horizon_step.h"

#include <optional>

using namespace cora::sets;

namespace cora::dynamics::alg {


// ===========================================  MAIN  =========================================== //

Steps<PolyZonotope> Polynomialization::start(const NonlinearSys &sys,
                                             const ReachProblem<PolyZonotope> &problem) const {
    // 1. the steps of a fixed size that reach t_final, both sets of each reduced
    const Polynomialization alg = on_horizon(*this, problem.t_final);
    const auto step = [alg](const NonlinearSys &s, const PolyZonotope &X, const Tensor &error,
                            const std::optional<Zonotope> &U) {
        return priv_poly_reach(s, X, error, U, alg);
    };
    // every step is reduced by the pass
    const auto reduce = [](const PolyNonlinearStep &next) { return next; };
    // 2. the first step is computed at the first call of next
    return Steps<PolyZonotope>(PolyFixedSteps(sys, problem, alg, step, reduce));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
