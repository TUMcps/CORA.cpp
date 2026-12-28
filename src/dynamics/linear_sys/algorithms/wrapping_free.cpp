// wrapping_free - the steps of the algorithm "wrapping-free" of LinearSys::reach
//
// The first step's enclosure is computed once and mapped forward:
//    R_0 = linear_combination(X0, e^{A dt} X0) + F X0;   R_k = e^{A k dt} R_0
//
// With inputs Hti and Htp are propagated, and the time-varying input solution accumulates as a
// box, so the sets keep their size:
//    PU <- PU + [e^{A dt k} PU_1];  R_k = Hti + PU + C_input;  timePoint_k = Htp + PU
//
// The sets keep the class of the initial set: a polynomial zonotope stays one (its enclose
// encloses the first step), and the input solutions, zonotopes, are added.
//
// Syntax:
//           alg::Steps<> steps = alg.start(sys, problem);
//           alg::Steps<PolyZonotope> steps = alg.start(sys, poly_problem);
//           std::optional<alg::Step<>> step = steps.next();
//
// Inputs:
//           sys - the system
//           problem - initial_set, input_set (none: no input) and t_final
//           poly_problem - the same with initial_set a polynomial zonotope
//
// Outputs:
//           step - the set at the end of the step and the set over it
//
// See also: wrapping_free.h, steps.h, LinearSys::reach
//
// References:
//    [1] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/wrapping_free.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_wrapping_free_steps.h"
#include "global/horizon_step.h"


using namespace cora::sets;

namespace cora::dynamics::alg {


// ===========================================  MAIN  =========================================== //

Steps<> WrappingFree::start(const LinearSys &sys, const ReachProblem<> &problem) const {
    // 1. the terms c and E are inputs here
    priv_require_canonical(sys);
    // 2. the matrices of the step and the input solution, once for every step
    return Steps<>(WrappingFreeSteps<Zonotope>(sys, problem, on_horizon(*this, problem.t_final)));
}

Steps<PolyZonotope> WrappingFree::start(const LinearSys &sys,
                                        const ReachProblem<PolyZonotope> &problem) const {
    // 1. the terms c and E are inputs here
    priv_require_canonical(sys);
    // 2. the same steps on the polynomial zonotope
    return Steps<PolyZonotope>(
        WrappingFreeSteps<PolyZonotope>(sys, problem, on_horizon(*this, problem.t_final)));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
