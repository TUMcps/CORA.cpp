// post - the next step of the algorithms "standard" and "wrapping_free" after init_reach or post
//
//           Rhom' = e^{A dt} Rhom + trans,   par' = par + e^{A dt} aux
//
// The homogeneous sets over the step and at its end are mapped by e^{A dt} and shifted by the
// constant part, the auxiliary set of the input solution is mapped by e^{A dt} and added to the sum
// of the input solutions so far (par). alg::Standard reduces the three sets to zonotope_order;
// alg::WrappingFree adds only the center of the constant part to the homogeneous sets, keeps par
// as a box that the rest of the constant part joins, and maps that rest by e^{A dt} for the next
// step (CORA's post.m leaves it as in the first step, docs/cora-differences.md). The
// reachable sets of the step are the homogeneous sets plus par. A single system. The time step and
// the Taylor order are those of the call of init_reach. Raises Error::dimension_mismatch if the
// state is not of dimension n; Error::wrong_value for an invalid option; Error::not_supported for a
// batch of matrices A or another algorithm.
//
// Syntax:
//           ReachStep next = sys.post(state, alg);
//
// Inputs:
//           sys - a linear system, A a single matrix (n, n)
//           state - the state of init_reach or of the previous post
//           alg - the algorithm:
//             alg::Standard      time_step, taylor_terms and zonotope_order of its options
//             alg::WrappingFree  time_step and taylor_terms (zonotope_order 50); par is kept as a
//                                box (alg::FromStart and alg::Decomposition raise
//                                Error::not_supported)
//
// Outputs:
//           next.time_interval - the reachable set over the step
//           next.time_point - the reachable set at the end of the step
//           next.state - the state for the next call
//
// See also: init_reach, reach
//
// References:
//    [1] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.
//    [2] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/linear_reach.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the sum of the boxes of a, b and c, shifted by -shift.
Zonotope aux_box_sum(const Zonotope &a, const Zonotope &b, const Zonotope &c, const Tensor &shift) {
    return (a.interval() + b.interval() + c.interval() - shift).zonotope();
}


/// The sets of a step: the homogeneous ones at its end and over it, the particular solution, and
/// the constant part that the next step adds.
struct Propagated {
    Zonotope hom, hom_tp, par, trans;
};
/// The sets of the wrapping-free algorithm: the constant part joins the box of the particular
/// solution; the rest around its center is mapped by e^{A dt} for the next step.
Propagated aux_wrapping_free(const ReachState &state, const Tensor &e_at, const Zonotope &aux) {
    const Zonotope &trans = state.trans;
    // only the center of the constant part is propagated, its width joins the box
    return {state.homogeneous.linear_map(e_at) + trans.center(),
            state.homogeneous_time_point.linear_map(e_at) + trans.center(),
            aux_box_sum(state.par, aux, trans, trans.center()),
            Zonotope(trans.center(), trans.generators().matmul(e_at.matrix_transpose()))};
}
/// The sets of the standard algorithm: the constant part is added and the sets are reduced.
Propagated aux_standard(const ReachState &state, const Tensor &e_at, const Zonotope &aux,
                        int zonotope_order) {
    const Zonotope &trans = state.trans;
    return {state.homogeneous.linear_map(e_at).plus(trans).reduce(zonotope_order),
            state.homogeneous_time_point.linear_map(e_at).plus(trans).reduce(zonotope_order),
            state.par.plus(aux).reduce(zonotope_order), trans};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::post are wrong.
void aux_check_inputs(const LinearSys &self, const ReachState &state, const alg::LinearReach &alg) {
    // the algorithm first, then its options and the state against the system
    const StepAlgorithm o = priv_step_algorithm(alg);
    validate_options(alg);
    self.validate_step(state.homogeneous, o.time_step, o.taylor_terms);
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("it supports a single system, not a batch of matrices A"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachStep LinearSys::post(const ReachState &state, const alg::LinearReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, state, alg);
    }

    // 1. the algorithm and its options
    const StepAlgorithm o = priv_step_algorithm(alg);
    // 2. the powers of A
    TaylorLinSys taylor(A());
    // 3. the propagation matrix of the step
    const Tensor e_at = taylor.e_adt(o.time_step);
    // 4. the auxiliary set of the step
    const Zonotope aux = state.aux.linear_map(e_at);
    // 5. the propagated sets
    const auto [hom, hom_tp, par, trans] = o.wrapping_free
                                               ? aux_wrapping_free(state, e_at, aux)
                                               : aux_standard(state, e_at, aux, o.zonotope_order);
    // 6. the sets of the step, which must be finite, and the state for the next
    return priv_finite_step({hom.plus(par), hom_tp.plus(par), {hom, hom_tp, aux, par, trans}});
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
