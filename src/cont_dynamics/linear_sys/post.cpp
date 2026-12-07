// post - the next step of the algorithm "standard" or "wrapping_free", as CORA's post
//
// Maps the homogeneous sets of the state by e^{A dt} and adds the constant input; the input
// solutions accumulate in par (summed and reduced, or as a box for the wrapping-free algorithm).
//
// Syntax:
//           ReachStep next = sys.post(step.state, alg::Standard{.time_step = 0.1});
//
// Inputs:
//           state - the state of init_reach or of the previous post
//           alg - the algorithm and options of init_reach
//
// Outputs:
//           next - time_interval and time_point of the step, and the state for the next
//
// See also: init_reach, reach
//
// References:
//    [1] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.
//    [2] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>
#include <variant>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the sum of the boxes of a, b and c, shifted by -shift: CORA's interval arithmetic.
Zonotope aux_box_sum(const Zonotope &a, const Zonotope &b, const Zonotope &c, const Tensor &shift) {
    return (a.interval() + b.interval() + c.interval() - shift).zonotope();
}


/// The sets of a step: the homogeneous ones at its end and over it, and the particular solution.
struct Propagated {
    Zonotope hom, hom_tp, par;
};
/// The sets of the wrapping-free algorithm: the constant part joins the box of the particular
/// solution.
Propagated aux_wrapping_free(const ReachState &state, const Tensor &e_at, const Zonotope &aux) {
    const Zonotope &trans = state.trans;
    // only the center of the constant part is propagated, its width joins the box
    return {state.homogeneous.linear_map(e_at) + trans.center(),
            state.homogeneous_time_point.linear_map(e_at) + trans.center(),
            aux_box_sum(state.par, aux, trans, trans.center())};
}
/// The sets of the standard algorithm: the constant part is added and the sets are reduced.
Propagated aux_standard(const ReachState &state, const Tensor &e_at, const Zonotope &aux,
                        int zonotope_order) {
    const Zonotope &trans = state.trans;
    return {state.homogeneous.linear_map(e_at).plus(trans).reduce(zonotope_order),
            state.homogeneous_time_point.linear_map(e_at).plus(trans).reduce(zonotope_order),
            state.par.plus(aux).reduce(zonotope_order)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::post are wrong.
void aux_check_inputs(const LinearSys &self, const ReachState &state, const alg::LinearReach &alg) {
    // the algorithm first, then its options and the state against the system
    const StepAlgorithm o = priv_step_algorithm("post", alg);
    std::visit([](const auto &a) { a.validate(); }, alg);
    self.validate_step("post", state.homogeneous, o.time_step, o.taylor_terms);
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("post: it supports a single system, not a batch of matrices A"));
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
    const StepAlgorithm o = priv_step_algorithm("post", alg);
    // 2. the powers of A
    TaylorLinSys taylor(A());
    // 3. the propagation matrix of the step
    const Tensor e_at = taylor.e_adt(o.time_step);
    // 4. the auxiliary set of the step
    const Zonotope aux = state.aux.linear_map(e_at);
    // 5. the propagated sets
    const auto [hom, hom_tp, par] = o.wrapping_free
                                        ? aux_wrapping_free(state, e_at, aux)
                                        : aux_standard(state, e_at, aux, o.zonotope_order);
    // 6. the sets of the step and the state for the next
    return {hom.plus(par), hom_tp.plus(par), {hom, hom_tp, aux, par, state.trans}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
