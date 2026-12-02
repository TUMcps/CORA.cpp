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
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_steps.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The box of the sum of the boxes of a, b and c, shifted by -shift: CORA's interval arithmetic.
Zonotope aux_box_sum(const Zonotope &a, const Zonotope &b, const Zonotope &c, const Tensor &shift) {
    return (a.interval() + b.interval() + c.interval() - shift).zonotope();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::post are wrong.
void aux_check_inputs(const LinearSys &self) {
    if (!(self.A().ndim() == 2))
        CORA_FAIL(Error::not_supported,
                  std::string("post: it supports a single system, not a batch of matrices A"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachStep LinearSys::post(const ReachState &state, const alg::LinearReach &alg) const {
    // check inputs
    InputChecks checks;

    const StepAlgorithm o = priv_step_algorithm("post", alg);
    if (checks.on()) std::visit([](const auto &a) { a.validate(); }, alg);

    if (checks.on()) validate_step("post", state.homogeneous, o.time_step, o.taylor_terms);

    if (checks.on()) aux_check_inputs(*this);

    TaylorLinSys taylor(A());
    const Tensor e_at = taylor.e_adt(o.time_step);
    const Zonotope &trans = state.trans;
    Zonotope hom = state.homogeneous.linear_map(e_at),
             hom_tp = state.homogeneous_time_point.linear_map(e_at);
    const Zonotope aux = state.aux.linear_map(e_at);
    Zonotope par = state.par;
    if (o.wrapping_free) {
        // only the center of the constant part is propagated, its width joins the box
        hom = hom + trans.center();
        hom_tp = hom_tp + trans.center();
        par = aux_box_sum(state.par, aux, trans, trans.center());
    } else {
        hom = hom.plus(trans).reduce(o.zonotope_order);
        hom_tp = hom_tp.plus(trans).reduce(o.zonotope_order);
        par = state.par.plus(aux).reduce(o.zonotope_order);
    }
    return {hom.plus(par), hom_tp.plus(par), {hom, hom_tp, aux, par, trans}};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
