// priv_lin_reach_poly - one step of "lin" from a polynomial zonotope
//
// As priv_lin_reach, but the set is a polynomial zonotope, so the dependency on the initial set
// stays through the linear part: e^{A dt} maps R - x* exactly, the hull with the start set and
// the curvature F R are enclosures that keep the factors. The linearization error is the one of
// "lin" (priv_abstrerr_lin, over the zonotope that encloses the step), a zonotope, and it joins
// both sets as independent generators. The linearization point is the
// center c of the representation, which is a point of the set (all factors zero); the region of
// the Hessian still joins the box with it (priv_abstrerr_lin).
//
// With another linear step than cora, at tensor order 3 or with error_bound = loop, the step is
// bit for bit at nearest (priv_lin_loop): [e^{A dt}] R keeps the factors,
// the hull of R and [e^{A dt}] R + Pu is enclose with one new factor, [F] R and the input solutions
// join as independent generators; the Hessian is read over zonotope(Rmax). At tensor order 3 it
// has no gradient, which linear_step = cora has.
//
// Syntax:
//           PolyNonlinearStep s = priv_lin_reach_poly(sys, R, error, U, alg);
//
// Inputs:
//           sys - the system
//           R - the polynomial zonotope at the start of the step
//           error - the error bound of the step before
//           U - the input set (uncentered, optional)
//           alg - the options of "lin"
//
// Outputs:
//           s - the sets over the step and at its end, and the error bound of this step
//
// See also: priv_lin_reach, priv_poly_reach
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_lin_loop.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The linear step ---------------------------------------------------------------------------------

/// The closed-form linear step of the affine system at x*: both
/// sets of one step of x' = A x + u, u in V, from the polynomial zonotope R, shifted back by x*.
class PolyStepper {
  public:
    PolyStepper(const Tensor &A, const Tensor &xs, const PolyZonotope &R,
                const alg::Linearization &alg)
        : stepper_(A, alg.time_step, std::max(2, alg.taylor_terms)), xs_(xs),
          X_(priv_poly_plus(R, Zonotope((xs * -1.0).squeeze(-1), xs.zeros_like({0, xs.size(0)})))) {
        if (!stepper_.admissible()) {
            CORA_FAIL(Error::not_converged,
                      "no admissible Taylor order for the linearized system (the time_step "
                      "may be too large)");
        }
    }

    /// The sets over the step and at its end for the input set V.
    std::pair<PolyZonotope, PolyZonotope> operator()(const Zonotope &V) const {
        // the constant input is the center of V, the time-varying one V without it
        const Tensor &u = V.center().expand_dims(-1);
        const Zonotope Vc = Zonotope(u.zeros_like().squeeze(-1), V.generators());
        const Zonotope point = Zonotope(u.squeeze(-1), u.zeros_like({0, u.size(0)}));
        const Zonotope PU = stepper_.input_solution(Vc);
        const Zonotope Pu = stepper_.input_solution(point);
        const Zonotope C_input = point.linear_map(stepper_.G());
        // Htp = [e^{A dt}] X + Pu and the curvature [F] X
        const PolyZonotope Htp = priv_poly_plus(priv_poly_interval_map(stepper_.e_adt(), X_), Pu);
        const PolyZonotope C_state = priv_poly_interval_map(stepper_.F(), X_);
        const PolyZonotope Hti = priv_poly_plus(priv_poly_enclose_shared(X_, Htp), C_state);
        // Rtp = Htp + PU and Rti = (Hti + PU) + [G] u, back in the coordinates of the state
        const PolyZonotope Rtp = priv_poly_plus(Htp, PU);
        const PolyZonotope Rti = priv_poly_plus(priv_poly_plus(Hti, PU), C_input);
        return {back(Rti), back(Rtp)};
    }

  private:
    PolyZonotope back(const PolyZonotope &Z) const {
        return priv_poly_plus(Z, Zonotope(xs_.squeeze(-1), xs_.zeros_like({0, xs_.size(0)})));
    }
    ClosedFormStepper stepper_;
    Tensor xs_;
    PolyZonotope X_;
};


// The step ----------------------------------------------------------------------------------------

/// Raises where the default options at tensor order 3 would drop a gradient without a word: the
/// loop computes on host numbers.
void aux_check_differentiable(const PolyZonotope &R, const std::optional<Zonotope> &U,
                              const alg::Linearization &alg) {
    const bool gradient = R.center().requires_grad() || R.generators().requires_grad() ||
                          R.independent_generators().requires_grad() ||
                          (U && (U->center().requires_grad() || U->generators().requires_grad()));
    if (alg.tensor_order == 3 && alg.error_bound == alg::ErrorBound::region && gradient) {
        CORA_FAIL(Error::not_supported,
                  "the step of tensor_order 3 computes on host numbers and is not differentiable; "
                  "use linear_step cora for gradients");
    }
}

/// The step of the loop on a polynomial zonotope (priv_lin_loop), the Hessian read over
/// zonotope(Rmax).
PolyNonlinearStep aux_lean_step(const NonlinearSys &sys, const PolyZonotope &R, const Tensor &error,
                                const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    auto out = priv_lin_loop<PolyZonotope>(
        sys, R.center().expand_dims(-1), error, U, alg,
        [&](const AdaptiveLinearization &L) { return PolyStepper(L.J.x, L.xs_t, R, alg); },
        [](const PolyZonotope &Z) { return Z.zonotope(); });
    return {std::move(out.time_interval), std::move(out.time_point), std::move(out.error)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope priv_poly_exp_map(TaylorLinSys &taylor, double dt, const PolyZonotope &Z,
                               bool change) {
    // 1. the lean backend: the enclosure, mid and radius apart
    if (taylor.encloses()) {
        const Interval E = taylor.e_adt_enclosure(dt);
        const Tensor I = taylor.A().eye_like();
        return priv_poly_interval_map(change ? Interval::matrix(E.inf() - I, E.sup() - I) : E, Z);
    }
    // 2. else the exponential
    const Tensor E = taylor.e_adt(dt);
    return Z.linear_map(change ? E - E.eye_like() : E);
}

PolyStepPieces::PolyStepPieces(const NonlinearSys &sys, const PolyZonotope &R,
                               const std::optional<Zonotope> &U, double dt, int eta)
    : lin(sys.linearize_impl(R.center(), U, dt)), R_delta(R.plus(lin.x_star * -1.0)),
      taylor(lin.sys.A()), blocks(priv_one_block(sys.dim())),
      PU(priv_particular_time_varying(lin.sys, taylor, blocks, lin.U, dt, eta)[0]),
      Pu(priv_particular_constant(lin.sys, taylor, blocks,
                                  Zonotope(lin.u_const, lin.u_const.zeros_like({0, sys.dim()})), dt,
                                  eta)),
      R_tp(priv_poly_exp_map(taylor, dt, R_delta).plus(Pu.time_point[0]).plus(PU)),
      R_ti(R_delta.enclose(priv_poly_exp_map(taylor, dt, R_delta).plus(Pu.time_point[0]))
               .plus(R_delta.linear_map(lin.sys.correction_matrix_state(dt, eta)))
               .plus(PU + Pu.input_curvature[0])) {
    // 1. the dynamics are defined at the expansion point
    priv_check_domain_point(sys, lin.x_star, lin.u_star);
    // 2. the centered input set; none for a system without inputs
    if (const int64_t m = sys.input_dim(); m > 0) {
        U0 = U ? *U - U->center()
               : Zonotope(R.center().zeros_like({m}), R.center().zeros_like({0, m}));
    }
}

bool priv_is_proven_poly_step(const alg::Linearization &alg) {
    // 1. CORALean's loop has its own linear step and no region check; nor has tensor order 3
    return alg.linear_step != alg::LinearStep::cora &&
           (alg.tensor_order == 3 || alg.error_bound == alg::ErrorBound::loop);
}

PolyNonlinearStep priv_lin_reach_poly(const NonlinearSys &sys, const PolyZonotope &R,
                                      const Tensor &error, const std::optional<Zonotope> &U,
                                      const alg::Linearization &alg) {
    // 1. the loop with another linear step than cora, bit for bit at nearest
    if (priv_is_proven_poly_step(alg)) {
        aux_check_differentiable(R, U, alg);
        return aux_lean_step(sys, R, error, U, alg);
    }
    // 2. the affine system and its step from R - x*, the sets of the input
    PolyStepPieces s(sys, R, U, alg.time_step, alg.taylor_terms);
    // 3. the error: guessed, checked over the set it allows, and enlarged until it holds
    const AbstractionError err = priv_error_loop(
        s.lin, s.taylor, error, alg.time_step, alg.taylor_terms, [&](const Zonotope &R_guess) {
            return priv_abstrerr_lin(sys, s.R_ti.plus(R_guess).zonotope(), s.lin, s.U0, alg);
        });
    // 4. the solution of the error joins both sets as independent generators
    const Zonotope R_error = priv_particular_time_varying(s.lin.sys, s.taylor, s.blocks, err.set,
                                                          alg.time_step, alg.taylor_terms)[0];
    // 5. the sets in the coordinates of the state
    return {s.R_ti.plus(s.lin.x_star).plus(R_error), s.R_tp.plus(s.lin.x_star).plus(R_error),
            err.bound};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
