// priv_lin_reach - one step of a nonlinear system by conservative linearization
//
// The step linearizes at (x*, u*), solves the affine system from R - x* by one step of
// LinearSys, and adds the solution of the linearization error L. L is guessed as 1.1
// times the error of the step before (0 at the first), the set of the step is enlarged by the
// solution of the guess, and the error over that set is computed (priv_abstrerr_lin). While it
// exceeds the guess somewhere, the guess becomes the error; then its solution is added to both
// sets. A maximum that skips NaN keeps an error of 0 over a guess of 0 out of the count, and
// all-NaN ends the loop.
//
// With another linear step at tensor order 2 the step is bit for bit at nearest. error_bound =
// loop: 1.1 times the last error is the input [-g, g] of one linear step, the Hessian over its set
// (with the expansion point) is the error, accepted when it is at most g entry by entry, else the
// new guess; the sets are one step with it as input. error_bound = region: a region checked once
// replaces the guess and the loop.
//
// Syntax:
//           NonlinearStep s = priv_lin_reach(sys, R, error, U, alg);
//
// Inputs:
//           sys - the system
//           R - the set at the start of the step
//           error - the error bound of the step before
//           U - the input set (uncentered)
//           alg - the options of "lin"
//
// Outputs:
//           s - the sets over the step and at its end, and the error bound of this step
//
// See also: priv_abstrerr_lin, NonlinearSys::linearize, LinearSys::one_step
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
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
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "dynamics/linear_sys/private/priv_float_step.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_lin_loop.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The linear step of the input set V from R (the sets of the window and of the end of the step),
/// reachFloatInput (coralean) or oneStep in closed form (closed_form).
using LinearStepFn = std::function<FloatStep(const Zonotope &V)>;


// The linear step ---------------------------------------------------------------------------------

/// The linear step of the affine system at x* from R under the input set V (oneStepFloat):
/// reachFloatInput or oneStep in closed form; the matrices once.
class LeanStepper {
  public:
    LeanStepper(const Tensor &A, const Tensor &xs, const Zonotope &R, const alg::Linearization &alg)
        : xs_(xs), R_(R), order_(alg.zonotope_order),
          closed_form_(alg.linear_step == alg::LinearStep::closed_form) {
        if (closed_form_) {
            closed_.emplace(A, alg.time_step, std::max(2, alg.taylor_terms)); // order >= 2
        } else {
            lean_.emplace(A, alg.time_step, alg.taylor_terms);
        }
        if (!(closed_form_ ? closed_->admissible() : lean_->admissible())) {
            CORA_FAIL(Error::not_converged,
                      "no admissible Taylor order for the linearized system (the time_step "
                      "may be too large)");
        }
    }

    /// The sets over the step and at its end, for the input set V.
    FloatStep operator()(const Zonotope &V) const {
        if (!closed_form_) {
            return lean_->step(xs_, V, R_, order_);
        }
        // the constant input is the center of V, the time-varying one V without it
        const ClosedFormStep S =
            closed_->step(R_ - xs_.squeeze(-1), V - V.center(), V.center().expand_dims(-1));
        return FloatStep{S.time_interval + xs_.squeeze(-1), S.time_point + xs_.squeeze(-1)};
    }

  private:
    Tensor xs_;
    Zonotope R_;
    int order_;
    bool closed_form_;
    std::optional<FloatStepper> lean_;
    std::optional<ClosedFormStepper> closed_;
};


// The region step ---------------------------------------------------------------------------------

/// max over the coordinates of max(|lo|, |hi|), the bound of the region step; NaN if one is.
double aux_bound(const Box &b) {
    double out = 0;
    for (std::size_t i = 0; i < b.lo.size(); ++i) {
        const double v = std::max(std::abs(b.lo[i]), std::abs(b.hi[i]));
        if (std::isnan(v)) {
            return v;
        }
        out = std::max(out, v);
    }
    return out;
}

/// The region the step stays in: X + [-delta, delta] at delta = (2 M0 + 1) dt, if
/// the bound M of f over it and U keeps M dt < delta, then two Picard iterates; none otherwise.
std::optional<Box> aux_region(const NonlinearSys &sys, const Tensor &like, const Box &X,
                              const std::optional<Box> &Ub, double dt) {
    priv_check_domain(sys, like, X, Ub); // a box inside Omega: it fails where Omega would
    const double M0 = aux_bound(priv_enclosure(sys, like, X, Ub));
    const double delta = ((M0 + M0) + 1.0) * dt;
    Box Omega = X;
    for (std::size_t i = 0; i < X.lo.size(); ++i) {
        Omega.lo[i] = X.lo[i] - delta;
        Omega.hi[i] = X.hi[i] + delta;
    }
    priv_check_domain(sys, like, Omega, Ub);
    const double M = aux_bound(priv_enclosure(sys, like, Omega, Ub));
    if (!(M * dt < delta)) {
        return std::nullopt;
    }
    // X + [0, dt] f(Omega, U), twice; the first image is checked too
    const auto picard = [&](const Box &O) {
        const Box F = priv_enclosure(sys, like, O, Ub);
        Box out = X;
        for (std::size_t i = 0; i < X.lo.size(); ++i) {
            out.lo[i] = X.lo[i] + std::min(0.0, dt * F.lo[i]);
            out.hi[i] = X.hi[i] + std::max(0.0, dt * F.hi[i]);
        }
        return out;
    };
    const Box image = picard(Omega);
    priv_check_domain(sys, like, image, Ub);
    return picard(image);
}

/// The step of the error bound region: the region, the Hessian remainder over it, and
/// one linear step with f(x*, u*) + B (U - u*) + [-l, l] as input.
NonlinearStep aux_region_step(const NonlinearSys &sys, const Zonotope &R,
                              const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    const Tensor &like = R.center().expand_dims(-1);
    const int64_t n = sys.dim(), m = sys.input_dim();
    // without an input set the input is the origin
    const std::optional<Zonotope> Uz =
        m > 0 ? std::optional<Zonotope>(U ? *U
                                          : Zonotope(like.zeros_like({m}), like.zeros_like({0, m})))
              : std::nullopt;
    const Box X = priv_zonotope_box(R);
    const std::optional<Box> Ub = Uz ? std::optional<Box>(priv_zonotope_box(*Uz)) : std::nullopt;
    const std::optional<Box> Omega = aux_region(sys, like, X, Ub, alg.time_step);
    if (!Omega) {
        CORA_FAIL(Error::not_converged,
                  "the region check of the step failed (the time_step may be too large)");
    }
    // x*, A, B and f(x*, u*) + B (U - u*)
    const AdaptiveLinearization L = priv_linearize_adaptive(sys, Uz, like, alg.time_step);
    const Vec us = Uz ? Uz->center().expand_dims(-1).data() : Vec{};
    // the Hessian over the region and U, both holding the expansion point
    const Box Xh = priv_hull(*Omega, L.xs);
    const std::optional<Box> Uh = Uz ? std::optional<Box>(priv_hull(*Ub, us)) : std::nullopt;
    priv_check_domain(sys, like, Xh, Uh);
    const Box err = priv_hessian_remainder(priv_hessian(sys, like, Xh, Uh), {}, Xh, Uh, L.xs, us, n,
                                           priv_slope(sys, like, Xh, Uh, L.xs, us));
    const LeanStepper step(L.J.x, L.xs_t, R, alg);
    const FloatStep S = step(L.Vbase + priv_box_zonotope(like, err));
    return {S.first, S.second, priv_column(like, err.hi)};
}

/// The step of the error bound loop (priv_lin_loop).
NonlinearStep aux_loop_step(const NonlinearSys &sys, const Zonotope &R, const Tensor &error,
                            const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    auto out = priv_lin_loop<Zonotope>(
        sys, R.center().expand_dims(-1), error, U, alg,
        [&](const AdaptiveLinearization &L) { return LeanStepper(L.J.x, L.xs_t, R, alg); },
        [](const Zonotope &Z) { return Z; });
    return {std::move(out.time_interval), std::move(out.time_point), std::move(out.error)};
}

/// The step with a linear step of alg.linear_step: the guess of the error enters the
/// input of the step, and the accepted error is part of the input of the step that is returned.
NonlinearStep aux_lean_step(const NonlinearSys &sys, const Zonotope &R, const Tensor &error,
                            const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    const double dt = alg.time_step;
    // the affine system; its input without the error is f(x*, u*) + B (U - u*), centered at f
    const Linearized lin = sys.linearize(R, U, dt);
    priv_check_domain_point(sys, lin.x_star, lin.u_star);
    const Zonotope V_base = Zonotope(lin.u_const, lin.U.generators());
    const LeanStepper step(lin.sys.A(), lin.x_star.expand_dims(-1), R, alg);
    // the centered input set; without one, the input 0
    const std::optional<Zonotope> U0 =
        priv_centered_inputs(R.center().expand_dims(-1), sys.input_dim(), U);

    // the error: guessed, checked over the window it allows, and enlarged until it holds
    Tensor bound = error;
    std::optional<AbstractionError> err;
    double perf = std::numeric_limits<double>::infinity();
    while (perf > 1) {
        const Tensor applied = bound * 1.1;
        const Zonotope V_guess = Zonotope(applied.zeros_like().squeeze(-1), applied.diag());
        const Zonotope window = step(V_base + V_guess).first;
        // the error is computed relative to the point of linearization
        const Zonotope relative = Zonotope(window.center() - lin.x_star, window.generators());
        err = priv_abstrerr_lin(sys, relative, lin, U0, alg);
        perf = priv_ratio_max(err->bound, applied);
        bound = err->bound;
        priv_check_exploded(bound);
    }
    // the error is part of the input of the step that returns the sets
    const FloatStep S = step(V_base + err->set);
    return {S.first, S.second, bound};
}


/// The gradient would silently miss terms of the steps that compute on host numbers: refused.
void aux_check_differentiable(const Zonotope &R, const std::optional<Zonotope> &U) {
    if (R.center().expand_dims(-1).requires_grad() ||
        R.generators().matrix_transpose().requires_grad() ||
        (U && (U->center().expand_dims(-1).requires_grad() ||
               U->generators().matrix_transpose().requires_grad()))) {
        CORA_FAIL(Error::not_supported,
                  "the closed_form, region and coralean steps compute on host "
                  "numbers and are not differentiable; use linear_step cora and error_bound "
                  "loop for gradients");
    }
}

/// The step with another linear step than cora: the region at tensor order 2, else the loop with
/// that step.
NonlinearStep aux_other_step(const NonlinearSys &sys, const Zonotope &R, const Tensor &error,
                             const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    aux_check_differentiable(R, U);
    if (alg.error_bound == alg::ErrorBound::region && alg.tensor_order == 2) {
        return aux_region_step(sys, R, U, alg);
    }
    if (alg.tensor_order == 2) {
        return aux_loop_step(sys, R, error, U, alg);
    }
    return aux_lean_step(sys, R, error, U, alg);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The ratios of the errors ------------------------------------------------------------------------

double priv_ratio_max(const Tensor &true_error, const Tensor &applied) {
    // 1. the entries on the host
    const std::vector<double> e = true_error.data(), a = applied.data();
    // 2. no ratio yet
    double out = std::numeric_limits<double>::quiet_NaN();
    // 3. a 0/0 entry is skipped, as MATLAB's max skips NaN
    for (std::size_t i = 0; i < e.size(); ++i) {
        const double r = e[i] / a[i];
        if (!std::isnan(r) && (std::isnan(out) || r > out)) {
            out = r;
        }
    }
    // 4. the largest ratio
    return out;
}

bool priv_exploded(const Tensor &error) {
    // 1. an entry above 1e100 is an explosion, and so is NaN, which the comparison refuses
    for (const double v : error.data()) {
        if (!(v <= 1e100)) {
            return true;
        }
    }
    // 2. none
    return false;
}


// The loop and the step ---------------------------------------------------------------------------

// NOLINT(length): the loop of the guess, one call per step
AbstractionError
priv_error_loop(const Linearized &lin, TaylorLinSys &taylor, const Tensor &error, double dt,
                int eta,
                const std::function<AbstractionError(const Zonotope &R_guess)> &error_over) {
    // 1. the sets of the guess live on one block of the state
    const Blocks blocks = priv_one_block(error.shape()[0]);
    // 2. the guess is the error of the step before; no error yet, no ratio
    Tensor bound = error;
    std::optional<AbstractionError> err;
    double perf = std::numeric_limits<double>::infinity();
    // 3. guess 1.1 times the last error, solve it over the step, check the error over that set
    while (perf > 1) {
        // a. the guess
        const Tensor applied = bound * 1.1;
        // b. its solution over the step
        const Zonotope R_guess = priv_particular_time_varying(
            lin.sys, taylor, blocks, Zonotope(applied.zeros_like().squeeze(-1), applied.diag()), dt,
            eta)[0];
        // c. the error over that set
        err = error_over(R_guess);
        // d. its ratio to the guess
        perf = priv_ratio_max(err->bound, applied);
        // e. the error is the next guess; it has not exploded
        bound = err->bound;
        priv_check_exploded(bound);
    }
    // 4. the error that holds
    return *err;
}

NonlinearStep priv_lin_reach(const NonlinearSys &sys, const Zonotope &R, const Tensor &error,
                             const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    // 1. another linear step than cora
    if (alg.linear_step != alg::LinearStep::cora) {
        return aux_other_step(sys, R, error, U, alg);
    }
    // 2. the affine system
    const Linearized lin = sys.linearize(R, U, alg.time_step);
    priv_check_domain_point(sys, lin.x_star, lin.u_star);
    // 3. its step from R - x*
    AffineStep step = priv_affine_step(lin.sys, R - lin.x_star, lin.U, lin.u_const, alg.time_step,
                                       alg.taylor_terms);
    // 4. the centered input set; without one, the input 0
    const std::optional<Zonotope> U0 =
        priv_centered_inputs(R.center().expand_dims(-1), sys.input_dim(), U);
    // 5. the error: guessed, checked over the set it allows, and enlarged until it holds
    const AbstractionError err = priv_error_loop(
        lin, step.taylor, error, alg.time_step, alg.taylor_terms, [&](const Zonotope &R_guess) {
            return priv_abstrerr_lin(sys, step.time_interval + R_guess, lin, U0, alg);
        });
    // 6. the solution of the error moves both sets
    const Zonotope R_error = priv_particular_time_varying(
        lin.sys, step.taylor, step.blocks, err.set, alg.time_step, alg.taylor_terms)[0];
    // 7. the sets return to the coordinates of the state
    return {(step.time_interval + lin.x_star) + R_error, (step.time_point + lin.x_star) + R_error,
            err.bound};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
