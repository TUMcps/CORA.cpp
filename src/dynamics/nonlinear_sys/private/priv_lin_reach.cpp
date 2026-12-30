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
// With another linear step the step is bit for bit at nearest: error_bound = loop guesses the
// error as input of one linear step (tensor order 3 without third derivatives), region checks one
// region once.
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
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "dynamics/linear_sys/private/priv_float_step.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_inner.h"
#include "dynamics/nonlinear_sys/private/priv_lin_loop.h"
#include "global/nearest_interval.h"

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
        out = priv_max(out, priv_max(std::abs(b.lo[i]), std::abs(b.hi[i])));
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
            out.lo[i] = X.lo[i] + priv_min(0.0, dt * F.lo[i]);
            out.hi[i] = X.hi[i] + priv_max(0.0, dt * F.hi[i]);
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

/// The step with another linear step than cora: the region at tensor order 2 and error_bound =
/// region, else the loop with that step.
NonlinearStep aux_other_step(const NonlinearSys &sys, const Zonotope &R, const Tensor &error,
                             const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    priv_check_differentiable(R, U);
    if (alg.error_bound == alg::ErrorBound::region && alg.tensor_order == 2) {
        return aux_region_step(sys, R, U, alg);
    }
    return aux_loop_step(sys, R, error, U, alg);
}


// A step of the inner approximation ---------------------------------------------------------------

/// A box that holds b in its interior: wider by 1/16 of the width and 2^-40.
Box aux_wider(Box b) {
    for (std::size_t i = 0; i < b.lo.size(); ++i) {
        const double w = (b.hi[i] - b.lo[i]) * 0x1p-4 + 0x1p-40;
        b.lo[i] -= w;
        b.hi[i] += w;
    }
    return b;
}

/// The options of the proven step inside a step of the inner approximation.
alg::Linearization aux_inner_options(double time_step) {
    alg::Linearization alg;
    alg.time_step = time_step;
    alg.taylor_terms = 10;
    alg.zonotope_order = 50;
    alg.linear_step = alg::LinearStep::coralean;
    alg.error_bound = alg::ErrorBound::loop;
    return alg;
}

/// The remainder of the linearization L over the set S of all runs of a step under the point U.
/// Raises Error::out_of_domain unless f is smooth on a box around S.
Zonotope aux_inner_remainder(const NonlinearSys &sys, const Zonotope &S,
                             const std::optional<Zonotope> &U, const AdaptiveLinearization &L,
                             const alg::Linearization &alg) {
    const Tensor &like = L.xs_t;
    const std::optional<Box> Ub = U ? std::optional<Box>(priv_zonotope_box(*U)) : std::nullopt;
    priv_check_domain(sys, like, aux_wider(priv_zonotope_box(S.reduce(alg.zonotope_order))), Ub);
    // the box of the set with x*
    const Box X = priv_hull(priv_zonotope_box(S), L.xs);
    priv_check_domain(sys, like, X, Ub);
    const Vec us = U ? U->center().data() : Vec{};
    return priv_box_zonotope(like, priv_hessian_remainder(priv_hessian(sys, like, X, Ub), {}, X, Ub,
                                                          L.xs, us, sys.dim(),
                                                          priv_slope(sys, like, X, Ub, L.xs, us)));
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


/// The gradient would silently miss terms of the steps that compute on host numbers: refused.
void priv_check_differentiable(const Zonotope &R, const std::optional<Zonotope> &U) {
    // 1. refused where the set or the inputs need gradients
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


// The loop and the step ---------------------------------------------------------------------------

std::function<Zonotope(const Zonotope &V)>
priv_guess_solution(const LinearSys &sys, TaylorLinSys &taylor, double dt, int eta) {
    // 1. the solution of the time-varying input, on one block
    return [&taylor, sys, dt, eta](const Zonotope &V) {
        return priv_particular_time_varying(sys, taylor, priv_one_block(V.dim()), V, dt, eta)[0];
    };
}

// NOLINT(length): the loop of the guess, one call per step
AbstractionError
priv_error_loop(const Tensor &error, const std::function<Zonotope(const Zonotope &V)> &solution,
                const std::function<AbstractionError(const Zonotope &R_guess)> &error_over) {
    // 1. the guess is the error of the step before; no error yet, no ratio
    Tensor bound = error;
    std::optional<AbstractionError> err;
    double perf = std::numeric_limits<double>::infinity();
    // 2. guess 1.1 times the last error, solve it over the step, check the error over that set
    while (perf > 1) {
        // a. the guess
        const Tensor applied = bound * 1.1;
        // b. its solution over the step
        const Zonotope R_guess =
            solution(Zonotope(applied.zeros_like().squeeze(-1), applied.diag()));
        // c. the error over that set
        err = error_over(R_guess);
        // d. its ratio to the guess
        perf = priv_ratio_max(err->bound, applied);
        // e. the error is the next guess; it has not exploded
        bound = err->bound;
        priv_check_exploded(bound);
    }
    // 3. the error that holds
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
        error, priv_guess_solution(lin.sys, step.taylor, alg.time_step, alg.taylor_terms),
        [&](const Zonotope &R_guess) {
            return priv_abstrerr_lin(sys, step.time_interval + R_guess, lin, U0, alg);
        });
    // 6. the solution of the error moves both sets
    const Zonotope R_error = priv_particular_time_varying(
        lin.sys, step.taylor, step.blocks, err.set, alg.time_step, alg.taylor_terms)[0];
    // 7. the sets return to the coordinates of the state
    return {(step.time_interval + lin.x_star) + R_error, (step.time_point + lin.x_star) + R_error,
            err.bound};
}

InnerError priv_inner_error(const NonlinearSys &sys, const Interval &X, const Tensor &error,
                            const std::optional<Tensor> &u, double time_step) {
    // 1. the proven step of the box under the constant input
    const alg::Linearization alg = aux_inner_options(time_step);
    const Zonotope R = priv_box_zonotope(error, {X.inf().data(), X.sup().data()});
    const std::optional<Zonotope> U =
        u ? std::optional(Zonotope(*u, u->zeros_like({0, u->size(0)}))) : std::nullopt;
    // 2. the set of all its runs, and its linearization
    const NonlinearStep S = aux_loop_step(sys, R, error, U, alg);
    const AdaptiveLinearization L =
        priv_linearize_adaptive(sys, U, R.center().expand_dims(-1), time_step);
    // 3. the runs exist on a box around that set; the remainder over it
    const Zonotope rest = aux_inner_remainder(sys, S.time_interval, U, L, alg);
    // 4. one linear step from x* alone
    const Tensor xs = L.xs_t.squeeze(-1);
    const LeanStepper step(L.J.x, L.xs_t, Zonotope(xs, xs.zeros_like({0, sys.dim()})), alg);
    return {L.J.x, L.xs, step(L.Vbase + rest).second, S.error};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
