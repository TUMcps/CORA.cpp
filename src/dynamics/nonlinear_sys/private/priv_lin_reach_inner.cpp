// priv_lin_reach_inner - one step of the inner approximation of a nonlinear system
//
// The step linearizes at the center of the box around R, moved half a step along the flow, and
// solves the affine system x' = A x + u over one step: the solution at the end is the polytope
// e^{A dt} (R - x*) + x* + T u. The error of the linearization is guessed as 1.1 times that of the
// step before, solved over the step by the series of the time-varying input (summed until the
// terms vanish in floating point), and enlarged until the Lagrange remainder over the window fits.
// The set at the end of the step is the Minkowski difference of the affine solution and the
// solution of the error. The set over the step is the convex hull of the difference of the start
// set and the end set with the curvature C (the correction matrices F and G, summed to floating
// point as well) of the box and the input, each moved by 2 center(C), as constrained zonotopes.
//
// Syntax:
//           std::optional<InnerStep> s = priv_lin_reach_inner(sys, R, error, U, alg);
//
// Inputs:
//           sys - the system
//           R - the polytope at the start of the step
//           error - the error bound of the step before (n, 1)
//           U - the input set (uncentered)
//           alg - time_step and the tensor order
//
// Outputs:
//           s - the polytope at the end, the constrained zonotope over the step, the error bound;
//             none if the box around R is empty
//
// See also: priv_lin_reach, priv_abstrerr_lin, Polytope::mink_diff
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Inner approximations of reachable sets for
//        nonlinear systems using the Minkowski difference", IEEE Control Systems Letters, 2024.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@contDynamics/linReachInner.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/algorithms/inner_minkdiff.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_inner.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The series --------------------------------------------------------------------------------------

/// The most terms of a series that runs to floating-point precision.
constexpr int kMaxTerms = 75;

/// Raises if the series has not converged: the term is infinite or the terms ran out.
void aux_check_converged(const std::vector<double> &term, int eta, const char *what) {
    bool infinite = false;
    for (const double v : term) {
        infinite = infinite || std::isinf(v);
    }
    if (infinite || eta == kMaxTerms) {
        CORA_FAIL(Error::not_converged, std::string("time_step is too large for the ") + what +
                                            " of the linearized system");
    }
}

/// The solution at the end of the step of the input u(t) in V: the series summed until its terms
/// are below the machine epsilon.
Zonotope aux_time_varying(TaylorLinSys &taylor, const Zonotope &V, double dt) {
    Zonotope sum = V * dt;
    for (int eta = 1; eta <= kMaxTerms; ++eta) {
        const Tensor term = taylor.Apower(eta) * taylor.dtoverfac(dt, eta + 1);
        const std::vector<double> t = term.data();
        aux_check_converged(t, eta, "error solution");
        bool small = true;
        for (const double v : t) {
            small = small && std::abs(v) <= machine_eps();
        }
        if (small) {
            break;
        }
        sum = sum.plus(V.linear_map(term));
    }
    return sum;
}

/// The solution at the end of the step of the constant input u, a vector (n): A^-1 (e^{A dt} - I) u
/// if A is invertible, else the series summed until its terms are below the machine epsilon.
Tensor aux_constant(TaylorLinSys &taylor, const Tensor &u, double dt) {
    const Tensor col = u.expand_dims(-1);
    if (const std::optional<Tensor> Ainv = taylor.Ainv()) {
        const Tensor e = taylor.e_adt(dt);
        return Ainv->matmul(e - e.eye_like(e.shape()[0])).matmul(col).squeeze(-1);
    }
    Tensor sum = taylor.A().eye_like(taylor.A().shape()[0]) * dt;
    for (int eta = 1; eta <= kMaxTerms; ++eta) {
        const Tensor term = taylor.Apower(eta) * taylor.dtoverfac(dt, eta + 1);
        const std::vector<double> t = term.data(), s = sum.data();
        aux_check_converged(t, eta, "constant input solution");
        bool small = true;
        for (std::size_t i = 0; i < t.size(); ++i) {
            small = small && std::abs(t[i]) <= machine_eps() * std::abs(s[i]);
        }
        if (small) {
            break;
        }
        sum = sum + term;
    }
    return sum.matmul(col).squeeze(-1);
}

/// The polytope P - S for a zonotope S.
Polytope aux_mink_diff(const Polytope &P, const Zonotope &S) {
    return P.mink_diff(S).as<Polytope>();
}


// The affine system -------------------------------------------------------------------------------

/// The solution of the affine system over the step, relative to the expansion point x*.
struct Affine {
    Linearized lin;
    TaylorLinSys taylor;
    Polytope time_point; ///< at the end of the step, relative to x*
    Zonotope curvature;  ///< the curvature C of the box and the input
    Interval window;     ///< the box over the step without the error, relative to x*
};

/// The affine system at the center of the box, moved half a step along the flow, and its solution
/// from R over one step.
Affine aux_affine(const NonlinearSys &sys, const Polytope &R, const Interval &box,
                  const std::optional<Zonotope> &U, double dt) {
    // 1. the affine system and the powers of its matrix
    Linearized lin = sys.linearize_impl(box.center(), U, dt);
    TaylorLinSys taylor(lin.sys.A());
    // 2. the correction matrices of the state and the input, summed to floating point
    const std::optional<Interval> F = taylor.F(dt), G = taylor.G(dt);
    if (!F || !G) {
        CORA_FAIL(Error::not_converged,
                  "time_step is too large for the correction matrices of the linearized system");
    }
    // 3. the solution of the constant input and the propagation matrix
    const Tensor e_adt = taylor.e_adt(dt);
    const Tensor R_con = aux_constant(taylor, lin.u_const, dt);
    // 4. the polytope at the end of the step
    Polytope tp = R.minus(lin.x_star).linear_map(e_adt).plus(R_con);
    // 5. the curvature of the box and the input
    const Interval box_rel = box.minus(lin.x_star);
    const Zonotope u_point(lin.u_const, lin.u_const.zeros_like({0, lin.u_const.shape()[0]}));
    Zonotope C = Zonotope(box_rel).linear_map(*F).plus(u_point.linear_map(*G));
    // 6. the box over the step: the hull of the box and its image enlarged by the curvature
    Interval window = box_rel.convex_hull(((e_adt * box_rel) + R_con) + C.interval());
    // 7. the solution
    return {std::move(lin), std::move(taylor), std::move(tp), std::move(C), std::move(window)};
}


// The error ---------------------------------------------------------------------------------------

/// The linearization error that holds over the step and the box it is taken over.
struct StepError {
    AbstractionError error;
    Interval box; ///< the window with the solution of the guess, relative to x*
};

/// The error guessed as 1.1 times that of the step before, solved over the step, checked over the
/// window, and enlarged until it holds.
StepError aux_error(const NonlinearSys &sys, Affine &affine, const Tensor &error,
                    const std::optional<Zonotope> &U, const alg::InnerMinkdiff &alg) {
    // 1. the options of the error of the linearization
    const alg::Linearization lin_alg{.time_step = alg.time_step,
                                     .tensor_order = alg.tensor_order,
                                     .error_order = alg.error_order,
                                     .intermediate_order = alg.intermediate_order};
    // 2. the centered input set
    const std::optional<Zonotope> U0 = priv_centered_inputs(error, sys.input_dim(), U);
    // 3. the guess is checked until its ratio to the error is at most 1
    Tensor bound = error;
    std::optional<StepError> out;
    double perf = std::numeric_limits<double>::infinity();
    while (perf > 1) {
        const Tensor applied = bound * 1.1;
        const Zonotope V(applied.zeros_like().squeeze(-1), applied.diag());
        const Interval box =
            affine.window + aux_time_varying(affine.taylor, V, alg.time_step).interval();
        out = StepError{priv_abstrerr_lin(sys, Zonotope(box), affine.lin, U0, lin_alg), box};
        perf = priv_ratio_max(out->error.bound, applied);
        bound = out->error.bound;
        priv_check_exploded(bound);
    }
    // 4. the error that holds
    return *out;
}


// The sets over the step --------------------------------------------------------------------------

/// The constrained zonotope over the step: the hull of the sets at its start and end without the
/// curvature C, each moved by 2 center(C); none if one is empty.
std::optional<ConZonotope> aux_over_step(const Polytope &R, const Polytope &R_tp,
                                         const Affine &affine, const Zonotope &R_error,
                                         const Interval &R_max) {
    // 1. the ends of the set over the step
    const Tensor shift = affine.curvature.center() * 2.0;
    const Polytope start = aux_mink_diff(aux_mink_diff(R, affine.curvature).plus(shift), R_error);
    const Polytope end = aux_mink_diff(R_tp, affine.curvature).plus(shift);
    // 2. their constrained zonotopes, any box around the sets suffices for the conversion
    const ConZonotope start_cz(start, "exact:supportFunc", R_max);
    const ConZonotope end_cz(end, "exact:supportFunc", R_max);
    // 3. an empty end leaves no set over the step
    if (start_cz.representsa("emptySet") || end_cz.representsa("emptySet")) {
        return std::nullopt;
    }
    // 4. the hull
    return start_cz.convex_hull(end_cz, "exact:Raghuraman");
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<InnerStep> priv_lin_reach_inner(const NonlinearSys &sys, const Polytope &R,
                                              const Tensor &error, const std::optional<Zonotope> &U,
                                              const alg::InnerMinkdiff &alg) {
    // 1. the box around the start set
    const Interval box = R.interval();
    // 2. an empty box ends the run
    if (box.is_empty()) {
        return std::nullopt;
    }
    // 3. the affine system and its solution from R over the step
    Affine affine = aux_affine(sys, R, box, U, alg.time_step);
    // 4. the error that holds over the step
    const StepError err = aux_error(sys, affine, error, U, alg);
    // 5. the solution of the error
    const Zonotope R_error = aux_time_varying(affine.taylor, err.error.set, alg.time_step);
    // 6. the set at the end of the step: the Minkowski difference
    const Polytope R_tp = aux_mink_diff(affine.time_point.plus(affine.lin.x_star), R_error);
    // 7. the set over the step, in a box around the window
    const std::optional<ConZonotope> R_ti =
        aux_over_step(R, R_tp, affine, R_error, err.box + affine.lin.x_star);
    // 8. the step
    return InnerStep{R_tp, R_ti, err.error.bound};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
