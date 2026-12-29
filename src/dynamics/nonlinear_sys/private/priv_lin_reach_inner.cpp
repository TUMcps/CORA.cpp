// priv_lin_reach_inner - one step of the inner approximation of a nonlinear system
//
// The step linearizes at the center of the box around R, moved half a step along the flow, and
// solves the affine system over it; the set at the end is the Minkowski difference of that solution
// and the solution of the linearization error. At tensor order 2 (priv_inner_parts) the error is
// all that a run adds to e^{A dt} (x(0) - x*), taken over a set that holds every run of the step,
// and the difference is computed with directed rounding (priv_inner_cut): while linear programs
// are checked, which proves the boxes of the polytopes, every state is reached. At tensor order 3
// the error is guessed as 1.1 times that of the step before, solved by the series of the
// time-varying input, and enlarged until the remainder over the window fits.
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
//           s - the polytope at the end and the error bound; none if the box around R is empty
//
// See also: priv_lin_reach, priv_abstrerr_lin, Polytope::mink_diff
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Inner approximations of reachable sets for
//        nonlinear systems using the Minkowski difference", IEEE Control Systems Letters, 2024.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   23-December-2026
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
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/nonlinear_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_inner.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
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
/// where that is accurate (closed_integral), else the series summed until its terms are below the
/// machine epsilon.
Tensor aux_constant(TaylorLinSys &taylor, const Tensor &u, double dt) {
    const Tensor col = u.expand_dims(-1);
    if (const std::optional<Tensor> M = taylor.closed_integral(dt)) {
        return M->matmul(col).squeeze(-1);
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
    return {std::move(lin), std::move(taylor), std::move(tp), std::move(window)};
}


// The error ---------------------------------------------------------------------------------------

/// The error guessed as 1.1 times that of the step before, solved over the step, checked over the
/// window, and enlarged until it holds.
AbstractionError aux_error(const NonlinearSys &sys, Affine &affine, const Tensor &error,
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
    std::optional<AbstractionError> out;
    double perf = std::numeric_limits<double>::infinity();
    while (perf > 1) {
        const Tensor applied = bound * 1.1;
        const Zonotope V(applied.zeros_like().squeeze(-1), applied.diag());
        const Interval box =
            affine.window + aux_time_varying(affine.taylor, V, alg.time_step).interval();
        out = priv_abstrerr_lin(sys, Zonotope(box), affine.lin, U0, lin_alg);
        perf = priv_ratio_max(out->bound, applied);
        bound = out->bound;
        priv_check_exploded(bound);
    }
    // 4. the error that holds
    return *out;
}


// The proven step ---------------------------------------------------------------------------------

/// The rows A x <= b of a polytope, an equality as two of them, on the host.
std::pair<Vec, Vec> aux_rows(const Polytope &R) {
    const Polytope::Constraints H = R.constraints();
    Vec C = H.A.data(), d = H.b.data();
    const Vec Ce = H.Ae.data(), de = H.be.data();
    for (const double sign : {1.0, -1.0}) {
        for (const double v : Ce) {
            C.push_back(sign * v);
        }
        for (const double v : de) {
            d.push_back(sign * v);
        }
    }
    return {C, d};
}

/// The polytope with the normals N, row by row, and the offsets d, on the tensors of `like`.
Polytope aux_polytope(const Vec &N, const Vec &d, const Tensor &like) {
    const int64_t k = int64_t(d.size());
    return Polytope(Tensor::like(like, N, {k, int64_t(N.size()) / k}), Tensor::like(like, d, {k}));
}

/// The input a run holds: the center of U, 0 without a set, none for a system without inputs.
std::optional<Tensor> aux_constant_input(const NonlinearSys &sys, const std::optional<Zonotope> &U,
                                         const Tensor &like) {
    if (sys.input_dim() == 0) {
        return std::nullopt;
    }
    return U ? U->center() : like.zeros_like({sys.input_dim()});
}

/// The box wider by 2^-40 of its numbers, so that its proof needs no certificate exact to the last
/// bit.
Interval aux_widened(const Interval &I) {
    const Tensor w = (I.inf().abs() + I.sup().abs()) * 0x1p-40;
    return {I.inf() - w, I.sup() + w};
}

/// Sets the offsets of the cut over the box of its polytope, and returns that box. Raises if the
/// exponential has no enclosure or its inverse is not near enough.
Interval aux_corrected(const InnerCutData &data, std::optional<InnerCut> &cut) {
    if (cut) {
        const Interval tight = aux_polytope(cut->normal, cut->offset0, data.A).interval();
        if (tight.is_empty()) {
            cut->offset = cut->offset0;
            return tight;
        }
        const Interval Y = aux_widened(tight);
        if (priv_inner_correct(data, {Y.inf().data(), Y.sup().data()}, *cut)) {
            return Y;
        }
    }
    CORA_FAIL(Error::not_converged,
              "time_step is too large for the exponential of the linearized system");
}

/// The step at tensor order 3: the solution of the affine system from R, minus that of the error.
InnerStep aux_affine_step(const NonlinearSys &sys, const Polytope &R, const Interval &box,
                          const Tensor &error, const std::optional<Zonotope> &U,
                          const alg::InnerMinkdiff &alg) {
    Affine affine = aux_affine(sys, R, box, U, alg.time_step);
    const AbstractionError err = aux_error(sys, affine, error, U, alg);
    const Zonotope R_error = aux_time_varying(affine.taylor, err.set, alg.time_step);
    return {aux_mink_diff(affine.time_point.plus(affine.lin.x_star), R_error), err.bound};
}

} // namespace


// ===========================================  MAIN  =========================================== //

InnerParts priv_inner_parts(const NonlinearSys &sys, const Polytope &R, const Interval &tight,
                            const Tensor &error, const std::optional<Zonotope> &U, double dt) {
    // 1. the constant input, and what a run adds to the linear image
    const Interval box = aux_widened(tight);
    const std::optional<Tensor> u = aux_constant_input(sys, U, error);
    const InnerError e = priv_inner_error(sys, box, error, u, dt);
    // 2. the image of R less that
    const auto rows = aux_rows(R);
    InnerCutData data{e.A,
                      (e.A * dt).expm(),
                      (e.A * -dt).expm(),
                      dt,
                      rows.first,
                      rows.second,
                      {box.inf().data(), box.sup().data()},
                      e.xs,
                      e.error};
    std::optional<InnerCut> cut = priv_inner_cut(data);
    // 3. less the rounding of its normals, over its box; an empty polytope stays as it is
    const Interval Y = aux_corrected(data, cut);
    return {std::move(data), std::move(*cut), Y, e.bound};
}

std::optional<InnerStep> priv_lin_reach_inner(const NonlinearSys &sys, const Polytope &R,
                                              const Tensor &error, const std::optional<Zonotope> &U,
                                              const alg::InnerMinkdiff &alg) {
    // 1. the box around the start set, proven while linear programs are checked
    const Interval box = R.interval();
    // 2. an empty box ends the run
    if (box.is_empty()) {
        return std::nullopt;
    }
    // 3. at tensor order 2 the proven step
    if (alg.tensor_order == 2) {
        const InnerParts p = priv_inner_parts(sys, R, box, error, U, alg.time_step);
        return InnerStep{aux_polytope(p.cut.normal, p.cut.offset, error), p.bound};
    }
    // 4. at order 3 the Minkowski difference of the affine solution and that of the error
    return aux_affine_step(sys, R, box, error, U, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
