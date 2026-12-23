// priv_lin_reach_poly_adaptive_pass - one linearization of poly-adaptive at a fixed step size
//
// Linearizes at x* = c + dt/2 f(c, u*), c the center of the start set R, and solves the affine
// system from Rdelta = R - x* in a polynomial zonotope. The error loop guesses the admissible
// error, takes the window over the step with the guess as an input, the differences
// Rdiff of that window and the region Rmax they span, and computes the dynamic error VerrorDyn over
// Rmax (priv_abstr_err_poly_adaptive); the true error is the largest magnitude of VerrorDyn and the
// static error together. It stops where that is within the guess, and else enlarges the guess by
// 1.1 times the true error, giving up if the ratio does not shrink after two rounds. The sets then
// have the dynamic error as an input of the window (Rti with the static error in it, Rtp with its
// dependent part through exact_plus), and the tuning reads the radius of the solutions of the
// errors.
//
// Syntax:
//           auto P = priv_lin_reach_poly_adaptive_pass(sys, U, alg, dt, R, error_adm);
//
// Inputs:
//           sys - the system
//           U - the input set (none: no input)
//           alg - the options of "poly-adaptive"
//           dt - the step size
//           R - the start set
//           error_adm - the admissible error (n)
//
// Outputs:
//           P - the sets and the true error, none if the loop or a linear step fails
//
// See also: priv_lin_reach_adaptive_pass.cpp, priv_poly_window.cpp
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Reachability analysis of nonlinear systems with
//        uncertain parameters using conservative linearization", CDC 2008.
//    [2] M. Althoff. "Reachability analysis of nonlinear systems using conservative
//        polynomialization and non-convex sets", HSCC 2013.
//    [3] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [4] M. Wetzlinger et al. "Adaptive reachability algorithms for nonlinear systems using
//        abstraction error analysis", Nonlinear Analysis: Hybrid Systems, 2022.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       12-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/linReach_adaptive.m
// CORALean: ContDynamics/NonlinearSys/Operations/LinReachPolyAdaptivePassFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/algorithms/polynomialization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"
#include "dynamics/nonlinear_sys/private/priv_poly_adaptive.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>


using namespace cora::sets;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The error loop ----------------------------------------------------------------------------------

/// What the error loop found: the dynamic error of its last pass and the true error that holds.
struct PolyErrorFound {
    std::optional<Zonotope> Verror;
    std::optional<Vec> error;
};

/// The error loop: the window with the admissible error as input, the error over its region.
PolyErrorFound aux_poly_error_loop(const NonlinearSys &sys, const std::optional<Zonotope> &U,
                                   const alg::PolynomializationAdaptive &alg,
                                   const AdaptiveLinearization &L, const Tensor &like,
                                   const PolySeries &series, const PolyStart &start,
                                   const PolyStatic &S, const Zonotope &Vsz, const Vec &error_adm) {
    PolyErrorFound out;
    // the start set as a zonotope, the same in every pass of the loop
    const Zonotope Zstart = start.X0.zonotope();
    out.error = priv_error_loop_adaptive(error_adm, alg.fuel, [&](const Vec &adm) {
        Box ebox{Vec(adm.size()), adm};
        for (std::size_t i = 0; i < adm.size(); ++i) {
            ebox.lo[i] = -adm[i];
        }
        const PolyZonotope Rdiff = priv_poly_differences(
            series, L.Vbase + priv_box_zonotope(like, ebox), start, alg.zeta_z);
        const Zonotope Rmax = (Zstart + Rdiff.zonotope()) + L.xs_t.squeeze(-1);
        priv_check_window(sys, like, Rmax, U, L.xs);
        out.Verror = priv_abstr_err_poly_adaptive(sys, L.xs, Rmax, S.Zdelta, Rdiff, U, alg.zeta_z);
        return priv_norm_mag(priv_zonotope_box(*out.Verror + Vsz));
    });
    return out;
}


// What the tuning reads ---------------------------------------------------------------------------

/// The radius of the error solutions of the dynamic and the static error, per row, at the unraised
/// order.
Vec aux_error_solutions(const AdaptiveLinearization &L, double dt,
                        const alg::PolynomializationAdaptive &alg, const Zonotope &Vdyn,
                        const PolyStatic &S, int64_t n) {
    const std::optional<PolySeries> errser = PolySeries::make(L.J.x, dt, alg.taylor_terms, false);
    const Zonotope Rdyn = errser->input_solution(Vdyn);
    const PolyZonotope Rstat = priv_poly_interval_map(errser->integral(), S.Vstat);
    // one generator per row, (q, n)
    const Tensor GI = Tensor::concat({Rdyn.generators(), Rstat.independent_generators()}, -2);
    const int64_t q = GI.shape()[0];
    const Vec gi = GI.data();
    Vec abstrerr(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        Vec row(static_cast<std::size_t>(q));
        for (int64_t j = 0; j < q; ++j) {
            row[std::size_t(j)] = std::abs(gi[std::size_t(j * n + i)]);
        }
        abstrerr[std::size_t(i)] = priv_sum_up(row);
    }
    return abstrerr;
}

/// Whether the radius of the dynamic error is 0, per state.
std::vector<char> aux_zero_error(const Zonotope &Vdyn, int64_t n) {
    const Vec error_radius = priv_row_sums(Vdyn);
    std::vector<char> gzero(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < gzero.size(); ++i) {
        gzero[i] = error_radius[i] <= 0;
    }
    return gzero;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// NOLINT(length): the pass, one call per step
std::optional<PolyAdaptivePass>
priv_lin_reach_poly_adaptive_pass(const NonlinearSys &sys, const std::optional<Zonotope> &U,
                                  const alg::PolynomializationAdaptive &alg, double dt,
                                  const PolyZonotope &R, const Vec &error_adm) {
    // 1. a step of positive width
    if (!(dt > 0)) {
        return std::nullopt;
    }
    // 2. linearized at the center of the start set
    const Tensor like = R.center().expand_dims(-1);
    const AdaptiveLinearization L = priv_linearize_adaptive(sys, U, like, dt);
    // 3. the series of the linear step
    const std::optional<PolySeries> series = PolySeries::make(L.J.x, dt, alg.taylor_terms);
    // 4. none if no order is admissible
    if (!series) {
        return std::nullopt;
    }
    // 5. the start set relative to x*, and the static error over it
    const PolyZonotope Rdelta = R.plus(L.xs_t.squeeze(-1) * -1.0);
    const PolyStatic S = priv_precomp_stat_error_adaptive(sys, L.xs, U, alg.zeta_z, Rdelta);
    // 6. the error loop: the window with the admissible error as input, the error over its region
    const Zonotope Vsz = S.Vstat.zonotope();
    const PolyStart start = priv_poly_start(*series, Rdelta, alg.zeta_z);
    const PolyErrorFound loop =
        aux_poly_error_loop(sys, U, alg, L, like, *series, start, S, Vsz, error_adm);
    // 7. the loop gave up: no pass
    if (!loop.error) {
        return std::nullopt;
    }
    // 8. the sets: the dynamic and the static error in the window, the dynamic error in the end set
    const Zonotope Vdyn = *loop.Verror;
    const PolyZonotope Rti = priv_poly_window(*series, (L.Vbase + Vdyn) + Vsz, start, alg.zeta_z);
    const PolyZonotope Rtp = priv_poly_point(*series, L.Vbase + Vdyn, start, S.Vstat, alg.zeta_z);
    // 9. the sets in the coordinates of the state, with the error and the radius of its solutions
    return PolyAdaptivePass{Rti.plus(L.xs_t.squeeze(-1)),
                            Rtp.plus(L.xs_t.squeeze(-1)),
                            L.J.x,
                            L.xs,
                            *loop.error,
                            aux_error_solutions(L, dt, alg, Vdyn, S, sys.dim()),
                            aux_zero_error(Vdyn, sys.dim())};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
