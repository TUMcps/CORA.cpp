// priv_lin_reach_poly_adaptive_pass - one linearization of poly-adaptive at a fixed step size
//
// Linearizes at x* = c + dt/2 f(c, u*), c the center of the start set R, and solves the affine
// system from Rdelta = R - x* in a polynomial zonotope. The error loop guesses the admissible
// error, takes the window over the step with the guess as an input (RallError), the differences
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
//           R - the start set
//           error_adm - the admissible error (n)
//           dt - the step size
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

#include "cont_dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "cont_dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "cora/cont_dynamics/algorithms/polynomialization_adaptive.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>


using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::optional<PolyAdaptivePass>
priv_lin_reach_poly_adaptive_pass(const NonlinearSys &sys, const std::optional<Zonotope> &U,
                                  const alg::PolynomializationAdaptive &alg, double dt,
                                  const PolyZonotope &R, const Vec &error_adm) {
    // a step of positive width, linearized at the center of the start set
    if (!(dt > 0)) {
        return std::nullopt;
    }
    const Tensor like = R.center().expand_dims(-1);
    const int64_t n = sys.dim();
    const AdaptiveLinearization L = priv_linearize_adaptive(sys, U, like, dt);
    const Vec &xs = L.xs;
    const Tensor &xs_t = L.xs_t;
    const Jacobians &J = L.J;
    const Zonotope &Vbase = L.Vbase;
    const std::optional<PolySeries> series = PolySeries::make(J.x, dt, alg.taylor_terms);
    if (!series) {
        return std::nullopt;
    }


    // The static error ----------------------------------------------------------------------------

    // the start set relative to x*, and the static error over it
    const PolyZonotope Rdelta = R.plus(xs_t.squeeze(-1) * -1.0);
    const PolyStatic S = priv_precomp_stat_error_adaptive(sys, xs, U, alg.zeta_z, Rdelta);
    const Zonotope Vsz = S.Vstat.zonotope();


    // The error loop ------------------------------------------------------------------------------

    // the error loop: the window with the admissible error as input, the error over its region
    std::optional<Zonotope> Verror;
    const std::optional<Vec> found =
        priv_error_loop_adaptive(error_adm, alg.fuel, [&](const Vec &adm) {
            Box ebox{Vec(adm.size()), adm};
            for (std::size_t i = 0; i < adm.size(); ++i) {
                ebox.lo[i] = -adm[i];
            }
            const auto window = priv_poly_window(*series, Vbase + priv_box_zonotope(like, ebox),
                                                 Rdelta, alg.zeta_z);
            const Zonotope Rmax = (Rdelta.zonotope() + window.second.zonotope()) + xs_t.squeeze(-1);
            Verror =
                priv_abstr_err_poly_adaptive(sys, xs, Rmax, S.Zdelta, window.second, U, alg.zeta_z);
            return priv_norm_mag(priv_zonotope_box(*Verror + Vsz));
        });
    if (!found) {
        return std::nullopt;
    }
    const Vec &true_error = *found;

    // the sets: the dynamic and the static error in the window, the dynamic error in the end set
    const Zonotope Vdyn = *Verror;
    const PolyZonotope Rti =
        priv_poly_window(*series, (Vbase + Vdyn) + Vsz, Rdelta, alg.zeta_z).first;
    const PolyZonotope Rtp = priv_poly_point(*series, Vbase + Vdyn, Rdelta, S.Vstat, alg.zeta_z);

    // the radius of the error solutions, at the unraised order of CORALean's errorSolution
    const std::optional<PolySeries> errser = PolySeries::make(J.x, dt, alg.taylor_terms, false);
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
    const Vec error_radius = priv_row_sums(Vdyn);
    std::vector<char> gzero(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < gzero.size(); ++i) {
        gzero[i] = error_radius[i] <= 0;
    }
    return PolyAdaptivePass{Rti.plus(xs_t.squeeze(-1)),
                            Rtp.plus(xs_t.squeeze(-1)),
                            J.x,
                            xs,
                            true_error,
                            abstrerr,
                            gzero};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
