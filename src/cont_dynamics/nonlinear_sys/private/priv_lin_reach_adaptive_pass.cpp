// priv_lin_reach_adaptive_pass - one linearization of the adaptive algorithm at a fixed step size
//
// The system is linearized at x* (the center of R moved half a step along the flow) and at the
// center of U. The step of the window is one linear step with the error as input (CORA's, or with
// alg.linear_step = coralean CORALean's, priv_float_one_step): from the admissible error (a box, 0
// at first) the set Rmax of the window is reached, the error over it is computed
// (priv_abstr_err_adaptive) and, if it exceeds the admissible one, enlarged by 1.1 and the step
// repeated; it ends when the error is admissible, or gives up when the ratio to the admissible one
// does not fall after three passes. Then the sets are those with the error in the input, and the
// radius of its solution (priv_error_radius_float) is what the tuning reads (CORALean's
// linReachAdaptivePassFloat).
//
// Syntax:
//           auto P = priv_lin_reach_adaptive_pass(sys, kappa, U, alg, time_step, R, error_adm);
//
// Inputs:
//           see the declarations in priv_adaptive.h
//
// Outputs:
//           P - the sets and what the tuning reads of them; none if the loop gives up
//
// See also: priv_abstrerr_adaptive.cpp, priv_float_step.h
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
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/linReach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_block.h"
#include "cont_dynamics/linear_sys/private/priv_closed_form_step.h"
#include "cont_dynamics/linear_sys/private/priv_float_step.h"
#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cont_dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "cora/cont_dynamics/algorithms/linear_step.h"
#include "cora/cont_dynamics/algorithms/linearization_adaptive.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The linear step ---------------------------------------------------------------------------------

/// One step of x' = A (x - x*) + v, v in V, from R (oneStepFloat): the linear system's step from
/// R - x*, shifted back; the Taylor order is raised until it is admissible.
std::optional<std::pair<Zonotope, Zonotope>> aux_linear_step(const LinearSys &lin,
                                                             TaylorLinSys &taylor, int taylor_terms,
                                                             const Tensor &xs, const Zonotope &V,
                                                             const Zonotope &R, double dt) {
    // eta + 2 >= 2 ||A dt||, from the larger of eta and 2
    const double norm = lin.A().abs_sum().max().item() * dt;
    int eta = std::max(taylor_terms, 2);
    while (double(eta + 2) < 2 * norm && eta < 4096) {
        ++eta;
    }
    if (!(double(eta + 2) >= 2 * norm)) {
        return std::nullopt;
    }
    // the constant input is the center of V, the time-varying one V without it
    const Tensor &v = V.center();
    const int64_t n = lin.dim();
    const Zonotope point = Zonotope(v, v.zeros_like({0, n}));
    const Tensor x = xs.squeeze(-1);
    const BlockStep s = priv_one_step(lin, taylor, priv_one_block(n), R - x, V - v, point, dt, eta);
    return std::make_pair(s.time_interval[0] + x, s.time_point[0] + x);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The pass ----------------------------------------------------------------------------------------

std::optional<AdaptivePass> priv_lin_reach_adaptive_pass(const NonlinearSys &sys, int kappa,
                                                         const std::optional<Zonotope> &U,
                                                         const alg::LinearizationAdaptive &alg,
                                                         double dt, const Zonotope &R,
                                                         const Vec &error_adm) {
    const Tensor &like = R.center().expand_dims(-1);
    const int64_t n = sys.dim();
    const AdaptiveLinearization L = priv_linearize_adaptive(sys, U, like, dt);
    const Vec &xs = L.xs;
    const Tensor &xs_t = L.xs_t;
    const Jacobians &J = L.J;
    const Zonotope &Vbase = L.Vbase;
    const LinearSys lin(J.x);
    // the linear step: CORA's (default), its closed form or CORALean's reachFloatInput
    const bool closed_form = alg.linear_step == alg::LinearStep::closed_form;
    const bool lean = alg.linear_step == alg::LinearStep::coralean;
    TaylorLinSys taylor(J.x);
    std::optional<FloatStepper> float_stepper;
    std::optional<ClosedFormStepper> closed_stepper;
    if (lean) {
        float_stepper.emplace(J.x, dt, alg.taylor_terms);
    }
    if (closed_form) {
        closed_stepper.emplace(J.x, dt, std::max(2, alg.taylor_terms)); // at least order 2
    }
    if ((lean && !float_stepper->admissible()) || (closed_form && !closed_stepper->admissible())) {
        return std::nullopt;
    }
    const auto step = [&](const Zonotope &V) -> std::optional<std::pair<Zonotope, Zonotope>> {
        if (closed_form) {
            // the constant input is the center of V, the time-varying one V without it
            const Tensor x = xs_t.squeeze(-1);
            const ClosedFormStep S =
                closed_stepper->step(R - x, V - V.center(), V.center().expand_dims(-1));
            return std::make_pair(S.time_interval + x, S.time_point + x);
        }
        if (!lean) {
            return aux_linear_step(lin, taylor, alg.taylor_terms, xs_t, V, R, dt);
        }
        const FloatStep S = float_stepper->step(xs_t, V, R, alg.zonotope_order);
        return std::make_pair(S.first, S.second);
    };

    // the error loop: the window with the admissible error as input, the error over it
    std::optional<Zonotope> Rmax, Verror;
    bool failed = false;
    const std::optional<Vec> found =
        priv_error_loop_adaptive(error_adm, alg.fuel, [&](const Vec &adm) {
            Box ebox{Vec(adm.size()), adm};
            for (std::size_t i = 0; i < adm.size(); ++i) {
                ebox.lo[i] = -adm[i];
            }
            const auto window = step(Vbase + priv_box_zonotope(like, ebox));
            if (!window) {
                failed = true;
                return Vec(adm.size(), 0.0);
            }
            Rmax = window->first;
            Verror = priv_abstr_err_adaptive(sys, kappa, J.x, J.u, xs, *Rmax, U, alg.zeta_z);
            return priv_norm_mag(priv_zonotope_box(*Verror));
        });
    if (failed || !found) {
        return std::nullopt;
    }
    const Vec &true_error = *found;

    // the sets with the error in the input, and the radius of the solution of the error
    const auto S = step(Vbase + *Verror);
    if (!S) {
        return std::nullopt;
    }

    const Vec error_radius = priv_row_sums(*Verror);
    std::vector<char> gzero(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < gzero.size(); ++i) {
        gzero[i] = error_radius[i] <= 0;
    }
    return AdaptivePass{S->first,
                        S->second,
                        J.x,
                        xs,
                        *Rmax,
                        true_error,
                        priv_error_radius_float(J.x, dt, alg.taylor_terms, *Verror),
                        gzero};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
