// priv_lin_reach_adaptive_pass - one linearization of the adaptive algorithm at a fixed step size
//
// The system is linearized at x* (the center of R moved half a step along the flow) and at the
// center of U. The step of the window is one linear step with the error as input (the closed
// form, or with alg.linear_step = coralean priv_float_one_step): from the admissible error (a box,
// 0 at first) the set Rmax of the window is reached, the error over it is computed
// (priv_abstr_err_adaptive) and, if it exceeds the admissible one, enlarged by 1.1 and the step
// repeated; it ends when the error is admissible, or gives up when the ratio to the admissible one
// does not fall after three passes. Then the sets are those with the error in the input, and the
// radius of its solution (priv_error_radius_float) is what the tuning reads.
//
// Syntax:
//           auto P = priv_lin_reach_adaptive_pass(sys, kappa, U, alg, time_step, R, error_adm);
//
// Inputs:
//           sys - the system
//           kappa - the tensor order, 2 or 3
//           U - the input set (none: no input)
//           alg - the options of "lin-adaptive"
//           dt - the step size
//           R - the set at the start of the step
//           error_adm - the admissible error, per state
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

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_step.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_closed_form_step.h"
#include "dynamics/linear_sys/private/priv_float_step.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"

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

/// One step of x' = A (x - x*) + v, v in V, from R: the linear system's step from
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


/// The linear step of the pass: the step of the linear system by CORA's block step, its closed
/// form, or reachFloatInput; the matrices once.
class PassStep {
  public:
    PassStep(const AdaptiveLinearization &L, const Zonotope &R, double dt,
             const alg::LinearizationAdaptive &alg)
        : lin_(L.J.x), taylor_(L.J.x), xs_t_(L.xs_t), R_(R), dt_(dt), alg_(alg),
          closed_form_(alg.linear_step == alg::LinearStep::closed_form),
          lean_(alg.linear_step == alg::LinearStep::coralean) {
        if (lean_) {
            float_stepper_.emplace(L.J.x, dt, alg.taylor_terms);
        }
        if (closed_form_) {
            closed_stepper_.emplace(L.J.x, dt, std::max(2, alg.taylor_terms)); // at least order 2
        }
    }

    /// Whether the Taylor order of the chosen step is admissible.
    bool admissible() const {
        return !((lean_ && !float_stepper_->admissible()) ||
                 (closed_form_ && !closed_stepper_->admissible()));
    }

    /// The window and the set at the end of the step for the input set V; none if it fails.
    std::optional<std::pair<Zonotope, Zonotope>> operator()(const Zonotope &V) const {
        // the closed form of the step
        if (closed_form_) {
            // the constant input is the center of V, the time-varying one V without it
            const Tensor x = xs_t_.squeeze(-1);
            const ClosedFormStep S =
                closed_stepper_->step(R_ - x, V - V.center(), V.center().expand_dims(-1));
            return std::make_pair(S.time_interval + x, S.time_point + x);
        }
        // the block step of the linear system
        if (!lean_) {
            return aux_linear_step(lin_, taylor_, alg_.taylor_terms, xs_t_, V, R_, dt_);
        }
        // reachFloatInput
        const FloatStep S = float_stepper_->step(xs_t_, V, R_, alg_.zonotope_order);
        return std::make_pair(S.first, S.second);
    }

  private:
    LinearSys lin_;
    mutable TaylorLinSys taylor_;
    Tensor xs_t_;
    Zonotope R_;
    double dt_;
    alg::LinearizationAdaptive alg_;
    bool closed_form_, lean_;
    std::optional<FloatStepper> float_stepper_;
    std::optional<ClosedFormStepper> closed_stepper_;
};

/// What the error loop found: the window and the error set of its last pass, the error that
/// holds; none of them if the linear step failed or the loop gave up.
struct ErrorFound {
    std::optional<Zonotope> Rmax, Verror;
    std::optional<Vec> error;
};

/// The error loop: the window with the admissible error as input, the error over it.
ErrorFound aux_error_loop(const NonlinearSys &sys, int kappa, const std::optional<Zonotope> &U,
                          const alg::LinearizationAdaptive &alg, const AdaptiveLinearization &L,
                          const Tensor &like, const PassStep &step, const Vec &error_adm) {
    // the result and whether a linear step failed
    ErrorFound out;
    bool failed = false;
    const std::optional<Vec> found =
        priv_error_loop_adaptive(error_adm, alg.fuel, [&](const Vec &adm) {
            // the box [-adm, adm] as the error input of the window
            Box ebox{Vec(adm.size()), adm};
            for (std::size_t i = 0; i < adm.size(); ++i) {
                ebox.lo[i] = -adm[i];
            }
            const auto window = step(L.Vbase + priv_box_zonotope(like, ebox));
            if (!window) {
                failed = true;
                return Vec(adm.size(), 0.0);
            }
            out.Rmax = window->first;
            priv_check_window(sys, like, *out.Rmax, U, L.xs);
            out.Verror =
                priv_abstr_err_adaptive(sys, kappa, L.J.x, L.J.u, L.xs, *out.Rmax, U, alg.zeta_z);
            return priv_norm_mag(priv_zonotope_box(*out.Verror));
        });
    // the error that holds, if no step failed
    if (!failed) {
        out.error = found;
    }
    return out;
}

/// Whether the radius of the solution of the error is 0, per state.
std::vector<char> aux_zero_error(const Vec &error_radius, int64_t n) {
    std::vector<char> gzero(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < gzero.size(); ++i) {
        gzero[i] = error_radius[i] <= 0;
    }
    return gzero;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The pass ----------------------------------------------------------------------------------------

std::optional<AdaptivePass> priv_lin_reach_adaptive_pass(const NonlinearSys &sys, int kappa,
                                                         const std::optional<Zonotope> &U,
                                                         const alg::LinearizationAdaptive &alg,
                                                         double dt, const Zonotope &R,
                                                         const Vec &error_adm) {
    // 1. the linearization at x* and at the center of U
    const Tensor &like = R.center().expand_dims(-1);
    const AdaptiveLinearization L = priv_linearize_adaptive(sys, U, like, dt);
    // 2. the linear step: CORA's (default), its closed form or reachFloatInput
    const PassStep step(L, R, dt, alg);
    // 3. no admissible Taylor order: no pass
    if (!step.admissible()) {
        return std::nullopt;
    }
    // 4. the error loop: the window with the admissible error as input, the error over it
    const ErrorFound loop = aux_error_loop(sys, kappa, U, alg, L, like, step, error_adm);
    // 5. the sets with the error in the input; none if the linear step failed or the loop gave up
    const auto S =
        loop.error ? step(L.Vbase + *loop.Verror) : std::optional<std::pair<Zonotope, Zonotope>>();
    // 6. no sets: no pass
    if (!S) {
        return std::nullopt;
    }
    // 7. the sets, the window, the error, and the radius of the solution of the error
    return AdaptivePass{S->first,
                        S->second,
                        L.J.x,
                        L.xs,
                        *loop.Rmax,
                        *loop.error,
                        priv_error_radius_float(L.J.x, dt, alg.taylor_terms, *loop.Verror),
                        aux_zero_error(priv_row_sums(*loop.Verror), sys.dim())};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
