// reach - the reachable outputs of a nonlinear ARX model, as CORA's nonlinearARX.reach
//
// The model runs as the NonlinearSysDT whose state is [window of the p past outputs; u(k-p..k-1)]
// and whose input is u(k): every input set enters once, at its own step, so the windows keep the
// dependence on the inputs they share. Each step is NonlinearSysDT::post (linearized at the center
// of the set, the Lagrange remainder of that expansion added), and the output set is the last
// block of the window. CORA instead linearizes along the nominal run (computeGO) and adds the
// remainder of a linearization at the center of the stacked previous output sets, or runs
// polynomial zonotopes ("exactAddition"); docs/cora-differences.md.
//
// Syntax:
//           R = sys.reach({.initial_set = Y0, .input_set = U, .t_final = 1}, alg);
//
// Inputs:
//           problem - the window Y0 (p q), U, u_nom ((m) or (K, m)), t_final
//           alg - the options of NonlinearSysDT::post
//
// Outputs:
//           R - the output sets of the time points 0, dt, .., t_final (R.outputs)
//
// See also: compute_go, simulate

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/global/error.h"

#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries a..b of the vectors of a zonotope.
Zonotope aux_block(const Zonotope &Z, int64_t a, int64_t b) {
    return Zonotope(Z.center().slice(0, a, b), Z.generators().slice(1, a, b));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> NonlinearARX::reach(const ReachProblem<> &problem,
                               const alg::DiscreteLinearization &alg) const {
    detail::Entry entry;
    if (entry.check()) reject_unused("reach", problem, Uses::input);
    const int64_t p = p_, q = output_dim(), m = m_, n = p * q;
    CORA_CHECK(problem.initial_set && problem.initial_set->dim() == n, Error::dimension_mismatch,
               [&] {
                   return "reach: the initial set is the window of the first p outputs (" +
                          std::to_string(n) + ")";
               });
    // the sets, the options, the horizon and the nominal input
    CORA_CHECK(!problem.input_set || (m > 0 && problem.input_set->dim() == m),
               Error::dimension_mismatch,
               [] { return std::string("reach: U must have the input dimension"); });
    CORA_CHECK(!problem.disturbance_set && !problem.noise_set, Error::not_supported,
               [] { return std::string("reach: no disturbance or noise sets for nonlinearARX"); });
    if (entry.check()) alg.validate();
    const int64_t K = priv_steps(time_step_, problem.t_final, "reach") + 1;
    CORA_CHECK(K >= p, Error::wrong_value,
               [] { return std::string("reach: the horizon must hold the given outputs"); });
    CORA_CHECK(!problem.input || (m > 0 && problem.input->shape().back() == m &&
                                  (problem.input->ndim() == 1 || problem.input->shape()[0] >= K)),
               Error::dimension_mismatch,
               [] { return std::string("reach: input must be (m) or one row per time point"); });
    const Zonotope &Y0 = *problem.initial_set;
    const Tensor like = Y0.center();
    // the input set of time point k: u_nom(k) + U, a point without U
    const auto input_at = [&](int64_t k) {
        Tensor u = problem.input ? *problem.input : like.zeros_like(Shape{m});
        if (u.ndim() == 2) u = u.slice(0, k, k + 1).squeeze(0);
        if (problem.input_set) return *problem.input_set + u;
        return Zonotope(u, like.zeros_like(Shape{0, m}));
    };
    // the state-space form [window; u(k-p..k-1)] with the input u(k)
    const InputDynamics f = fun_;
    const InputDynamics step = [f, n, q, m](const std::vector<Expr> &s,
                                            const std::vector<Expr> &u) {
        const std::vector<Expr> window(s.begin(), s.begin() + n);
        std::vector<Expr> inputs(s.begin() + n, s.end());
        inputs.insert(inputs.end(), u.begin(), u.end());
        const std::vector<Expr> y = f(window, inputs);
        std::vector<Expr> next(window.begin() + q, window.end());
        next.insert(next.end(), y.begin(), y.end());
        next.insert(next.end(), inputs.begin() + m, inputs.end());
        return next;
    };
    // its initial set holds the window and the inputs of the first p time points
    const NonlinearSysDT sys(step, n + p * m, m, time_step_);
    Zonotope R = Y0;
    for (int64_t j = 0; j < p && m > 0; ++j) R = R.cart_prod(input_at(j));
    // the given outputs, then one post per step
    ReachSet<> out;
    out.time_step = time_step_;
    for (int64_t k = 0; k < p; ++k) out.time_point.push_back(aux_block(Y0, k * q, (k + 1) * q));
    for (int64_t k = p; k < K; ++k) {
        R = sys.post(R, m > 0 ? std::optional<Zonotope>(input_at(k)) : std::nullopt, alg).first;
        out.time_point.push_back(aux_block(R, n - q, n));
    }
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
