// reach - the reachable outputs of a nonlinear ARX model
//
// The model runs as the NonlinearSysDT whose state is [window of the p past outputs; u(k-p..k-1)]
// and whose input is u(k): every input set enters once, at its own step, so the windows keep the
// dependence on the inputs they share. Each step is NonlinearSysDT::post (linearized at the center
// of the set, the Lagrange remainder of that expansion added), and the output set is the last block
// of the window. The first p time points are the given outputs; the result has the time points 0 to
// t_final / dt. The linearization along the nominal run is a difference to CORA, see
// docs/cora-differences.md.
//
// Raises Error::dimension_mismatch if the initial set is no window of p q entries, input_set has
// another dimension than m, or input has another shape; Error::not_supported if the problem sets a
// disturbance or noise set or another field the model does not use; Error::wrong_value if t_final
// is not a multiple of the sampling time or the horizon holds fewer than p outputs.
//
// Syntax:
//           R = sys.reach(problem, alg);
//           R = sys.reach(problem, custom);
//
// Inputs:
//           sys - a nonlinear ARX model of order p with q outputs and m inputs
//           problem - the reach problem: initial_set is the window of the first p outputs (p q);
//             input_set is the set U of dimension m, none for no uncertainty; input is the nominal
//             input u_nom, (m) or one row per time point (K, m); t_final is the time horizon, at
//             least p time points; the other fields are not used
//           alg - alg::DiscreteLinearization: the options of NonlinearSysDT::post
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           R - time_point[k] encloses the outputs y(k) at k dt, k = 0, ..., t_final / dt
//
// See also: general_output_model, simulate

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@nonlinearARX/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/custom.h"
#include "cora/cont_dynamics/algorithms/discrete_linearization.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;
using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries a..b of the vectors of a zonotope.
Zonotope aux_block(const Zonotope &Z, int64_t a, int64_t b) {
    return Zonotope(Z.center().slice(0, a, b), Z.generators().slice(1, a, b));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearARX::reach are wrong.
template <class Alg>
void aux_check_inputs(const ReachProblem<> &problem, int64_t n, int64_t m, int64_t p,
                      double time_step, const Alg &alg) {
    validate_options(alg);
    // the fields the system uses, and the initial window
    reject_unused("reach", problem, Uses::input);
    if (!(problem.initial_set && problem.initial_set->dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "reach: the initial set is the window of the first p outputs (" +
                      std::to_string(n) + ")");
    }
    // the sets, the options, the horizon and the nominal input
    if (!(!problem.input_set || (m > 0 && problem.input_set->dim() == m))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("reach: U must have the input dimension"));
    }
    if (!(!problem.disturbance_set && !problem.noise_set)) {
        CORA_FAIL(Error::not_supported,
                  std::string("reach: no disturbance or noise sets for nonlinearARX"));
    }
    // the horizon holds the given outputs, the nominal input has a row per time point
    const int64_t K = priv_steps(time_step, problem.t_final, "reach") + 1;
    if (!(K >= p)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("reach: the horizon must hold the given outputs"));
    }
    if (!(!problem.input || (m > 0 && problem.input->shape().back() == m &&
                             (problem.input->ndim() == 1 || problem.input->shape()[0] >= K)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: input must be (m) or one row per time point"));
    }
}


// The steps ---------------------------------------------------------------------------------------

/// The input set of time point k: u_nom(k) + U, a point without U.
Zonotope aux_input_at(const ReachProblem<> &problem, int64_t m, int64_t k) {
    const Tensor like = problem.initial_set->center();
    Tensor u = problem.input ? *problem.input : like.zeros_like(Shape{m});
    if (u.ndim() == 2) {
        u = u.slice(0, k, k + 1).squeeze(0);
    }
    if (problem.input_set) {
        return *problem.input_set + u;
    }
    return Zonotope(u, like.zeros_like(Shape{0, m}));
}

/// The state-space form [window; u(k-p..k-1)] with the input u(k) of the dynamics f.
InputDynamics aux_state_space(const InputDynamics &f, int64_t n, int64_t q, int64_t m) {
    return [f, n, q, m](const std::vector<Expr> &s, const std::vector<Expr> &u) {
        const std::vector<Expr> window(s.begin(), s.begin() + n);
        std::vector<Expr> inputs(s.begin() + n, s.end());
        inputs.insert(inputs.end(), u.begin(), u.end());
        const std::vector<Expr> y = f(window, inputs);
        std::vector<Expr> next(window.begin() + q, window.end());
        next.insert(next.end(), y.begin(), y.end());
        next.insert(next.end(), inputs.begin() + m, inputs.end());
        return next;
    };
}

/// The initial set of the state-space form: the window and the inputs of the first p time points.
Zonotope aux_initial_state(const ReachProblem<> &problem, int64_t p, int64_t m) {
    Zonotope R = *problem.initial_set;
    for (int64_t j = 0; j < p && m > 0; ++j) {
        R = R.cart_prod(aux_input_at(problem, m, j));
    }
    return R;
}

/// The output sets: the given outputs of the first p time points, then one post per step.
ReachSet<> aux_outputs(const NonlinearSysDT &sys, Zonotope R, const ReachProblem<> &problem,
                       const alg::DiscreteLinearization &alg, int64_t K, int64_t p, int64_t q,
                       int64_t m) {
    const Zonotope &Y0 = *problem.initial_set;
    ReachSet<> out;
    out.time_step = sys.time_step();
    for (int64_t k = 0; k < p; ++k) {
        out.time_point.push_back(aux_block(Y0, k * q, (k + 1) * q));
    }
    for (int64_t k = p; k < K; ++k) {
        R = sys.post(R, m > 0 ? std::optional<Zonotope>(aux_input_at(problem, m, k)) : std::nullopt,
                     alg)
                .first;
        out.time_point.push_back(aux_block(R, p * q - q, p * q));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> NonlinearARX::reach(const ReachProblem<> &problem,
                               const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, p_ * output_dim(), m_, p_, time_step_, alg);
    }

    // 1. the sizes: order, outputs, inputs, window
    const int64_t p = p_, q = output_dim(), m = m_, n = p * q;
    // 2. the number of time points
    const int64_t K = priv_steps(time_step_, problem.t_final, "reach") + 1;
    // 3. the state-space form [window; u(k-p..k-1)]
    const NonlinearSysDT sys(aux_state_space(fun_, n, q, m), n + p * m, m, time_step_);
    // 4. its initial set
    const Zonotope R = aux_initial_state(problem, p, m);
    // 5. the given outputs, then one post per step
    return aux_outputs(sys, R, problem, alg, K, p, q, m);
}


// An algorithm of one's own -----------------------------------------------------------------------

ReachSet<>
NonlinearARX::reach(const ReachProblem<> &problem,
                    const alg::CustomOf<ReachSet<>, NonlinearARX, ReachProblem<>> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, p_ * output_dim(), m_, p_, time_step_, alg);
    }

    // 1. the reachable sets, computed by the algorithm of the user
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
