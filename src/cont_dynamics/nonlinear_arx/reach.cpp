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
//           R = sys.reach(problem, name);
//           R = sys.reach(problem, name, options);
//
// Inputs:
//           sys - a nonlinear ARX model of order p with q outputs and m inputs
//           problem - the reach problem: initial_set is the window of the first p outputs (p q);
//             input_set is the set U of dimension m, none for no uncertainty; input is the nominal
//             input u_nom, (m) or one row per time point (K, m); t_final is the time horizon, at
//             least p time points; the other fields are not used
//           alg - alg::DiscreteLinearization: the options of NonlinearSysDT::post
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
#include "cora/cont_dynamics/algorithms/algorithm.h"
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

/// Raises if the inputs of NonlinearARX::reach are wrong.
void aux_check_inputs(const ReachProblem<> &problem, int64_t n, int64_t m, int64_t p,
                      double time_step, const alg::ReachOf<NonlinearARX> &alg) {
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


/// The state-space form [window; u(k-p..k-1)] with the input u(k) of the dynamics f.
InputVectorField aux_state_space(const InputVectorField &f, int64_t n, int64_t q, int64_t m) {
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

} // namespace


// ===========================================  MAIN  =========================================== //

NonlinearSysDT NonlinearARX::state_space() const {
    // check inputs
    InputChecks checks;

    // 1. the number of states of the window
    const int64_t n = dim();
    // 2. the system of the window and the inputs of the past
    return NonlinearSysDT(aux_state_space(fun_, n, output_dim(), m_), n + p_ * m_, m_, time_step());
}

ReachSet<> NonlinearARX::reach(const ReachProblem<> &problem,
                               const alg::ReachOf<NonlinearARX> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, p_ * output_dim(), m_, p_, time_step(), alg);
    }

    // 1. the reachable sets, computed by the algorithm
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
