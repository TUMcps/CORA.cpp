// reach - the reachable sets of x(k+1) = f(x(k), u(k)), as CORA's nonlinearSysDT.reach
//
// Each step linearizes f at the center of the set (post, CORA's linReach), and the output set of
// each state set is computed (output_set), unless the algorithm skips it. The sets are those at
// the multiples of the sampling time. A specification and a constant input uTrans (uTransVec) are
// not supported; a tracked input trajectory is the input set of the problem.
//
// Syntax:
//           R = sys.reach(problem, alg);
//           R = sys.reach({.initial_set = X0, .t_final = 1}, alg);
//
// Inputs:
//           problem - initial_set (one zonotope), input_set (of the m inputs, optional), t_final
//           alg - alg::DiscreteLinearization (zonotope_order, the tensor orders)
//
// Outputs:
//           R - the states[k], outputs[k] at k*time_step and the linearization errors
//
// See also: post, output_set, simulate

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/reach.m
// CORA: contDynamics/@nonlinearSysDT/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The reach set that starts at X0, with no error at the first time point.
ReachSet<> aux_initial_sets(const Zonotope &X0, double time_step, int64_t n) {
    ReachSet<> R;
    R.time_step = time_step;
    R.time_point.push_back(X0);
    R.error.emplace_back(X0.center().zeros_like({n}), X0.center().zeros_like({0, n}));
    return R;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::validate_sets are wrong.
void aux_check_inputs(const NonlinearSysDT &self, const Zonotope &R, const char *op,
                      const std::optional<Zonotope> &U) {
    // one zonotope of the states and, if any, one of the inputs
    if (!(R.center().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::not_supported,
                  std::string(op) +
                      ": the set of a nonlinear system is one zonotope of the dimension " +
                      std::to_string(self.dim()) + "; batches are not supported");
    }
    // the input set exists only for a system with inputs, and has their number
    if (!(!U || self.input_dim() > 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string(op) + ": the system has no inputs; leave the input set empty");
    }
    if (!(!U || U->center().shape() == std::vector<int64_t>({self.input_dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, std::string(op) +
                                                 ": the input set must be one zonotope of the " +
                                                 std::to_string(self.input_dim()) + " inputs");
    }
}

/// Raises if the inputs of NonlinearSysDT::post are wrong.
void aux_check_inputs(const NonlinearSysDT &self, const Zonotope &R,
                      const std::optional<Zonotope> &U, const alg::DiscreteLinearization &alg) {
    self.validate_sets("post", R, U);
    alg.validate();
}

/// Raises if the inputs of NonlinearSysDT::reach are wrong.
void aux_check_inputs(const NonlinearSysDT &self, const ReachProblem<> &problem,
                      const alg::DiscreteLinearization &alg) {
    // the fields the system uses, and the start set
    reject_unused("reach", problem, Uses::nothing);
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("reach: the initial set is required"));
    }
    // the sets against the system and the options, then the horizon
    self.validate_sets("reach", *problem.initial_set, problem.input_set);
    alg.validate();
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value, "reach: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void NonlinearSysDT::validate_sets(const char *op, const Zonotope &R,
                                   const std::optional<Zonotope> &U) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, op, U);
    }
}

std::pair<Zonotope, Zonotope> NonlinearSysDT::post(const Zonotope &R,
                                                   const std::optional<Zonotope> &U,
                                                   const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, U, alg);
    }
    // 1. the set after one linearized step
    return priv_lin_reach(*this, R, U, alg);
}

ReachSet<> NonlinearSysDT::reach(const ReachProblem<> &problem,
                                 const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }
    // 1. the number of steps: the times 0, dt, ..., as MATLAB's colon
    const int steps =
        static_cast<int>(std::floor(problem.t_final / time_step_ + numerics::kStepCount));
    // 2. the input set
    const std::optional<Zonotope> U =
        priv_input_set(*this, problem.initial_set->center(), problem.input_set);
    // 3. the reach set, starting with the initial set
    ReachSet<> R = aux_initial_sets(*problem.initial_set, time_step_, dim());
    // 4. the current set
    Zonotope X = *problem.initial_set;
    // 5. one linearized step after the other
    for (int k = 0; k < steps; ++k) {
        auto [next, error] = priv_lin_reach(*this, X, U, alg);
        X = std::move(next);
        R.time_point.push_back(X);
        R.error.push_back(std::move(error));
    }
    // 6. the reach set
    return R;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
