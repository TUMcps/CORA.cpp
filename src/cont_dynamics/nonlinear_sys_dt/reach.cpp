// reach - the reachable sets of x(k+1) = f(x(k), u(k)), as CORA's nonlinearSysDT.reach
//
// Each step linearizes f at the center of the set (post, CORA's linReach), and the output set of
// each state set is computed (output_set), unless the algorithm skips it. The sets are those at
// the multiples of the sampling time. A specification and a constant input uTrans (uTransVec) are
// not supported; a tracked input trajectory is the input set of the problem.
//
// Syntax:
//           R = sys.reach(problem, alg);   R = sys.reach({.initial_set = X0, .t_final = 1}, alg);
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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/reach.m
// CORA: contDynamics/@nonlinearSysDT/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv.h"
#include "cora/global/tensor/tolerance.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::validate_sets are wrong.
void aux_check_inputs(const NonlinearSysDT &self, const Zonotope &R, const char *op,
                      const std::optional<Zonotope> &U) {
    // one zonotope of the states and, if any, one of the inputs
    if (!(R.center().shape() == std::vector<int64_t>({self.dim()})))
        CORA_FAIL(Error::not_supported,
                  std::string(op) +
                      ": the set of a nonlinear system is one zonotope of the dimension " +
                      std::to_string(self.dim()) + "; batches are not supported");
    // the input set exists only for a system with inputs, and has their number
    if (!(!U || self.input_dim() > 0))
        CORA_FAIL(Error::not_supported,
                  std::string(op) + ": the system has no inputs; leave the input set empty");
    if (!(!U || U->center().shape() == std::vector<int64_t>({self.input_dim()})))
        CORA_FAIL(Error::dimension_mismatch, std::string(op) +
                                                 ": the input set must be one zonotope of the " +
                                                 std::to_string(self.input_dim()) + " inputs");
}

/// Raises if the inputs of NonlinearSysDT::reach are wrong.
void aux_check_inputs(const ReachProblem &problem) {
    if (!(problem.initial_set.has_value()))
        CORA_FAIL(Error::wrong_value, std::string("reach: the initial set is required"));
}

/// Raises if the inputs of NonlinearSysDT::reach are wrong.
void aux_check_late(const ReachProblem &problem) {
    if (!(problem.t_final > 0 && problem.t_final < 1e300))
        CORA_FAIL(Error::wrong_value, "reach: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void NonlinearSysDT::validate_sets(const char *op, const Zonotope &R,
                                   const std::optional<Zonotope> &U) const {
    // check inputs
    Validation checks;
    if (checks.on()) aux_check_inputs(*this, R, op, U);
}

DiscreteStep NonlinearSysDT::post(const Zonotope &R, const std::optional<Zonotope> &U,
                                  const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_sets("post", R, U);
        alg.validate();
    }

    return priv_lin_reach(*this, R, U, alg);
}

ReachSetDT NonlinearSysDT::reach(const ReachProblem &problem,
                                 const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(problem);

    const Zonotope &X0 = *problem.initial_set;
    if (checks.on()) {
        validate_sets("reach", X0, problem.input_set);
        alg.validate();
    }

    if (checks.on()) aux_check_late(problem);

    // the times 0, dt, ..., as MATLAB's colon
    const int steps =
        static_cast<int>(std::floor(problem.t_final / time_step_ + numerics::kStepCount));
    const std::optional<Zonotope> U = priv_input_set(*this, X0.center(), problem.input_set);
    const auto zero = [&](int64_t d) {
        return Zonotope(X0.center().zeros_like({d}), X0.center().zeros_like({0, d}));
    };
    ReachSetDT R;
    R.time_step = time_step_;
    // the output set of a state set, or the states themselves
    const auto record = [&](const Zonotope &X, const Zonotope &error_x, bool first) {
        R.states.push_back(X);
        R.error_states.push_back(first ? zero(dim()) : error_x);
        DiscreteStep Y{X, zero(dim())};
        if (alg.compute_output_set) Y = output_set(X, U, alg);
        R.outputs.push_back(Y.set);
        R.error_outputs.push_back(Y.error);
    };
    record(X0, X0, true);
    Zonotope X = X0;
    for (int k = 0; k < steps; ++k) {
        const DiscreteStep next = priv_lin_reach(*this, X, U, alg);
        X = next.set;
        record(X, next.error, false);
    }
    return R;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
