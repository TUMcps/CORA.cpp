// reach - the reachable states of a discrete-time nonlinear system
//
// The sets enclose the states x(k) of x(k+1) = f(x(k), u(k)), x(0) in X0, u(k) in U, at the times k
// dt, for k = 0 to the number of steps that fit into t_final. Each step is post: f is linearized at
// the center of the set (and of U) and the Lagrange remainder of tensor_order over the set is added
// as the linearization error; the sets are reduced to zonotope_order. The result holds the states
// in time_point (the first is X0) and the error added in each step in error (the first is 0); it
// has no time_interval and no outputs (output_set computes them).
//
// Raises Error::wrong_value if the problem has no initial_set, t_final is not positive and finite,
// or an option is out of range; Error::not_supported if a set is no single zonotope of dimension n,
// the system has no inputs but a set of them is given, or the problem sets a field the system does
// not use; Error::dimension_mismatch if the set of the inputs has another dimension than m.
//
// Syntax:
//           R = sys.reach(problem, alg);
//           R = sys.reach(problem, custom);
//           [X, error] = sys.post(R, U, alg);
//           sys.validate_sets(op, R, U);
//
// Inputs:
//           sys - a discrete-time nonlinear system with n states and m inputs
//           problem - the reach problem: initial_set is one zonotope of dimension n; input_set is
//             one zonotope of dimension m, none for no input; t_final is the time horizon, positive
//             and finite; the other fields are not used
//           R - the set of the states at step k, one zonotope of dimension n
//           U - the set of the inputs, one zonotope of dimension m; none for no input
//           alg - alg::DiscreteLinearization: reads zonotope_order, tensor_order (2 or 3) and
//             error_order
//           op - the name of the operation, for the message
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           R - time_point[k] encloses the states at k dt and error[k] is the error added in step k
//           X - the states of the next step
//           error - the zonotope that was added as the linearization error
//
// See also: output_set, simulate

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/reach.m
// CORA: contDynamics/@nonlinearSysDT/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/custom.h"
#include "cora/cont_dynamics/algorithms/discrete_linearization.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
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
    validate_options(alg);
}

/// Raises if the inputs of NonlinearSysDT::reach are wrong.
template <class Alg>
void aux_check_inputs(const NonlinearSysDT &self, const ReachProblem<> &problem, const Alg &alg) {
    // the fields the system uses, and the start set
    reject_unused("reach", problem, Uses::nothing);
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("reach: the initial set is required"));
    }
    // the sets against the system and the options, then the horizon
    self.validate_sets("reach", *problem.initial_set, problem.input_set);
    validate_options(alg);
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


// An algorithm of one's own -----------------------------------------------------------------------

ReachSet<>
NonlinearSysDT::reach(const ReachProblem<> &problem,
                      const alg::CustomOf<ReachSet<>, NonlinearSysDT, ReachProblem<>> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the reachable sets, computed by the algorithm of the user
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
