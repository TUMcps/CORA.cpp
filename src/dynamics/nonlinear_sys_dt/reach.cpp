// reach - the reachable states of a discrete-time nonlinear system
//
// The sets enclose the states x(k) of x(k+1) = f(x(k), u(k)), x(0) in X0, u(k) in U, at the times k
// dt, for k = 0 to t_final / dt, a whole number. Each step is post: f is linearized at
// the center of the set (and of U) and the Lagrange remainder of tensor_order over the set is added
// as the linearization error; the sets are reduced to zonotope_order. The result holds the states
// in time_point (the first is X0) and the error added in each step in error (the first is 0); it
// has no time_interval and no outputs (output_set computes them). The states keep the class of the
// initial set: a polynomial zonotope stays one through every step (the error is a zonotope).
//
// Raises Error::wrong_value if the problem has no initial_set, t_final is not positive, finite and
// a multiple of dt, or an option is out of range; Error::not_supported if a set is no single set of
// dimension n, the system has no inputs but a set of them is given, or the problem sets a field the
// system does not use; Error::dimension_mismatch if the set of the inputs has another dimension
// than m.
//
// Syntax:
//           R = sys.reach(problem, alg);
//           pR = sys.reach(poly_problem, alg);
//           [X, error] = sys.post(R, U, alg);
//           [pX, error] = sys.post(pR, U, alg);
//           sys.validate_sets(R, U);
//
// Inputs:
//           sys - a discrete-time nonlinear system with n states and m inputs
//           problem - the reach problem: initial_set is one zonotope of dimension n; input_set is
//             one zonotope of dimension m, none for no input; t_final is the time horizon, positive
//             and finite; the other fields are not used
//           poly_problem - the same with initial_set one polynomial zonotope of dimension n
//           R - the set of the states at step k, one zonotope of dimension n
//           pR - the same, one polynomial zonotope of dimension n
//           U - the set of the inputs, one zonotope of dimension m; none for no input
//           alg - alg::DiscreteLinearization: reads zonotope_order, tensor_order (2 or 3) and
//             error_order
//
// Outputs:
//           R - time_point[k] encloses the states at k dt and error[k] is the error added in step k
//           pR - the same, time_point[k] polynomial zonotopes
//           X - the states of the next step
//           pX - the same, a polynomial zonotope
//           error - the zonotope that was added as the linearization error
//
// See also: output_set, simulate

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       24-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSysDT/reach.m
// CORA: contDynamics/@nonlinearSysDT/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys_dt/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSysDT::validate_sets are wrong.
template <class S>
void aux_check_inputs(const NonlinearSysDT &self, const S &R, const std::optional<Zonotope> &U) {
    // one set of the states and, if any, one zonotope of the inputs
    if (!(R.center().shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::not_supported,
                  "the set of a nonlinear system is one set of the dimension " +
                      std::to_string(self.dim()) + "; batches are not supported");
    }
    // the input set exists only for a system with inputs, and has their number
    if (!(!U || self.input_dim() > 0)) {
        CORA_FAIL(Error::not_supported, "the system has no inputs; leave the input set empty");
    }
    if (!(!U || U->center().shape() == std::vector<int64_t>({self.input_dim()}))) {
        CORA_FAIL(Error::dimension_mismatch, "the input set must be one zonotope of the " +
                                                 std::to_string(self.input_dim()) + " inputs");
    }
}

/// Raises if the inputs of NonlinearSysDT::post are wrong.
template <class S>
void aux_check_inputs(const NonlinearSysDT &self, const S &R, const std::optional<Zonotope> &U,
                      const alg::DiscreteLinearization &alg) {
    self.validate_sets(R, U);
    validate_options(alg);
}

/// Raises if the inputs of NonlinearSysDT::reach are wrong.
template <class S>
void aux_check_inputs(const NonlinearSysDT &self, const ReachProblem<S> &problem,
                      const alg::ReachOf<NonlinearSysDT, S> &alg) {
    // the fields the system uses, and the start set
    reject_unused(problem, Uses::nothing);
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("the initial set is required"));
    }
    // the sets against the system and the options, then the horizon
    self.validate_sets(*problem.initial_set, problem.input_set);
    validate_options(alg);
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be positive and finite, got " + std::to_string(problem.t_final));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void NonlinearSysDT::validate_sets(const Zonotope &R, const std::optional<Zonotope> &U) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, U);
    }
}

void NonlinearSysDT::validate_sets(const PolyZonotope &R, const std::optional<Zonotope> &U) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, U);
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

std::pair<PolyZonotope, Zonotope>
NonlinearSysDT::post(const PolyZonotope &R, const std::optional<Zonotope> &U,
                     const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, U, alg);
    }

    // 1. the polynomial zonotope after one linearized step
    return priv_lin_reach(*this, R, U, alg);
}

ReachSet<> NonlinearSysDT::reach(const ReachProblem<> &problem,
                                 const alg::ReachOf<NonlinearSysDT> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the reachable sets, computed by the algorithm
    return alg.run(*this, problem);
}

template <>
ReachSet<PolyZonotope>
NonlinearSysDT::reach(const ReachProblem<PolyZonotope> &problem,
                      const alg::ReachOf<NonlinearSysDT, PolyZonotope> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the reachable polynomial zonotopes, computed by the algorithm
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
