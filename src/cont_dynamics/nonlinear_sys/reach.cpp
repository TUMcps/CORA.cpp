// reach - the reachable sets of x' = f(x, u), as CORA's nonlinearSys.reach with algorithm "lin"
//
// The first step is init_reach from the initial set, every further one post from the end of the
// step before: each linearizes f at the center of the set moved half a step along the flow, solves
// the affine system with the input set U, and adds the solution of the linearization error
// (CORA's linReach, private/priv_lin_reach.cpp). post reduces both sets to zonotope_order; the
// first step is not reduced, as in CORA. The error of a step is the first guess of the next.
//
// A PolyZonotope as the initial set with alg::Polynomialization runs the same steps on polynomial
// zonotopes (priv_poly_reach, CORA's linReach "poly"); CORA's restructuring (polyZono, default
// Inf: off) is not ported.
//
// With alg::LinearizationAdaptive the step sizes and orders are tuned by the algorithm
// (priv_reach_adaptive: CORALean's adaptStepFloat) and R.time holds the step times; init_reach and
// post are of alg::Linearization only.
//
// Syntax:
//           R = sys.reach(problem, alg);
//           Rp = sys.reach({.initial_set = pZ, .t_final = 1}, alg::Polynomialization{...});
//           R = sys.reach({.initial_set = X0, .t_final = 1}, alg::Linearization{.time_step = .01});
//
// Inputs:
//           problem - initial_set (one zonotope), input_set (of the m inputs, optional), t_final
//           alg - alg::Linearization (time_step, taylor_terms, zonotope_order, the orders)
//
// Outputs:
//           R - time_interval[k] encloses the states over [k*time_step, (k+1)*time_step]
//
// See also: linearize, simulate, LinearSys::reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   03-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/reach.m
// CORA: contDynamics/@nonlinearSys/initReach.m
// CORA: contDynamics/@nonlinearSys/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv.h"
#include "cont_dynamics/nonlinear_sys/private/priv.h"
#include "cont_dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "cont_dynamics/nonlinear_sys/private/priv_poly_adaptive.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The fixed-step algorithm of init_reach and post: the adaptive one has no such steps.
const alg::Linearization &aux_fixed(const alg::NonlinearReach &alg, const char *op) {
    const auto *fixed = std::get_if<alg::Linearization>(&alg);
    if (fixed == nullptr) {
        CORA_FAIL(Error::not_supported, std::string(op) + ": the algorithm " + name_of(alg) +
                                            " chooses its step sizes itself; use reach");
    }
    return *fixed;
}

/// The sets of reach from the first step on, the same for the sets of both algorithms: init for
/// the first step, post for each one after it.
template <class Reach, class Step, class Start, class Init, class Post>
Reach aux_steps(const Start &X0, int steps, double time_step, Init init, Post post) {
    Reach R;
    R.time_point.push_back(X0);
    Step step = init();
    for (int k = 1; k < steps; ++k) {
        R.time_interval.push_back(step.time_interval);
        R.time_point.push_back(step.time_point);
        step = post(step);
    }
    R.time_interval.push_back(step.time_interval);
    R.time_point.push_back(step.time_point);
    R.time_step = time_step;
    return R;
}


/// One step on polynomial zonotopes by the algorithm: "poly" or "lin".
PolyNonlinearStep aux_poly_step(const NonlinearSys &sys, const PolyZonotope &R, const Tensor &error,
                                const std::optional<Zonotope> &U,
                                const alg::Polynomialization &alg) {
    return priv_poly_reach(sys, R, error, U, alg);
}

PolyNonlinearStep aux_poly_step(const NonlinearSys &sys, const PolyZonotope &R, const Tensor &error,
                                const std::optional<Zonotope> &U, const alg::Linearization &alg) {
    return priv_lin_reach_poly(sys, R, error, U, alg);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::validate_inputs are wrong.
void aux_check_inputs(const std::optional<Zonotope> &U, int64_t m, const char *op) {
    if (!(!U || m > 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string(op) + ": the system has no inputs; leave the input set empty");
    }
    // and it is one zonotope of the m inputs
    if (!(!U || (U->center().expand_dims(-1).shape() == std::vector<int64_t>({m, 1}) &&
                 U->generators().matrix_transpose().shape().size() == 2))) {
        CORA_FAIL(Error::dimension_mismatch, std::string(op) +
                                                 ": the input set must be one zonotope of the " +
                                                 std::to_string(m) + " inputs");
    }
}

/// Raises if the inputs of NonlinearSys::validate_sets are wrong.
void aux_check_inputs(const Zonotope &R, int64_t n, const char *op) {
    if (!(R.center().expand_dims(-1).shape() == std::vector<int64_t>({n, 1}) &&
          R.generators().matrix_transpose().shape().size() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string(op) + ": the set of a nonlinear system is one zonotope of " +
                      "the dimension " + std::to_string(n) + "; batches are not supported");
    }
}

/// Raises if the inputs of NonlinearSys::validate_poly_sets are wrong.
void aux_check_inputs(const PolyZonotope &R, int64_t n, const char *op) {
    // the dimension of the set and the input set, as for a zonotope
    if (!(R.dim() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(op) + ": the polynomial zonotope has the dimension " +
                      std::to_string(R.dim()) + ", the system " + std::to_string(n));
    }
}

/// Raises if the problem of a reach is wrong: the fields of the problem the system uses, a start
/// set, and a positive, finite horizon.
template <class S>
void aux_check_problem(const ReachProblem<S> &problem) {
    reject_unused("reach", problem, Uses::nothing);
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("reach: the problem needs an initial_set"));
    }
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value, "reach: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
    }
}

/// Raises if the error of a step is no column of the system's dimension.
void aux_check_error(const std::optional<Tensor> &error, int64_t n, const char *op) {
    if (!(!error || (error->defined() && error->shape() == std::vector<int64_t>({n, 1})))) {
        CORA_FAIL(Error::dimension_mismatch, std::string(op) +
                                                 ": the error of the step must be a column (" +
                                                 std::to_string(n) + ", 1)");
    }
}
/// Raises if the inputs of NonlinearSys::init_reach are wrong.
void aux_check_inputs(const NonlinearSys &self, const Zonotope &R0,
                      const std::optional<Zonotope> &U, const alg::NonlinearReach &alg) {
    self.validate_sets("init_reach", R0, U);
    std::visit([](const auto &a) { a.validate(); }, alg);
}
/// Raises if the inputs of NonlinearSys::post are wrong.
void aux_check_inputs(const NonlinearSys &self, const NonlinearStep &step,
                      const std::optional<Zonotope> &U, const alg::NonlinearReach &alg) {
    self.validate_sets("post", step.time_point, U);
    std::visit([](const auto &a) { a.validate(); }, alg);
    aux_check_error(step.error, self.dim(), "post");
}
/// Raises if the inputs of NonlinearSys::reach are wrong.
void aux_check_inputs(const NonlinearSys &self, const ReachProblem<> &problem,
                      const alg::NonlinearReach &alg) {
    aux_check_problem(problem);
    self.validate_sets("reach", *problem.initial_set, problem.input_set);
    std::visit([](const auto &a) { a.validate(); }, alg);
}
/// Raises if the inputs of NonlinearSys::reach on polynomial zonotopes are wrong.
void aux_check_inputs(const NonlinearSys &self, const ReachProblem<PolyZonotope> &problem) {
    aux_check_problem(problem);
    self.validate_poly_sets("reach", *problem.initial_set, problem.input_set);
}
/// Raises if the inputs of NonlinearSys::reach with the adaptive algorithm are wrong.
void aux_check_inputs(const NonlinearSys &self, const ReachProblem<PolyZonotope> &problem,
                      const alg::PolynomializationAdaptive &alg) {
    aux_check_inputs(self, problem);
    alg.validate();
}
} // namespace


// ===========================================  MAIN  =========================================== //

// The checks --------------------------------------------------------------------------------------

void NonlinearSys::validate_inputs(const char *op, const std::optional<Zonotope> &U) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(U, m_, op);
    }
}

void NonlinearSys::validate_sets(const char *op, const Zonotope &R,
                                 const std::optional<Zonotope> &U) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(R, n_, op);
    }

    // 1. the input set
    validate_inputs(op, U);
}


// The steps ---------------------------------------------------------------------------------------

NonlinearStep NonlinearSys::init_reach(const Zonotope &R0, const std::optional<Zonotope> &U,
                                       const alg::NonlinearReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R0, U, alg);
    }

    // 1. the algorithm and its options
    const alg::Linearization &options = aux_fixed(alg, "init_reach");
    // 2. the first step from the error 0, as CORA
    return priv_lin_reach(*this, R0, R0.center().expand_dims(-1).zeros_like(), U, options);
}

// CORA's post reduces the sets that initReach returns, and keeps the error.
NonlinearStep NonlinearSys::post(const NonlinearStep &step, const std::optional<Zonotope> &U,
                                 const alg::NonlinearReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, step, U, alg);
    }

    // 1. the algorithm and its options
    const alg::Linearization &options = aux_fixed(alg, "post");
    // 2. the step from the end of the one before
    NonlinearStep next = priv_lin_reach(*this, step.time_point, step.error, U, options);
    // 3. the set at the end of the step, reduced
    next.time_point = next.time_point.reduce(options.zonotope_order);
    // 4. the set over the step, reduced
    next.time_interval = next.time_interval.reduce(options.zonotope_order);
    // 5. the step
    return next;
}


// The reachable sets ------------------------------------------------------------------------------

ReachSet<> NonlinearSys::reach(const ReachProblem<> &problem,
                               const alg::NonlinearReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the adaptive algorithm tunes its steps
    if (const auto *adaptive = std::get_if<alg::LinearizationAdaptive>(&alg)) {
        return priv_reach_adaptive(*this, problem, *adaptive);
    }
    // 2. the step size
    const double time_step = std::get<alg::Linearization>(alg).time_step;
    // 3. the start set, the first step, then the step after each one
    return aux_steps<ReachSet<>, NonlinearStep>(
        *problem.initial_set, priv_num_steps(problem.t_final, time_step), time_step,
        [&] { return init_reach(*problem.initial_set, problem.input_set, alg); },
        [&](const NonlinearStep &step) { return post(step, problem.input_set, alg); });
}


// The reachable sets of polynomial zonotopes ------------------------------------------------------

void NonlinearSys::validate_poly_sets(const char *op, const PolyZonotope &R,
                                      const std::optional<Zonotope> &U) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(R, n_, op);
    }

    // 1. the input set
    validate_inputs(op, U);
}

// The checks of a step on polynomial zonotopes: the set, the input, the algorithm, the error.
template <class Alg>
void NonlinearSys::validate_poly_step(const char *op, const PolyZonotope &R,
                                      const std::optional<Tensor> &error,
                                      const std::optional<Zonotope> &U, const Alg &alg) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        validate_poly_sets(op, R, U);
        alg.validate();
        aux_check_error(error, n_, op);
    }
}

// The first step from the initial set, with the error 0, for either algorithm on polynomial sets.
PolyNonlinearStep NonlinearSys::init_reach(const PolyZonotope &R0, const std::optional<Zonotope> &U,
                                           const alg::Polynomialization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_poly_step("init_reach", R0, std::nullopt, U, alg);
    }

    // 1. CORA starts from the error 0
    return aux_poly_step(*this, R0, R0.center().expand_dims(-1).zeros_like(), U, alg);
}
// The first step of "lin" from a polynomial zonotope, also with the error 0.
PolyNonlinearStep NonlinearSys::init_reach(const PolyZonotope &R0, const std::optional<Zonotope> &U,
                                           const alg::Linearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_poly_step("init_reach", R0, std::nullopt, U, alg);
    }

    // 1. the first step from the error 0
    return aux_poly_step(*this, R0, R0.center().expand_dims(-1).zeros_like(), U, alg);
}

// CORA's post reduces the sets that initReach returns, and keeps the error.
PolyNonlinearStep NonlinearSys::post(const PolyNonlinearStep &step,
                                     const std::optional<Zonotope> &U,
                                     const alg::Polynomialization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_poly_step("post", step.time_point, step.error, U, alg);
    }

    // 1. the step from the end of the one before
    const PolyNonlinearStep next = aux_poly_step(*this, step.time_point, step.error, U, alg);
    // 2. both sets reduced
    return {next.time_interval.reduce(alg.zonotope_order),
            next.time_point.reduce(alg.zonotope_order), next.error};
}

PolyNonlinearStep NonlinearSys::post(const PolyNonlinearStep &step,
                                     const std::optional<Zonotope> &U,
                                     const alg::Linearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_poly_step("post", step.time_point, step.error, U, alg);
    }

    // 1. the same step as for polynomialization
    const PolyNonlinearStep next = aux_poly_step(*this, step.time_point, step.error, U, alg);
    // 2. the reduction as CORALean's reduceCora does it, where that applies
    if (alg.linear_step != alg::LinearStep::cora && alg.tensor_order == 2 &&
        alg.error_bound == alg::ErrorBound::loop) {
        return {priv_poly_reduce_cora(next.time_interval, alg.zonotope_order),
                priv_poly_reduce_cora(next.time_point, alg.zonotope_order), next.error};
    }
    // 3. else both sets reduced
    return {next.time_interval.reduce(alg.zonotope_order),
            next.time_point.reduce(alg.zonotope_order), next.error};
}

ReachSet<PolyZonotope> NonlinearSys::reach(const ReachProblem<PolyZonotope> &problem,
                                           const alg::PolyNonlinearReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem);
    }

    // 1. the start set, the first step, then the step after each one, by the algorithm's own steps
    return std::visit(
        [&](const auto &options) {
            // init_reach from the start set, then post from each step
            return aux_steps<ReachSet<PolyZonotope>, PolyNonlinearStep>(
                *problem.initial_set, priv_num_steps(problem.t_final, options.time_step),
                options.time_step,
                [&] { return init_reach(*problem.initial_set, problem.input_set, options); },
                [&](const PolyNonlinearStep &step) {
                    return post(step, problem.input_set, options);
                });
        },
        alg);
}

ReachSet<PolyZonotope> NonlinearSys::reach(const ReachProblem<PolyZonotope> &problem,
                                           const alg::PolynomializationAdaptive &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, alg);
    }

    // 1. the steps are tuned by the algorithm
    return priv_reach_poly_adaptive(*this, problem, alg);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
