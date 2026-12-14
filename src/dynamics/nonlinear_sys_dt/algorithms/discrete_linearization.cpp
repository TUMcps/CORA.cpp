// discrete_linearization - the algorithm "linearization" of NonlinearSysDT::reach
//
// The sets enclose the states x(k) of x(k+1) = f(x(k), u(k)), x(0) in X0, u(k) in U, at the times k
// dt, for k = 0 to the number of steps that fit into t_final. Each step is post: f is linearized at
// the center of the set (and of U) and the Lagrange remainder of tensor_order over the set is added
// as the linearization error; the sets are reduced to zonotope_order. The result holds the states
// in time_point (the first is X0) and the error added in each step in error (the first is 0); it
// has no time_interval: the algorithm computes its result with run. The states keep the class of
// X0, a zonotope or a polynomial zonotope; the errors are zonotopes.
//
// Syntax:
//           ReachSet<> R = alg.run(sys, problem);
//           ReachSet<PolyZonotope> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a discrete-time nonlinear system
//           problem - initial_set (a Zonotope or a PolyZonotope), input_set and t_final
//
// Outputs:
//           R.time_point - the states at the times k dt
//           R.error - the error added in each step; the first is 0
//
// See also: discrete_linearization.h, NonlinearSysDT::reach, NonlinearSysDT::post,
//           NonlinearARX::reach

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSysDT/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "dynamics/nonlinear_sys_dt/private/priv.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries a..b of the vectors of a zonotope.
Zonotope aux_block(const Zonotope &Z, int64_t a, int64_t b) {
    return Zonotope(Z.center().slice(0, a, b), Z.generators().slice(1, a, b));
}

/// The reach set that starts at X0, with no error at the first time point.
template <class S>
ReachSet<S> aux_initial_sets(const S &X0, double time_step, int64_t n) {
    ReachSet<S> R;
    R.time_step = time_step;
    R.time_point.push_back(X0);
    R.error.emplace_back(X0.center().zeros_like({n}), X0.center().zeros_like({0, n}));
    return R;
}

/// The reachable sets of `sys` from the initial set of `problem`, in its class S.
template <class S>
ReachSet<S> aux_run(const NonlinearSysDT &sys, const ReachProblem<S> &problem,
                    const DiscreteLinearization &alg) {
    // 1. the number of steps: the times 0, dt, ..., as MATLAB's colon
    const int steps =
        static_cast<int>(std::floor(problem.t_final / sys.time_step() + numerics::kStepCount));
    // 2. the input set
    const std::optional<Zonotope> U =
        priv_input_set(sys, problem.initial_set->center(), problem.input_set);
    // 3. the reach set, starting with the initial set
    ReachSet<S> R = aux_initial_sets(*problem.initial_set, sys.time_step(), sys.dim());
    // 4. the current set
    S X = *problem.initial_set;
    // 5. one linearized step after the other
    for (int k = 0; k < steps; ++k) {
        auto [next, error] = priv_lin_reach(sys, X, U, alg);
        X = std::move(next);
        R.time_point.push_back(X);
        R.error.push_back(std::move(error));
    }
    // 6. the reach set
    return R;
}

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
                       const DiscreteLinearization &alg, int64_t K, int64_t p, int64_t q,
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

ReachSet<> DiscreteLinearization::run(const NonlinearSysDT &sys,
                                      const ReachProblem<> &problem) const {
    // 1. the steps from the zonotope
    return aux_run(sys, problem, *this);
}

ReachSet<PolyZonotope> DiscreteLinearization::run(const NonlinearSysDT &sys,
                                                  const ReachProblem<PolyZonotope> &problem) const {
    // 1. the steps from the polynomial zonotope, which stays one
    return aux_run(sys, problem, *this);
}

ReachSet<> DiscreteLinearization::run(const NonlinearARX &sys,
                                      const ReachProblem<> &problem) const {
    // 1. the sizes: order, outputs, inputs, window
    const int64_t p = sys.order(), q = sys.output_dim(), m = sys.input_dim();
    // 2. the number of time points
    const int64_t K = priv_steps(sys.time_step(), problem.t_final) + 1;
    // 3. the state-space form [window; u(k-p..k-1)] and its initial set
    const NonlinearSysDT form = sys.state_space();
    const Zonotope R = aux_initial_state(problem, p, m);
    // 4. the given outputs, then one post per step
    return aux_outputs(form, R, problem, *this, K, p, q, m);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
