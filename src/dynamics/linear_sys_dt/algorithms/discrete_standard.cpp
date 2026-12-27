// discrete_standard - the algorithm "standard" of LinearSysDT::reach
//
//           R(k+1) = A R(k) + (B (U + u(k)) + E W + c)
//
// The sets are reduced to zonotope_order times n generators by Girard's method after each step. The
// initial set is the set of the initial states; U is the deviation of the input from the nominal
// input problem.input and W the disturbance. The sets are at the sampling times only: no set
// covers a step, so the algorithm computes its result with run. The sets keep the class of the
// initial set, a zonotope or a polynomial zonotope.
//
// Syntax:
//           ReachSet<> R = alg.run(sys, problem);
//           ReachSet<PolyZonotope> R = alg.run(sys, problem);
//
// Inputs:
//           sys - a linear discrete-time system
//           problem - initial_set (a Zonotope or a PolyZonotope), input_set, disturbance_set, input
//             and t_final
//
// Outputs:
//           R.time_point - the sets of the states at the times k dt, k = 0..t_final / dt
//           R.time_step - the sampling time
//
// See also: discrete_standard.h, LinearSysDT::reach
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Reach set computation and control synthesis for
//        discrete-time dynamical systems with disturbances", Automatica 47(7), 2011, pp. 1414-1426.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5, Claude Opus 5.6
// Written:       30-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/reach.m
// CORA: contDynamics/@linearSysDT/post.m
// CORALean: ContDynamics/LinearSysDT/Operations/Reach.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <cstdint>
#include <optional>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The nominal input of step k (m); none if the problem has none.
template <class S>
std::optional<Tensor> aux_nominal_input(const ReachProblem<S> &problem, int64_t k) {
    if (!problem.input || problem.input->ndim() == 1) {
        return problem.input;
    }
    return problem.input->slice(0, k, k + 1).squeeze(0);
}

/// The sum of two sets, either of them absent.
void aux_add(std::optional<Zonotope> &sum, const Zonotope &Z) { sum = sum ? sum->plus(Z) : Z; }

/// The input of the states in step k as one set, B (U + u(k)) + E W + c; none if all are absent.
template <class S>
std::optional<Zonotope> aux_input(const LinearSysDT &sys, const ReachProblem<S> &problem,
                                  int64_t k) {
    const auto point = [&](const Tensor &x) {
        return Zonotope(x, sys.A().zeros_like({0, x.shape()[0]}));
    };
    std::optional<Zonotope> sum;
    // the input, a point without an input set
    const std::optional<Tensor> u = aux_nominal_input(problem, k);
    if (sys.B() && (problem.input_set || u)) {
        const Zonotope U = !problem.input_set ? point(*u)
                           : u                ? *problem.input_set + *u
                                              : *problem.input_set;
        sum = U.linear_map(*sys.B());
    }
    // the disturbance and the offset
    if (problem.disturbance_set) {
        aux_add(sum, problem.disturbance_set->linear_map(*sys.E()));
    }
    if (sys.c()) {
        aux_add(sum, point(*sys.c()));
    }
    return sum;
}

/// The reachable sets of `sys` from the initial set of `problem`, in its class S.
template <class S>
ReachSet<S> aux_run(const LinearSysDT &sys, const ReachProblem<S> &problem, int order) {
    // 1. the number of steps
    const int64_t steps = priv_steps(sys, problem.t_final);
    // 2. the reach set of the time points, with the sampling time
    ReachSet<S> R;
    R.time_step = sys.time_step();
    // 3. the current set, and the input, the same set in every step unless it has a row per step
    S X = *problem.initial_set;
    const bool varying = problem.input && problem.input->ndim() > 1;
    std::optional<Zonotope> U = aux_input(sys, problem, 0);
    // 4. the set of each step, then the one mapped to the next, which must be finite
    for (int64_t k = 0; k < steps; ++k) {
        R.time_point.push_back(X);
        U = varying && k > 0 ? aux_input(sys, problem, k) : U;
        X = X.linear_map(sys.A());
        X = (U ? X + *U : X).reduce(order);
        priv_check_finite_discrete(X);
    }
    // 5. the set after the last step
    R.time_point.push_back(X);
    // 6. the reach set
    return R;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> DiscreteStandard::run(const LinearSysDT &sys, const ReachProblem<> &problem) const {
    // 1. the steps from the zonotope
    return aux_run(sys, problem, zonotope_order);
}

ReachSet<PolyZonotope> DiscreteStandard::run(const LinearSysDT &sys,
                                             const ReachProblem<PolyZonotope> &problem) const {
    // 1. the steps from the polynomial zonotope, which stays one
    return aux_run(sys, problem, zonotope_order);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
