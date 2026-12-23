// discrete_standard - the algorithm "standard" of LinearSysDT::reach
//
//           R(k+1) = A R(k) + B (U + u(k)) + c + E W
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

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       30-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/reach.m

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

/// The uncertain input of step k mapped by B, with the constant offset; none without input set.
template <class S>
std::optional<Zonotope> aux_input_of(const LinearSysDT &self, const ReachProblem<S> &problem,
                                     int64_t k) {
    if (!self.B()) {
        return std::nullopt;
    }
    const Tensor u =
        problem.input ? (problem.input->ndim() == 1 ? *problem.input
                                                    : problem.input->slice(0, k, k + 1).squeeze(0))
                      : self.B()->zeros_like(Shape{self.input_dim()});
    if (problem.input_set) {
        return (*problem.input_set + u).linear_map(*self.B());
    }
    return std::nullopt;
}

/// The set of the next step: the mapped set plus the input, the offset and the disturbance,
/// reduced.
template <class S>
S aux_next_set(const LinearSysDT &self, const S &X0, const ReachProblem<S> &problem, int64_t k,
               int order) {
    const int64_t m = self.input_dim();
    S X = X0.linear_map(self.A());
    if (const std::optional<Zonotope> U = aux_input_of(self, problem, k)) {
        X = X + *U;
    } else if (self.B() && problem.input) {
        // a nominal input without uncertainty is a translation
        const Tensor u = problem.input->ndim() == 1 ? *problem.input
                                                    : problem.input->slice(0, k, k + 1).squeeze(0);
        X = X + self.B()->matmul(u.reshape(Shape{m, 1})).reshape(Shape{self.dim()});
    }
    if (self.c()) {
        X = X + *self.c();
    }
    if (problem.disturbance_set) {
        X = X + problem.disturbance_set->linear_map(*self.E());
    }
    return X.reduce(order);
}

/// The reachable sets of `sys` from the initial set of `problem`, in its class S.
template <class S>
ReachSet<S> aux_run(const LinearSysDT &sys, const ReachProblem<S> &problem, int order) {
    // 1. the number of steps
    const int64_t steps = priv_steps(sys, problem.t_final);
    // 2. the reach set of the time points, with the sampling time
    ReachSet<S> R;
    R.time_step = sys.time_step();
    // 3. the current set
    S X = *problem.initial_set;
    // 4. the set of each step, then the one mapped to the next, which must be finite
    for (int64_t k = 0; k < steps; ++k) {
        R.time_point.push_back(X);
        X = aux_next_set(sys, X, problem, k, order);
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
