// reach - the reachable states of x(k+1) = A x + B u + c + E w, for every u and w of the sets
//
//           R(k+1) = A R(k) + B (U + u(k)) + c + E W
//
// The sets are reduced to zonotope_order times n generators by Girard's method after each step. The
// initial set is the set of the initial states; U is the deviation of the input from the nominal
// input problem.input and W the disturbance. The outputs are not computed: output_set maps the sets
// of the states to outputs. Raises Error::dimension_mismatch if a set or the input does not fit n,
// m or r; Error::wrong_value if t_final <= 0 or an option is invalid; Error::not_supported if the
// problem sets a field that a discrete-time system does not use.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg);
//           ReachSet<> R = sys.reach(problem, custom);
//
// Inputs:
//           sys - a linear discrete-time system
//           problem - the problem:
//             initial_set - the set of the initial states, a zonotope of dimension n (required)
//             input_set - the set U (needs B), a zonotope of dimension m; default: none
//             disturbance_set - the set W (needs E), a zonotope of dimension r; default: none
//             input - the nominal input, (m) or one row per step (K, m); default: zero
//             t_final - the time horizon, positive
//           alg - alg::DiscreteStandard with its zonotope_order
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           R.time_point - the sets of the states at the times k dt, k = 0..t_final / dt
//           R.time_step - the sampling time
//
// See also: output_set, simulate
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Reach set computation and control synthesis for
//        discrete-time dynamical systems with disturbances", Automatica 47(7), 2011, pp. 1414-1426.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/custom.h"
#include "cora/cont_dynamics/algorithms/discrete_standard.h"
#include "cora/cont_dynamics/algorithms/linear_discrete_reach.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The uncertain input of step k mapped by B, with the constant offset; none without input set.
std::optional<Zonotope> aux_input_of(const LinearSysDT &self, const ReachProblem<> &problem,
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
Zonotope aux_next_set(const LinearSysDT &self, const Zonotope &X0, const ReachProblem<> &problem,
                      int64_t k, int order) {
    const int64_t m = self.input_dim();
    Zonotope X = X0.linear_map(self.A());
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


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSysDT::reach are wrong.
template <class Alg>
void aux_check_inputs(const LinearSysDT &self, const ReachProblem<> &problem,
                      const std::optional<Tensor> &B, const std::optional<Tensor> &E,
                      const Alg &alg) {
    validate_options(alg);
    // the fields the system uses, then the sets of the states, the inputs and the disturbance
    reject_unused("reach", problem, Uses::disturbance_set | Uses::noise_set | Uses::input);
    if (!(problem.initial_set && problem.initial_set->dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: the initial set of the states is required"));
    }
    if (!(!problem.input_set || (B && problem.input_set->dim() == self.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: U needs B and the input dimension"));
    }
    if (!(!problem.disturbance_set ||
          (E && problem.disturbance_set->dim() == self.disturbance_dim()))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("reach: W needs E and its dimension"));
    }
    // the horizon and the options of the algorithm
    if (!(problem.t_final > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("reach: t_final must be positive"));
    }
    // the nominal input has one row per step
    const int64_t m = self.input_dim(), steps = priv_steps(self, problem.t_final, "reach");
    if (!(!problem.input || (problem.input->shape().back() == m &&
                             (problem.input->ndim() == 1 || problem.input->shape()[0] >= steps)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("reach: input must be (m) or one row per step"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> LinearSysDT::reach(const ReachProblem<> &problem,
                              const alg::LinearDiscreteReach &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, B_, E_, alg);
    }

    // 1. the order to which the sets are reduced
    const int order = std::get<alg::DiscreteStandard>(alg).zonotope_order;
    // 2. the number of steps
    const int64_t steps = priv_steps(*this, problem.t_final, "reach");
    // 3. the reach set of the time points
    ReachSet<> R;
    // 4. its time step
    R.time_step = time_step_;
    // 5. the current set
    Zonotope X = *problem.initial_set;
    // 6. the set of each step, then the one mapped to the next
    for (int64_t k = 0; k < steps; ++k) {
        R.time_point.push_back(X);
        X = aux_next_set(*this, X, problem, k, order);
    }
    // 7. the set after the last step
    R.time_point.push_back(X);
    // 8. the reach set
    return R;
}


// An algorithm of one's own -----------------------------------------------------------------------

ReachSet<>
LinearSysDT::reach(const ReachProblem<> &problem,
                   const alg::CustomOf<ReachSet<>, LinearSysDT, ReachProblem<>> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, B_, E_, alg);
    }

    // 1. the reachable sets, computed by the algorithm of the user
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
