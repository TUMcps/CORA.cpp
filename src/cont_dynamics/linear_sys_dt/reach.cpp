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
//           ReachSet<> R = sys.reach(problem, name);
//           ReachSet<> R = sys.reach(problem, name, options);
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
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cora/cont_dynamics/algorithms/algorithm.h"
#include "cora/cont_dynamics/algorithms/discrete_standard.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of LinearSysDT::reach are wrong.
void aux_check_inputs(const LinearSysDT &self, const ReachProblem<> &problem,
                      const std::optional<Tensor> &B, const std::optional<Tensor> &E,
                      const alg::ReachOf<LinearSysDT> &alg) {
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
                              const alg::ReachOf<LinearSysDT> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, B_, E_, alg);
    }

    // 1. the reachable sets, computed by the algorithm
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
