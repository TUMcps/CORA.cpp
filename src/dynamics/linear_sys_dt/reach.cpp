// reach - the reachable states of x(k+1) = A x + B u + c + E w, for every u and w of the sets
//
//           R(k+1) = A R(k) + B (U + u(k)) + c + E W
//
// The sets are reduced to zonotope_order times n generators by Girard's method after each step. The
// initial set is the set of the initial states; U is the deviation of the input from the nominal
// input problem.input and W the disturbance. The outputs are not computed: output_set maps the sets
// of the states to outputs. Raises Error::dimension_mismatch if a set or the input does not fit n,
// m or r; Error::wrong_value if t_final <= 0 or an option is invalid; Error::not_supported if the
// problem sets a field that a discrete-time system does not use. The sets keep the class of the
// initial set: a polynomial zonotope stays one through every step.
//
// Syntax:
//           ReachSet<> R = sys.reach(problem, alg);
//           ReachSet<> R = sys.reach(problem, name);
//           ReachSet<> R = sys.reach(problem, name, options);
//           ReachSet<PolyZonotope> pR = sys.reach(poly_problem, alg);
//           ReachSet<PolyZonotope> pR = sys.reach(poly_problem, name, options);
//
// Inputs:
//           sys - a linear discrete-time system
//           problem - the problem:
//             initial_set - the set of the initial states, a zonotope of dimension n (required)
//             input_set - the set U (needs B), a zonotope of dimension m; default: none
//             disturbance_set - the set W (needs E), a zonotope of dimension r; default: none
//             input - the nominal input, (m) or one row per step (K, m); default: zero
//             t_final - the time horizon, positive
//           poly_problem - the same with initial_set a polynomial zonotope of dimension n
//           alg - alg::DiscreteStandard with its zonotope_order
//
// Outputs:
//           R.time_point - the sets of the states at the times k dt, k = 0..t_final / dt
//           R.time_step - the sampling time
//           pR - the same, time_point[k] polynomial zonotopes
//
// See also: output_set, simulate
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Reach set computation and control synthesis for
//        discrete-time dynamical systems with disturbances", Automatica 47(7), 2011, pp. 1414-1426.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       30-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/reach.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/discrete_standard.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_vectors.h"
#include "dynamics/linear_sys_dt/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the inputs of LinearSysDT::reach are wrong.
template <class S>
void aux_check_inputs(const LinearSysDT &self, const ReachProblem<S> &problem,
                      const std::optional<Tensor> &B, const std::optional<Tensor> &E,
                      const alg::ReachOf<LinearSysDT, S> &alg) {
    validate_options(alg);
    // the fields the system uses, then the sets of the states, the inputs and the disturbance
    reject_unused(problem, Uses::disturbance_set | Uses::noise_set | Uses::input);
    if (!(problem.initial_set && problem.initial_set->dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("the initial set of the states is required"));
    }
    if (!(!problem.input_set ||
          ((B || self.D()) && problem.input_set->dim() == self.input_dim()))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("U needs B or D and the input dimension"));
    }
    if (!(!problem.disturbance_set ||
          (E && problem.disturbance_set->dim() == self.disturbance_dim()))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("W needs the matrix E and its dimension"));
    }
    // the horizon and the options of the algorithm
    if (!(problem.t_final > 0)) {
        CORA_FAIL(Error::wrong_value, std::string("t_final must be positive"));
    }
    // the nominal input has one row per step
    const int64_t m = self.input_dim(), steps = priv_steps(self, problem.t_final);
    if (!(!problem.input || (problem.input->shape().back() == m &&
                             (problem.input->ndim() == 1 || problem.input->shape()[0] >= steps)))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("input must be (m) or one row per step"));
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

    // 1. sets of tensors enter as sets of vectors
    if (const auto flat = priv_vectors(problem)) {
        return reach(*flat, alg);
    }

    // 2. the reachable sets, computed by the algorithm
    return alg.run(*this, problem);
}

template <>
ReachSet<PolyZonotope>
LinearSysDT::reach(const ReachProblem<PolyZonotope> &problem,
                   const alg::ReachOf<LinearSysDT, PolyZonotope> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, B_, E_, alg);
    }

    // 1. sets of tensors enter as sets of vectors
    if (const auto flat = priv_vectors(problem)) {
        return reach(*flat, alg);
    }

    // 2. the reachable polynomial zonotopes, computed by the algorithm
    return alg.run(*this, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
