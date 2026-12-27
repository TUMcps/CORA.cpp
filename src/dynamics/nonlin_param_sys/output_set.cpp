// output_set - the outputs of the reachable sets of a system with uncertain parameters
//
//           Y_k = {g(x, u, p) | x in R_k, u in U, p in P}
//
// The output equation is linearized at the centers of each set, the inputs and the parameters, and
// the Lagrange remainder of the order of the algorithm encloses the rest. A system without an
// output equation has its states as outputs.
//
// Syntax:
//           ReachSet<> Y = sys.output_set(R, problem);
//           ReachSet<> Y = sys.output_set(R, problem, alg);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs, q parameters and r outputs
//           R - the reachable sets of sys, zonotopes (n)
//           problem - the reach problem: input_set (m) and parameter_set (q) are used
//           alg - tensor_order_output and compute_output_set are used; optional, default: 2, true
//
// Outputs:
//           Y - the output sets (r) over the steps and at the time points, on the times of R
//
// Guarantee: outer
//
// See also: reach, NonlinearSysDT::output_set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@contDynamics/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_param_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set U x P of the inputs and the parameters, U the origin without an input set.
Zonotope aux_inputs(const Zonotope &like, const ReachProblem<> &problem, int64_t m) {
    const Zonotope P = problem.parameter_set->zonotope();
    if (m == 0) {
        return P;
    }
    const Tensor &c = like.center();
    const Zonotope U =
        problem.input_set ? *problem.input_set : Zonotope(c.zeros_like({m}), c.zeros_like({0, m}));
    return U.cart_prod(P);
}

/// Replaces each set of the states by the set of its outputs for the inputs and parameters V.
void aux_outputs(const NonlinearSys &output, const Zonotope &V, int tensor_order,
                 std::vector<Zonotope> &sets) {
    for (Zonotope &S : sets) {
        S = priv_equation_set(output, S, V, tensor_order);
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinParamSys::output_set are wrong.
void aux_check_inputs(const NonlinParamSys &self, const ReachSet<> &R,
                      const ReachProblem<> &problem, const alg::DiscreteLinearization &alg) {
    validate_options(alg);
    priv_check_parameter_set(problem.parameter_set, self.param_dim(), false);
    if (R.time_point.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("the reachable set has no time points"));
    }
    if (problem.input_set && problem.input_set->dim() != self.input_dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the input_set must be a set of the " +
                                                 std::to_string(self.input_dim()) + " inputs");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> NonlinParamSys::output_set(const ReachSet<> &R, const ReachProblem<> &problem,
                                      const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, problem, alg);
    }

    // 1. without an output equation the outputs are the states, as without compute_output_set
    if (!g_ || !alg.compute_output_set) {
        return R;
    }
    // 2. the output equation with the inputs (u, p)
    const NonlinearSys output(priv_joint(g_, m_), n_, m_ + q_, r_);
    const Zonotope V = aux_inputs(R.time_point.front(), problem, m_);
    // 3. the outputs of the sets over the steps and at the time points
    ReachSet<> Y = R;
    aux_outputs(output, V, alg.tensor_order_output, Y.time_interval);
    aux_outputs(output, V, alg.tensor_order_output, Y.time_point);
    // 4. the output sets
    return Y;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
