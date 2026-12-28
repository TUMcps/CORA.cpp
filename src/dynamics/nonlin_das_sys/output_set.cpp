// output_set - the outputs of the reachable sets of a differential-algebraic system
//
//           Z_k = {h(x, y, u) | x in R_k, y in the algebraic variables of step k, u in U + u_trans}
//
// The output equation is linearized at the centers of each set, of the algebraic variables and of
// the inputs, all of which move the output, and the Lagrange remainder encloses the rest. The
// algebraic variables are those over the step: at a time point, of the step that ends there (of the
// first step at the start). A system without an output equation has its states as outputs.
//
// Syntax:
//           ReachSet<> Z = sys.output_set(R, problem);
//           ReachSet<> Z = sys.output_set(R, problem, alg);
//
// Inputs:
//           sys - a differential-algebraic system with the output equation h of r components
//           R - the reachable sets of sys by reach, with the algebraic variables
//           problem - the reach problem: input_set and input, one vector (m) or a row per step
//           alg - tensor_order_output and compute_output_set are used; optional, default: 2, true
//
// Outputs:
//           Z - the output sets (r) over the steps and at the time points, on the times of R
//
// Guarantee: outer
//
// See also: reach, NonlinParamSys::output_set

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/outputSet.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/algorithms/discrete_linearization.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlinear_sys/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The set of the inputs in step k; none for a system without inputs.
std::optional<Zonotope> aux_inputs(const ReachProblem<> &problem, const Tensor &like, int64_t m,
                                   int k) {
    if (m == 0) {
        return std::nullopt;
    }
    const Tensor u = priv_dae_input(problem, like, m, k);
    return problem.input_set ? *problem.input_set + u : Zonotope(u, u.zeros_like({0, m}));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::output_set are wrong.
void aux_check_inputs(const NonlinDASys &self, const ReachSet<> &R, const ReachProblem<> &problem,
                      const alg::DiscreteLinearization &alg) {
    validate_options(alg);
    if (R.algebraic.empty() || R.algebraic.size() != R.time_interval.size()) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the reachable set needs the algebraic variables of every step"));
    }
    if (problem.input_set && problem.input_set->dim() != self.input_dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the input_set must be a set of the " +
                                                 std::to_string(self.input_dim()) + " inputs");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReachSet<> NonlinDASys::output_set(const ReachSet<> &R, const ReachProblem<> &problem,
                                   const alg::DiscreteLinearization &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, problem, alg);
    }

    // 1. without an output equation the outputs are the states, as without compute_output_set
    if (!output_ || !alg.compute_output_set) {
        return R;
    }
    // 2. the outputs of a set of step k
    const auto outputs = [&](const Zonotope &X, std::size_t k) {
        return priv_equation_set(*output_, X.cart_prod(R.algebraic[k]),
                                 aux_inputs(problem, X.center(), m_, int(k)),
                                 alg.tensor_order_output);
    };
    // 3. the result has the times of R
    ReachSet<> Z = R;
    // 4. over the steps
    for (std::size_t k = 0; k < Z.time_interval.size(); ++k) {
        Z.time_interval[k] = outputs(R.time_interval[k], k);
    }
    // 5. at the time points, those of the step before
    for (std::size_t k = 0; k < Z.time_point.size(); ++k) {
        Z.time_point[k] = outputs(R.time_point[k], std::max<std::size_t>(k, 1) - 1);
    }
    // 6. the output sets
    return Z;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
