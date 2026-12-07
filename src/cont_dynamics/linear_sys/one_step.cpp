// one_step - one step of reach from a set, as CORA's oneStep
//
// The reachable sets at the end of the step and over it, from X with the time-varying input
// set U and the constant input u: the homogeneous solution shifted by the constant input, plus
// the time-varying input solution and the two curvatures. A building block of every reach
// algorithm.
//
// Syntax:
//           OneStep s = sys.one_step(X, U, u, time_step, taylor_terms);
//
// Inputs:
//           X - initial set of the step (zonotope of the dimension of A)
//           U - input set in the state space, centered (zonotope; the origin for none)
//           u - constant input in the state space (n)
//           time_step - step size, positive
//           taylor_terms - order of the series, at least 1
//
// Outputs:
//           s - time_point (Rtp), time_interval (Rti) and the parts they are made of
//
// See also: homogeneous_solution, particular_solution_time_varying, particular_solution_constant

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/oneStep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_block.h"
#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::one_step are wrong.
void aux_check_inputs(const LinearSys &self, const Zonotope &X, const Zonotope &U, const Tensor &u,
                      double time_step, int taylor_terms) {
    self.validate_step("one_step", X, time_step, taylor_terms);
    // the input set and the constant input live in the state space
    if (!(U.dim() == self.dim() && u.shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "one_step: U must have the dimension " + std::to_string(self.dim()) +
                      " and u the shape (" + std::to_string(self.dim()) + "), got " +
                      std::to_string(U.dim()) + " and " + shape_text(u.shape()));
    }
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("one_step: it supports a single system, not a batch of matrices A"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

OneStep LinearSys::one_step(const Zonotope &X, const Zonotope &U, const Tensor &u, double time_step,
                            int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, X, U, u, time_step, taylor_terms);
    }
    // 1. the powers of A, shared by the solutions
    TaylorLinSys taylor(A());
    // 2. the constant input as a point set
    const Zonotope point(u, u.zeros_like({0, dim()}));
    // 3. the step on the one block
    BlockStep s =
        priv_one_step(*this, taylor, priv_one_block(dim()), X, U, point, time_step, taylor_terms);
    // 4. the parts of the step
    return {s.time_point[0],
            s.time_interval[0],
            s.homogeneous_time_point[0],
            s.homogeneous_time_interval[0],
            s.time_varying[0],
            s.constant[0],
            s.state_curvature[0],
            s.input_curvature[0]};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
