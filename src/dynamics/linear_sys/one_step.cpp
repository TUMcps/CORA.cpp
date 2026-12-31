// one_step - the reachable sets at the end of one step and over it, with both inputs
//
//           Rtp = e^{A dt} X + Pu + PU
//           Rti = enclose(X, e^{A dt} X + Pu) + F X + PU + G u
//
// The offset c of the system joins the constant input u. The homogeneous solution of X is shifted
// by the solution Pu of the constant input u and added to the solution PU of the time-varying input
// set U, whose center is moved into u first, as PU holds the earlier times of the step only if 0 is
// in U (see homogeneous_solution, particular_solution_constant, particular_solution_time_varying).
// F X and G u are the curvature enlargements of the state and of the input. The state space is one
// block; a single system. Raises Error::dimension_mismatch if X, U or u is not of dimension n;
// Error::wrong_value if time_step <= 0 or taylor_terms < 1; Error::not_supported if A is a batch of
// matrices or the system has a disturbance matrix E.
//
// Syntax:
//           OneStep s = sys.one_step(X, U, u, time_step, taylor_terms);
//
// Inputs:
//           sys - a linear system, A a single matrix (n, n)
//           X - the set at the start of the step, a zonotope of dimension n
//           U - the time-varying input set in the state space (n); the origin for none
//           u - the constant input in the state space (n)
//           time_step - the step size dt, positive
//           taylor_terms - the order of the Taylor series, at least 1
//
// Outputs:
//           s.time_point - the reachable set at the end of the step
//           s.time_interval - the reachable set over the step
//           s.homogeneous_time_point - the homogeneous solution with the constant input at the end
//             of the step
//           s.homogeneous_time_interval - the same over the step
//           s.time_varying - the solution PU of the time-varying input
//           s.constant - the solution Pu of the constant input at the end of the step
//           s.state_curvature - the curvature enlargement F X of the state
//           s.input_curvature - the curvature enlargement G u of the input
//
// See also: homogeneous_solution, particular_solution_time_varying, particular_solution_constant

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/oneStep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/linear_sys/private/priv_vectors.h"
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
    self.validate_step(X, time_step, taylor_terms);
    // the input set and the constant input live in the state space
    if (!(U.dim() == self.dim() && u.shape() == std::vector<int64_t>({self.dim()}))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "U must have the dimension " + std::to_string(self.dim()) + " and u the shape (" +
                      std::to_string(self.dim()) + "), got " + std::to_string(U.dim()) + " and " +
                      shape_text(u.shape()));
    }
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("it supports a single system, not a batch of matrices A"));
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
        priv_require_no_disturbance(*this);
    }

    // 1. sets of tensors enter as sets of vectors
    if (X.tensor_elements() || U.tensor_elements()) {
        return one_step(priv_vector(X), priv_vector(U), u, time_step, taylor_terms);
    }

    // 2. the powers of A, shared by the solutions
    TaylorLinSys taylor(A());
    // 3. the input set around 0, its center and the offset c part of the constant input
    const CenteredInput in = priv_center_input(U, c_ ? u + *c_ : u);
    // 4. the constant input as a point set
    const Zonotope point(*in.u, u.zeros_like({0, dim()}));
    // 5. the step on the one block
    BlockStep s = priv_one_step(*this, taylor, priv_one_block(dim()), X, *in.U, point, time_step,
                                taylor_terms);
    // 6. the parts of the step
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
