// particular_solution_constant - the set that a constant input u in U adds over one step
//
//           A^-1 (e^{A dt} - I) U     (A invertible)
//
// If A is invertible, the set at the end of the step is this product. Otherwise it is
// sum_{i=0}^{taylor_terms} A^i dt^(i+1)/(i+1)! U plus the box [-W, W] dt U of the remainder (see
// expm_remainder). The curvature enlargement is G U (see correction_matrix_input), and the set over
// the step is the hull of the origin and the set at the end, plus G U. If U is the origin, all
// three are the origin. A single system: invertibility is decided for one matrix.
//
// Syntax:
//           ConstantSolution P = sys.particular_solution_constant(U, time_step, taylor_terms);
//
// Inputs:
//           sys - a linear system, A a single matrix (n, n)
//           U - the input set in the state space, a zonotope of dimension n (a point for one input
//             vector)
//           time_step - the step size dt, positive
//           taylor_terms - the order of the series, at least 1
//
// Outputs:
//           P.time_point - the set at the end of the step
//           P.input_curvature - the curvature enlargement G U
//           P.time_interval - the set over the step
//
// Errors:
//           Error::dimension_mismatch - U is not of dimension n
//           Error::wrong_value - time_step <= 0 or taylor_terms < 1
//           Error::not_supported - A is a batch of matrices
//
// See also: particular_solution_time_varying, affine_solution, correction_matrix_input
//
// References: none (CORA cites only a thesis; no paper is confirmed to give its formula)

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/particularSolution_constant.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_block.h"
#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::particular_solution_constant are wrong.
void aux_check_inputs(const LinearSys &self, const Zonotope &U, double time_step,
                      int taylor_terms) {
    self.validate_step("particular_solution_constant", U, time_step, taylor_terms);
    if (!(self.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("particular_solution_constant: it supports a single system, not a "
                              "batch of matrices A"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConstantSolution LinearSys::particular_solution_constant(const Zonotope &U, double time_step,
                                                         int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, U, time_step, taylor_terms);
    }
    // 1. the powers of A
    TaylorLinSys taylor(A());
    // 2. the solution of the constant input on one block
    BlockConstant P =
        priv_particular_constant(*this, taylor, priv_one_block(dim()), U, time_step, taylor_terms);
    // 3. the solution parts
    return {P.time_point[0], P.input_curvature[0], P.time_interval[0]};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
