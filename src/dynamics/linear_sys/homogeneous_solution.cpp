// homogeneous_solution - the solution of x' = A x over one step from a set
//
//           X(dt) = e^{A dt} X0
//
// The set at the end of the step is e^{A dt} X. The set over the step is the enclosure of X and the
// set at the end, plus the curvature enlargement F X (see correction_matrix_state). Raises
// Error::dimension_mismatch if X is not of dimension n, Error::wrong_value if time_step <= 0 or
// taylor_terms < 1.
//
// Syntax:
//           HomogeneousSolution H = sys.homogeneous_solution(X, time_step, taylor_terms);
//
// Inputs:
//           sys - a linear system
//           X - the set at the start of the step, a zonotope of dimension n
//           time_step - the step size dt, positive
//           taylor_terms - the order of the Taylor series of F, at least 1
//
// Outputs:
//           H - the solution of the step:
//             H.time_point - the set at the end of the step
//             H.time_interval - the set over the step
//             H.state_curvature - the curvature enlargement F X
//
// See also: affine_solution, one_step, correction_matrix_state

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/homogeneousSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_block.h"
#include "dynamics/linear_sys/private/priv_steps.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/linear_sys/private/priv_vectors.h"

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

HomogeneousSolution LinearSys::homogeneous_solution(const Zonotope &X, double time_step,
                                                    int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_step(X, time_step, taylor_terms);
    }

    // 1. sets of tensors enter as sets of vectors
    if (X.tensor_elements()) {
        return homogeneous_solution(priv_vector(X), time_step, taylor_terms);
    }

    // 2. the powers of A
    TaylorLinSys taylor(A());
    // 3. the whole state is one block
    const BlockSets Xb{X};
    // 4. the solution of the homogeneous part
    BlockHomogeneous H =
        priv_homogeneous(*this, taylor, priv_one_block(dim()), Xb, time_step, taylor_terms);
    // 5. the enclosure of the step with the curvature
    const BlockSets Hti = priv_homogeneous_interval(Xb, H.time_point, H.state_curvature);
    // 6. the solution parts
    return {H.time_point[0], Hti[0], H.state_curvature[0]};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
