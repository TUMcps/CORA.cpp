// homogeneous_solution - the solution of x' = A x over one step, as CORA's homogeneousSolution
//
// The set at the end of the step is e^{A dt} X; the set over the step encloses X and that set and
// adds the curvature enlargement F X (see correction_matrix_state).
//
// Syntax:
//           HomogeneousSolution H = sys.homogeneous_solution(X, time_step, taylor_terms);
//
// Inputs:
//           X - initial set of the step (zonotope of the dimension of A)
//           time_step - step size, positive
//           taylor_terms - order of the series of F, at least 1
//
// Outputs:
//           H - time_point (Htp), time_interval (Hti) and state_curvature (C_state)
//
// See also: affine_solution, one_step, correction_matrix_state

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/homogeneousSolution.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_block.h"
#include "cont_dynamics/linear_sys/private/priv_steps.h"
#include "cont_dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/settings.h"

using namespace cora::sets;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

HomogeneousSolution LinearSys::homogeneous_solution(const Zonotope &X, double time_step,
                                                    int taylor_terms) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_step("homogeneous_solution", X, time_step, taylor_terms);
    }

    // 1. the powers of A
    TaylorLinSys taylor(A());
    // 2. the whole state is one block
    const BlockSets Xb{X};
    // 3. the solution of the homogeneous part
    BlockHomogeneous H =
        priv_homogeneous(*this, taylor, priv_one_block(dim()), Xb, time_step, taylor_terms);
    // 4. the enclosure of the step with the curvature
    const BlockSets Hti = priv_homogeneous_interval(Xb, H.time_point, H.state_curvature);
    // 5. the solution parts
    return {H.time_point[0], Hti[0], H.state_curvature[0]};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
