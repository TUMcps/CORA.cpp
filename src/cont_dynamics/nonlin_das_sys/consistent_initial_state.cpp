// consistent_initial_state - the algebraic variables y with g(x0, y, u0) = 0
//
// Newton's method on g in y from the guess y0: delta_y solves F delta_y = -g with F = dg/dy at the
// current y, and delta_y is added also when it is the last one, the first with a 2-norm below
// 1e-10. The helper of linearize is the same loop that stops before adding that step
// (newton_algebraic with add_last false). The loop stops after 100 steps with Error::not_converged.
//
// Error::dimension_mismatch is raised if x0 or y0 has another shape (with input checks on).
//
// Syntax:
//           y = sys.consistent_initial_state(x0, y0, u0);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x0 - the state (n)
//           y0 - the guess of the algebraic variables (p)
//           u0 - the input (m)
//
// Outputs:
//           y - the algebraic variables after the last Newton step (p)
//
// See also: steady_state, linearize

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/consistentInitialState.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Tensor NonlinDASys::consistent_initial_state(const Tensor &x0, const Tensor &y0,
                                             const Tensor &u0) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_state("consistent_initial_state", x0, y0);
    }

    // 1. Newton's method runs on columns
    return newton_algebraic(x0.expand_dims(-1), y0.expand_dims(-1), u0.expand_dims(-1), true)
        .squeeze(-1);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
