// consistent_initial_state - the algebraic variables y with g(x0, y, u0) = 0
//
// Newton's method on g in y from the guess y0: delta_y solves F delta_y = -g with F = dg/dy at the
// current y, and delta_y is added also when it is the last one, the first with a 2-norm below
// 1e-10. The helper of linearize is the same loop that stops before adding that step
// (newton_algebraic with add_last false). The loop stops after 100 steps with Error::not_converged.
//
// Raises Error::dimension_mismatch if x0 or y0 has another shape.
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

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlin_das_sys/private/priv_newton_proved.h"

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Tensor NonlinDASys::consistent_initial_state(const Tensor &x0, const Tensor &y0,
                                             const Tensor &u0) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_state(x0, y0);
    }

    // 1. Newton's method runs on columns
    const Tensor y =
        newton_algebraic(x0.expand_dims(-1), y0.expand_dims(-1), u0.expand_dims(-1), true)
            .squeeze(-1);
    // 2. while results are checked, a solution is proved to exist near the point
    const Tensor inputs = Tensor::concat({x0, u0}, 0);
    // 3. of the constraints alone
    priv_require_zero(priv_algebraic_system(*this), y, y.data(), inputs.data());
    return y;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
