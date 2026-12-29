// steady_state - the state and algebraic variables with f = 0 and g = 0
//
// Newton's method on the stacked system (f, g) in (x, y) at the input u0 from (x0, y0): the step
// solves [A C; D F] delta_z = -(f, g) at the current point, and it is added also when it is the
// last one, the first with a 2-norm below 1e-10. After 100 steps without convergence it raises
// Error::not_converged.
//
// Raises Error::dimension_mismatch if x0 or y0 has another shape.
//
// Syntax:
//           [x, y] = sys.steady_state(x0, y0, u0);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x0 - the start state (n)
//           y0 - the guess of the algebraic variables (p)
//           u0 - the input (m)
//
// Outputs:
//           x - the states at the steady state (n, 1)
//           y - the algebraic variables at the steady state (p, 1)
//
// See also: consistent_initial_state

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/steadyState.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "dynamics/nonlin_das_sys/private/priv_newton_proved.h"

#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The Newton step of the stacked system: the residual (f, g) and the matrix [A C; D F] at the
/// point give the change of the states and the algebraic variables, stacked.
Tensor aux_newton_step(const NonlinDASys &sys, const Tensor &x, const Tensor &y, const Tensor &u) {
    const Tensor k = sys.dynamics_columns(x, y, u), l = sys.constraints_columns(x, y, u);
    const auto [Jf, Jg] = sys.jacobian_columns(x, y, u);
    const Tensor M =
        Tensor::concat({Tensor::concat({Jf.x, Jf.y}, -1), Tensor::concat({Jg.x, Jg.y}, -1)}, -2);
    return M.solve(-Tensor::concat({k, l}, -2));
}

/// While results are checked, a steady state is proved to exist near the point of columns.
void aux_require_zero(const NonlinDASys &sys, const Tensor &x, const Tensor &y, const Tensor &u) {
    std::vector<double> z = x.data();
    const std::vector<double> algebraic = y.data();
    z.insert(z.end(), algebraic.begin(), algebraic.end());
    priv_require_zero(priv_dae_stacked(sys), x, z, u.data());
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> NonlinDASys::steady_state(const Tensor &x0, const Tensor &y0,
                                                    const Tensor &u0) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_state(x0, y0);
    }

    // 1. the iteration runs on columns: the states and the algebraic variables
    Tensor x = x0.expand_dims(-1), y = y0.expand_dims(-1);
    // 2. the input
    const Tensor u = u0.expand_dims(-1);
    // 3. Newton's method on the stacked system, until the step is small
    for (int i = 0; i < 100; ++i) {
        const Tensor delta_z = aux_newton_step(*this, x, y, u);
        x = x + delta_z.slice(-2, 0, n_);
        y = y + delta_z.slice(-2, n_, n_ + p_);
        if (delta_z.vector_norm(Tensor::Norm::two, -2).item() < numerics::kNewtonStep) {
            aux_require_zero(*this, x, y, u);
            return {x.squeeze(-1), y.squeeze(-1)};
        }
    }
    // 4. no convergence
    CORA_FAIL(Error::not_converged, "Newton's method did not converge in 100 steps");
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
