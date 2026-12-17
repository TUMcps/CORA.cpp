// jacobian - the Jacobians of a nonlinear reset at a point
//
// The derivatives of f are symbolic, taken once when the reset is built (Expr::diff), and are
// evaluated here: df/dx (q, n) and df/du (q, m), the latter (q, 0) for a reset without inputs.
//
// Syntax:
//           J = reset.jacobian(x);
//           J = reset.jacobian(x, u);
//
// Inputs:
//           reset - a nonlinear reset from n to q states, with m inputs
//           x - the point (n)
//           u - the input (m); optional, default: 0
//
// Outputs:
//           J - J.x the Jacobian in the states (q, n), J.u that in the inputs (q, m)
//
// See also: NonlinearReset, NonlinearReset::evaluate

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: hybridDynamics/@nonlinearReset/derivatives.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/hybrid_automaton/nonlinear_reset/nonlinear_reset.h"
#include "cora/global/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Jacobians NonlinearReset::jacobian(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. the input: u, or 0 (the one unused input of a reset without inputs)
    const Tensor ux = m_ > 0 && u ? *u : x.zeros_like({std::max<int64_t>(m_, 1)});
    // 2. the Jacobians of f as the output equation
    Jacobians J = sys_->output_equation().jacobian(x, ux);
    // 3. a reset without inputs has no columns in u
    if (m_ == 0) {
        J.u = J.u.slice(1, 0, 0);
    }
    // 4. the Jacobians
    return J;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
