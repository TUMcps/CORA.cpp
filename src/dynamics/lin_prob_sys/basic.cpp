// basic - the operation that every system has, on the means
//
// Syntax:
//           Tensor dx = sys.dynamics(x, u);
//
// Inputs:
//           sys - a linear system driven by white noise
//           x - the points (N, n)
//           u - the inputs (N, m)
//
// Outputs:
//           dx - the flow A x + B u of the means, without the noise (N, n)
//
// See also: linear_sys

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linProbSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ========================================  dynamics  ======================================== //
// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

/// The right-hand side of the means.
Tensor LinProbSys::dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const {
    return linear_sys().dynamics(x, u);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
