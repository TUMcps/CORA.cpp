// flow - the state of a continuous-time system after a time under a constant input
//
// One step of length tau from x. The classical Runge-Kutta method steps x' = f(x, u) + offset, with
// f the dynamics of the class; a class with a closed form (a linear system: the matrix exponential)
// gives the exact state instead, and a system without a single vector field refuses it with
// Error::not_supported. Raises Error::dimension_mismatch if x is not a vector (n).
//
// Syntax:
//           Tensor x1 = sys.flow(x, u, tau);
//           Tensor x1 = sys.flow(x, u, tau, offset);
//
// Inputs:
//           sys - a continuous-time system with n states
//           x - the state (n)
//           u - the constant input (m); none: no input
//           tau - the time, any number
//           offset - the constant offset of the vector field (n), as a location of a hybrid
//             automaton has one; optional, default: none
//
// Outputs:
//           x1 - the state at the time tau (n)
//
// See also: dynamics, simulate

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the steps behind CORA's simulate of a location (ode45 there)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContDynamics::flow are wrong.
void aux_check_inputs(const ContDynamics &self, const Tensor &x) {
    if (!(x.defined() && x.shape().size() == 1 && x.shape()[0] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "flow: the state must be a vector (" + std::to_string(self.dim()) + "), got " +
                      (x.defined() ? shape_text(x.shape()) : std::string("none")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContDynamics::flow(const Tensor &x, const std::optional<Tensor> &u, double tau,
                          const Tensor &offset) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, x);
    }

    // 1. the flow of the class
    return flow_impl(x, u, tau, offset);
}

// The Runge-Kutta step ----------------------------------------------------------------------------

Tensor ContDynamics::flow_impl(const Tensor &x, const std::optional<Tensor> &u, double tau,
                               const Tensor &offset) const {
    // 1. the vector field with its offset
    const auto f = [&](const Tensor &z) {
        return offset.defined() ? dynamics(z, u) + offset : dynamics(z, u);
    };
    // 2. the four stages of the classical Runge-Kutta method
    const Tensor k1 = f(x), k2 = f(x + k1 * (tau / 2)), k3 = f(x + k2 * (tau / 2));
    const Tensor k4 = f(x + k3 * tau);
    // 3. the weighted mean of the stages
    return x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (tau / 6);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
