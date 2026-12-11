// dynamics - the vector field f of a continuous-time system at points
//
// Evaluates f(x, u) at one point or at N points, by the class: the dynamics of a nonlinear system,
// A x + B u of a linear one. A system without a single vector field refuses it (a linear system of
// uncertain parameters, a differential-algebraic system, which has f(x, y, u)). Raises
// Error::dimension_mismatch if x or u has another shape, Error::not_supported for such a system.
//
// Syntax:
//           Tensor f = sys.dynamics(x);
//           Tensor f = sys.dynamics(x, u);
//
// Inputs:
//           sys - a continuous-time system with n states and m inputs
//           x - the states, N points (N, n) or one point (n)
//           u - the inputs, N rows (N, m) or one input (m) for all points; optional, none for a
//             system without inputs
//
// Outputs:
//           f - f(x, u), (N, n) for N points or (n) for one point
//
// See also: flow, NonlinearSys::dynamics_columns

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the vector field behind the flow of a hybrid automaton, which CORA calls in ode45

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/dynamics.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContDynamics::dynamics are wrong.
void aux_check_inputs(const Tensor &x, int64_t n, int64_t m, const std::optional<Tensor> &u) {
    if (!(x.defined() && (x.shape().size() == 1 || x.shape().size() == 2) &&
          x.shape().back() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "dynamics: the points must be rows (N, " + std::to_string(n) + ") or a vector (" +
                      std::to_string(n) + "), got " +
                      (x.defined() ? shape_text(x.shape()) : std::string("none")));
    }
    if (!(m == 0 || (u && u->defined() && (u->shape().size() == 1 || u->shape().size() == 2) &&
                     u->shape().back() == m))) {
        CORA_FAIL(Error::dimension_mismatch, "dynamics: the inputs must be rows (N, " +
                                                 std::to_string(m) + ") or a vector (" +
                                                 std::to_string(m) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContDynamics::dynamics(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, dim(), input_dim(), u);
    }

    // 1. the vector field of the class
    return dynamics_impl(x, u);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
