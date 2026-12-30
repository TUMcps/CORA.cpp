// linearize - the affine system that replaces a nonlinear system over one step
//
// The expansion point is the center c of R moved by half a step along the flow,
//
//           x* = c + f(c, u*) dt/2,   u* = the center of U (0 without U),
//
// and over the step the system is x' = A (x - x*) + f(x*, u*) + B (u - u*), with A and B the
// Jacobians at (x*, u*). The result is the linear system x' = A x whose input u(t) lies in the
// zonotope B (U - u*) without its center, plus the constant f(x*, u*) and that center. The
// linearization error is not part of it; reach adds it.
//
// While linear programs are checked (linprog_check, "auto": on the lean backend), f(x*, u*), A and
// B are refused unless they are proven near the exact ones (priv_linearize_distance).
//
// Raises Error::not_supported if R is no single zonotope of dimension n, or U is given for a system
// without inputs; Error::dimension_mismatch if U is no single zonotope of dimension m;
// Error::wrong_value if time_step is not positive and finite; Error::not_supported for a refused
// linearization.
//
// Syntax:
//           lin = sys.linearize(R, U, time_step);
//
// Inputs:
//           sys - a nonlinear system with n states and m inputs
//           R - the set at the start of the step, one zonotope of dimension n
//           U - the set of the inputs, one zonotope of dimension m; none: the input 0
//           time_step - the step size, positive and finite
//
// Outputs:
//           lin - the expansion point x_star (n) and input u_star (m), f0 = f(x*, u*) (n), the
//             linear system sys with x' = A x and B = I, the input set U = B (U - u*) without its
//             center, and the constant input u_const = f0 plus that center (n)
//
// See also: reach, init_reach, jacobian

// Authors:       Claude Opus 5.5
// Written:       09-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/linearize.m
// CORALean: ContDynamics/NonlinearSys/Operations/LinearizeDistanceFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_linearize_distance.h"

#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::linearize are wrong.
void aux_check_inputs(const NonlinearSys &self, const Zonotope &R, const std::optional<Zonotope> &U,
                      double time_step) {
    self.validate_sets(R, U);
    if (!(time_step > 0 && time_step < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "time_step must be positive and finite, got " + std::to_string(time_step));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Linearized NonlinearSys::linearize(const Zonotope &R, const std::optional<Zonotope> &U,
                                   double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, R, U, time_step);
    }
    // 1. the affine system around the center
    Linearized lin = linearize_impl(R.center(), U, time_step);
    // 2. its value and Jacobians against the exact ones, while answers are checked
    priv_check_linearized(*this, lin);
    return lin;
}

Linearized NonlinearSys::linearize_impl(const Tensor &center, const std::optional<Zonotope> &U,
                                        double time_step) const {
    // 1. the input at the expansion point: the center of the input set
    const std::optional<Tensor> u_star =
        m_ == 0 ? std::nullopt : std::optional<Tensor>(U ? U->center() : center.zeros_like({m_}));
    // 2. the point as a column: the computation runs on columns
    const Tensor c_col = center.expand_dims(-1);
    // 3. the input as a column
    const std::optional<Tensor> u_col =
        u_star ? std::optional<Tensor>(u_star->expand_dims(-1)) : std::nullopt;
    // 4. the expansion point: the center half a step on
    const Tensor x_col = c_col + dynamics_columns(c_col, u_col) * (0.5 * time_step);
    // 5. the dynamics there
    const Tensor f0 = dynamics_columns(x_col, u_col).squeeze(-1);
    // 6. the Jacobians there
    const Jacobians J = jacobian_columns(x_col, u_col);
    // 7. the input of the affine system: B (U - u*) around its center, and the constant part
    const Zonotope BU = m_ > 0 && U ? (*U - *u_star).linear_map(J.u)
                                    : Zonotope(center.zeros_like({n_}), center.zeros_like({0, n_}));
    // 8. the center of the input
    const Tensor &u_center = BU.center();
    // 9. the affine system
    return {x_col.squeeze(-1),
            u_star ? *u_star : center.zeros_like({0}),
            f0,
            LinearSys(J.x),
            BU - u_center,
            f0 + u_center};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
