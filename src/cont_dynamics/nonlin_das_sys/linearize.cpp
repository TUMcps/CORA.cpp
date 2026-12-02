// linearize - the affine system of a step with y eliminated, as CORA's priv_linearize
//
// f and g are expanded at the point (x*, y*, u*): x* is the state half a step along the flow, y*
// the algebraic variables consistent with it (Newton from the guess), u* the center of the input
// set plus the constant input. Solving the linearized g for y puts the algebraic part into the
// state equation: x' = f0 + A_lin (x - x*) + B_lin (u - u*) with A_lin = A - C F^-1 D,
// B_lin = B - C F^-1 E and f0 = f - C F^-1 g [Althoff, Krogh, TAC 2014, Eqs. 13-15].
//
// Syntax:
//           DaeLinearized lin = sys.linearize(x0, y0, U, u_trans, time_step);
//
// Inputs:
//           x0, y0 - the center of the set and a guess of y there, U - the input set (optional),
//           u_trans - the constant input (m), time_step - the step size
//
// Outputs:
//           lin - the expansion point, the blocks that the error needs, the affine system
//
// See also: consistent_initial_state, reach

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/private/priv_linearize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::linearize are wrong.
void aux_check_inputs(double time_step, const std::optional<Zonotope> &U, int64_t m) {
    if (!(time_step > 0 && time_step < 1e300))
        CORA_FAIL(Error::wrong_value, "linearize: time_step must be positive and finite, got " +
                                          std::to_string(time_step));
    if (!(!U || m > 0))
        CORA_FAIL(Error::not_supported,
                  std::string("linearize: the system has no inputs; leave U empty"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

DaeLinearized NonlinDASys::linearize(const Tensor &x0, const Tensor &y0,
                                     const std::optional<Zonotope> &U, const Tensor &u_trans,
                                     double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(time_step, U, m_);

    // the expansion point: the input's center, the state half a step on, y consistent with it
    const Tensor u_center = U ? U->center() : x0.zeros_like({m_});
    const Tensor u_star = u_center + u_trans;
    // the computation runs on CORA's columns
    const Tensor x_col = x0.expand_dims(-1), u_col = u_star.expand_dims(-1);
    const Tensor x_star =
        x_col + dynamics_columns(x_col, y0.expand_dims(-1), u_col) * (0.5 * time_step);
    const Tensor y_star = newton_algebraic(x_star, y0.expand_dims(-1), u_col, false);
    // the blocks of the Jacobian and the residuals there
    const Tensor f0_dyn = dynamics_columns(x_star, y_star, u_col);
    const Tensor g0 = constraints_columns(x_star, y_star, u_col);
    const auto [Jf, Jg] = jacobian_columns(x_star, y_star, u_col);
    // eliminating y: A_lin = A - C F^-1 D, B_lin = B - C F^-1 E, f0 = f - C F^-1 g
    const Tensor F_inv = Jg.y.pinv();
    const Tensor CF_inv = Jf.y.matmul(F_inv);
    const Tensor f0 = f0_dyn - CF_inv.matmul(g0);
    const Tensor A_lin = Jf.x - CF_inv.matmul(Jg.x);
    const Tensor B_lin = Jf.u - CF_inv.matmul(Jg.u);
    // the input of the affine system: B_lin (U - center), the constant part in u_const
    Zonotope BU = Zonotope(x0.zeros_like({n_}), x0.zeros_like({0, n_}));
    if (m_ > 0 && U) BU = (*U - u_center).linear_map(B_lin);
    return {Linearized{x_star.squeeze(-1), u_star, f0_dyn.squeeze(-1), LinearSys(A_lin), BU,
                       f0.squeeze(-1)},
            y_star.squeeze(-1),
            g0.squeeze(-1),
            Jg.x,
            Jg.u,
            F_inv,
            CF_inv};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
