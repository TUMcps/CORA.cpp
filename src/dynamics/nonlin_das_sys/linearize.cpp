// linearize - the affine system of a step of a differential-algebraic system with y eliminated
//
// f and g are expanded at the point (x*, y*, u*): x* is the state half a step along the flow, y*
// the algebraic variables consistent with it (Newton from the guess), u* the center of the input
// set plus the constant input. Solving the linearized g for y puts the algebraic part into the
// state equation: x' = f0 + A_lin (x - x*) + B_lin (u - u*) with A_lin = A - C F^-1 D, B_lin = B -
// C F^-1 E and f0 = f - C F^-1 g, where A, B, C are the Jacobians of f and D, E, F those of g over
// x, u, y [Althoff, Krogh, TAC 2014, Eqs. 13-15].
//
// Raises Error::wrong_value if time_step is not positive and finite; Error::not_supported if U is
// given for a system without inputs.
//
// Syntax:
//           lin = sys.linearize(x0, y0, U, u_trans, time_step);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x0 - the center of the set at the start of the step (n)
//           y0 - a guess of the algebraic variables there (p)
//           U - the set of the inputs, one zonotope of dimension m; none: the input is u_trans
//           u_trans - the constant input (m)
//           time_step - the step size, positive and finite
//
// Outputs:
//           lin - the affine system (the expansion point x_star (n) and input u_star (m), f0, the
//             linear system with matrix A_lin, the input set B_lin (U - center) and the constant
//             input), with the algebraic variables y_star (p), g at the point g_star (p), D (p, n),
//             E (p, m), the pseudo-inverse F_inv (p, p) of F, and C F_inv (n, p)
//
// See also: consistent_initial_state, reach
//
// References:
//    [1] M. Althoff, B. H. Krogh. "Reachability analysis of nonlinear differential-algebraic
//        systems", IEEE Transactions on Automatic Control 59(2), 2014, pp. 371-383.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/private/priv_linearize.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The point of the expansion: the state half a step on along the flow and the algebraic
/// variables consistent with it, as columns.
struct ExpansionPoint {
    Tensor x, y;
};
ExpansionPoint aux_point(const NonlinDASys &sys, const Tensor &x0, const Tensor &y0,
                         const Tensor &u_star, double time_step) {
    const Tensor x_col = x0.expand_dims(-1), u_col = u_star.expand_dims(-1);
    const Tensor x_star =
        x_col + sys.dynamics_columns(x_col, y0.expand_dims(-1), u_col) * (0.5 * time_step);
    return {x_star, sys.newton_algebraic(x_star, y0.expand_dims(-1), u_col, false)};
}
/// The residuals and the Jacobians at the point, with y eliminated: the matrices of the affine
/// system and the factors F^-1 and C F^-1 that did it.
struct Elimination {
    Tensor f0_dyn, g0, F_inv, CF_inv, f0, A_lin, B_lin;
    Tensor Jg_x, Jg_u;
};
/// Raises if F_inv is no inverse of F = dg/dy: the pseudo-inverse drops small singular values, and
/// the part of y that they determine would be missing in the affine system.
void aux_check_elimination(const Tensor &F, const Tensor &F_inv) {
    const Tensor residual = F_inv.matmul(F) - F.eye_like(F.size(-1));
    if (!(residual.abs().sum(-1).max().item() <= numerics::kElimination)) {
        CORA_FAIL(Error::not_supported,
                  std::string("dg/dy is singular, or nearly so, at the expansion point: the "
                              "constraints do not determine the algebraic variables"));
    }
}
Elimination aux_eliminate(const NonlinDASys &sys, const ExpansionPoint &point,
                          const Tensor &u_star) {
    const Tensor u_col = u_star.expand_dims(-1);
    // the blocks of the Jacobian and the residuals there
    const Tensor f0_dyn = sys.dynamics_columns(point.x, point.y, u_col);
    const Tensor g0 = sys.constraints_columns(point.x, point.y, u_col);
    const auto [Jf, Jg] = sys.jacobian_columns(point.x, point.y, u_col);
    // eliminating y: A_lin = A - C F^-1 D, B_lin = B - C F^-1 E, f0 = f - C F^-1 g
    const Tensor F_inv = Jg.y.pinv();
    aux_check_elimination(Jg.y, F_inv);
    const Tensor CF_inv = Jf.y.matmul(F_inv);
    return {f0_dyn,
            g0,
            F_inv,
            CF_inv,
            f0_dyn - CF_inv.matmul(g0),
            Jf.x - CF_inv.matmul(Jg.x),
            Jf.u - CF_inv.matmul(Jg.u),
            Jg.x,
            Jg.u};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::linearize are wrong.
void aux_check_inputs(double time_step, const std::optional<Zonotope> &U, int64_t m) {
    if (!(time_step > 0 && time_step < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "time_step must be positive and finite, got " + std::to_string(time_step));
    }
    if (!(!U || m > 0)) {
        CORA_FAIL(Error::not_supported, std::string("the system has no inputs; leave U empty"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

DaeLinearized NonlinDASys::linearize(const Tensor &x0, const Tensor &y0,
                                     const std::optional<Zonotope> &U, const Tensor &u_trans,
                                     double time_step) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time_step, U, m_);
    }

    // 1. the center of the input set, or zero
    const Tensor u_center = U ? U->center() : x0.zeros_like({m_});
    // 2. the input of the expansion point
    const Tensor u_star = u_center + u_trans;
    // 3. the expansion point: the state half a step on, y consistent with it
    const ExpansionPoint point = aux_point(*this, x0, y0, u_star, time_step);
    // 4. the residuals and Jacobians there, with y eliminated
    const Elimination e = aux_eliminate(*this, point, u_star);
    // 5. the input of the affine system: B_lin (U - center)
    const Zonotope BU = m_ > 0 && U ? (*U - u_center).linear_map(e.B_lin)
                                    : Zonotope(x0.zeros_like({n_}), x0.zeros_like({0, n_}));
    // 6. the affine system and the factors of the elimination
    return {Linearized{point.x.squeeze(-1), u_star, e.f0_dyn.squeeze(-1), LinearSys(e.A_lin), BU,
                       e.f0.squeeze(-1)},
            point.y.squeeze(-1),
            e.g0.squeeze(-1),
            e.Jg_x,
            e.Jg_u,
            e.F_inv,
            e.CF_inv};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
