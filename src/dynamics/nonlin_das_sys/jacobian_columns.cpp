// jacobian_columns - the Jacobians of f and g of a differential-algebraic system at a column
//
// The blocks of the Jacobian over z = (x, y, u): the rows of f, then those of g, and the columns of
// the states, the algebraic variables, then the inputs.
//
// Raises Error::dimension_mismatch if a point has another shape.
//
// Syntax:
//           [Jf, Jg] = sys.jacobian_columns(x, y, u);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x - the point of the states as a column (n, 1)
//           y - the point of the algebraic variables as a column (p, 1)
//           u - the point of the inputs as a column (m, 1)
//
// Outputs:
//           Jf - the Jacobians of f: Jf.x (n, n), Jf.u (n, m), Jf.y (n, p)
//           Jg - the Jacobians of g: Jg.x (p, n), Jg.u (p, m), Jg.y (p, p)
//
// See also: jacobian, linearize

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp
// CORA.cpp: coracpp/nonlinDASys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlin_das_sys/private/priv_validate_points.h"

#include <cstdint>
#include <utility>


using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::jacobian_columns are wrong.
void aux_check_inputs(const Tensor &x, const Tensor &y, const Tensor &u, int64_t n, int64_t p,
                      int64_t m) {
    priv_validate_points(x, y, u, n, p, m, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The blocks of the Jacobian over z = (x, y, u): rows f then g, columns x, y, then u.
std::pair<Jacobians, Jacobians> NonlinDASys::jacobian_columns(const Tensor &x, const Tensor &y,
                                                              const Tensor &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, y, u, n_, p_, m_);
    }

    // 1. the number of variables
    const int64_t d = n_ + p_ + m_;
    // 2. the Jacobian of f then g: the rows of f and of g, then the blocks of each
    const Tensor J = Expr::eval_matrix(jacobian_, 0, n_ + p_, d, variables(x, y, u), x);
    // 3. the rows of f and the rows of g
    const Tensor Jf = J.slice(-2, 0, n_), Jg = J.slice(-2, n_, n_ + p_);
    // 4. the blocks by x, u and y of f and of g
    return {
        Jacobians{Jf.slice(-1, 0, n_), m_ == 0 ? x.zeros_like({n_, 0}) : Jf.slice(-1, n_ + p_, d),
                  Jf.slice(-1, n_, n_ + p_)},
        Jacobians{Jg.slice(-1, 0, n_), m_ == 0 ? x.zeros_like({p_, 0}) : Jg.slice(-1, n_ + p_, d),
                  Jg.slice(-1, n_, n_ + p_)}};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
