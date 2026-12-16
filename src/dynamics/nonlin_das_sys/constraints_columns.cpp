// constraints_columns - the constraints g of a differential-algebraic system at columns
//
// Every variable of g is a row of N numbers and g is evaluated elementwise.
//
// Raises Error::dimension_mismatch if a point has another shape.
//
// Syntax:
//           g = sys.constraints_columns(x, y, u);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x - the states, N points as columns (n, N)
//           y - the algebraic variables, N columns (p, N)
//           u - the inputs, N columns (m, N) or one column (m, 1) for all points
//
// Outputs:
//           g - g(x, y, u), N columns (p, N)
//
// See also: constraints, dynamics_columns

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp
// CORA.cpp: coracpp/nonlinDASys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlin_das_sys/private/priv_validate_points.h"

#include <cstdint>


using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::constraints_columns are wrong.
void aux_check_inputs(const Tensor &x, const Tensor &y, const Tensor &u, int64_t n, int64_t p,
                      int64_t m) {
    priv_validate_points(x, y, u, n, p, m, -1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor NonlinDASys::constraints_columns(const Tensor &x, const Tensor &y, const Tensor &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, y, u, n_, p_, m_);
    }

    // 1. the constraints at the points, as columns
    return Tensor::concat(Expr::eval_tensor(g_, variables(x, y, u)), -1).matrix_transpose();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
