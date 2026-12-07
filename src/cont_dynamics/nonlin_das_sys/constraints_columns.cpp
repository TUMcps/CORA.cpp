// constraints_columns - the constraints_columns of NonlinDASys
//
// Syntax:
//           res = N.constraints_columns(x, y, u);
//
// Inputs:
//           x - a Tensor
//           y - a Tensor
//           u - a Tensor
//
// Outputs:
//           res - a Tensor
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_is_matrix.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_second.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_validate_points.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinDASys::constraints_columns are wrong.
void aux_check_inputs(const Tensor &x, const Tensor &y, const Tensor &u, int64_t n, int64_t p,
                      int64_t m) {
    priv_validate_points("constraints", x, y, u, n, p, m, -1);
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
