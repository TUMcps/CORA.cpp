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
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_is_matrix.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_second.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_validate_points.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor NonlinDASys::constraints_columns(const Tensor &x, const Tensor &y, const Tensor &u) const {
    detail::InputChecks checks; // ---
    if (checks.on()) priv_validate_points("constraints", x, y, u, n_, p_, m_, -1);
    // end of input checks ---

    return Tensor::concat(Expr::eval_tensor(g_, variables(x, y, u)), -1).matrix_transpose();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
