// jacobian_columns - the jacobian_columns of NonlinearSys
//
// Syntax:
//           res = N.jacobian_columns(x, u);
//
// Inputs:
//           x - a Tensor
//           u - a std::optional<Tensor>
//
// Outputs:
//           res - a Jacobians
//
// See also: nonlinear_sys

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// A and B are the first n and the last m columns of the Jacobian over z.
Jacobians NonlinearSys::jacobian_columns(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. the Jacobian of the columns
    const Tensor J = Expr::eval_matrix(jacobian_, 0, r_, n_ + m_, variables(x, u), x);
    // 2. its blocks for the states and the inputs
    return {J.slice(-1, 0, n_), m_ == 0 ? x.zeros_like({r_, 0}) : J.slice(-1, n_, n_ + m_),
            Tensor()};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
