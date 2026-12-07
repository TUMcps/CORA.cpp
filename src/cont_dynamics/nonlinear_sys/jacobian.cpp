// jacobian - the jacobian of NonlinearSys
//
// Syntax:
//           res = N.jacobian(x);
//           res = N.jacobian(x, u);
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

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// The point and the input are vectors; the Jacobians of the columns are those of the point.
Jacobians NonlinearSys::jacobian(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_vectors("jacobian", x, u);
    }

    // 1. the point is one column of CORA's evaluation
    return jacobian_columns(x.expand_dims(-1),
                            u ? std::optional<Tensor>(u->expand_dims(-1)) : std::nullopt);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
