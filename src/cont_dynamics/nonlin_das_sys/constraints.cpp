// constraints - the constraints of NonlinDASys
//
// Syntax:
//           res = N.constraints(x, y, u);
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

#include "cont_dynamics/nonlin_das_sys/private/priv_on_columns.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_second.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Tensor NonlinDASys::constraints(const Tensor &x, const Tensor &y, const Tensor &u) const {
    // 1. the constraints on the columns of the points
    return priv_on_columns(x, y, u, [&](const Tensor &xc, const Tensor &yc, const Tensor &uc) {
        return constraints_columns(xc, yc, uc);
    });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
