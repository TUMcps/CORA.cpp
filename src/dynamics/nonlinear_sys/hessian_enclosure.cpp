// hessian_enclosure - boxes that contain the second derivatives of f over a box
//
// For every component i and pair of variables (j, k) of z = (x, u), a range that contains d2 f_i /
// dz_j dz_k over the box, by interval arithmetic. An entry that is identically 0 is skipped (none),
// which most entries of a typical system are.
//
// Raises Error::dimension_mismatch if x or u is no column of the system's dimension.
//
// Syntax:
//           H = sys.hessian_enclosure(x);
//           H = sys.hessian_enclosure(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the box of the states, bounds (n, 1)
//           u - the box of the inputs, bounds (m, 1); optional, none for a system without inputs
//
// Outputs:
//           H - r (n + m) (n + m) optional ranges, row-major over (i, j, k), each with bounds (1,
//             1)
//
// See also: hessian, third_order_enclosure

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <vector>


using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// The constant zeros of the Hessian are skipped: most entries of a typical system.
std::vector<std::optional<Range>>
NonlinearSys::hessian_enclosure(const Range &x, const std::optional<Range> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_point(x.lo, u ? std::optional<Tensor>(u->lo) : std::nullopt);
    }

    // 1. the enclosure of the nonzero Hessian entries
    return Expr::enclose_nonzero(hessian_, variables(x, u));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
