// hessian_enclosure - boxes that contain the second derivatives of f over a box
//
// For every component i and pair of variables (j, k) of z = (x, u), a range that contains d2 f_i /
// dz_j dz_k over the box, by interval arithmetic. An entry that is identically 0 is skipped (none),
// which most entries of a typical system are.
//
// Raises Error::dimension_mismatch if x or u is no column of the system's dimension, and
// Error::out_of_domain unless f is twice differentiable on the whole box: a divisor and the base of
// a negative power exclude 0, the argument of log, sqrt and a real power below 2 is above 0, that
// of asin, acos and atanh lies in (-1, 1), that of acosh is above 1, and tan has no pole.
// Raises Error::reach_set_explosion where a second derivative overflows over the box.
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

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORALean: Global/ExprDiffFloatHasDerivAt.lean
// CORA.cpp: coracpp/nonlinearSys/hessian_enclosure

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlinear_sys/private/priv_domain.h"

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

    // 1. f must be twice differentiable on the whole box
    priv_check_twice_derivable(*this, x, u);
    // 2. the enclosure of the nonzero Hessian entries, which must be finite
    std::vector<std::optional<Range>> H = Expr::enclose_nonzero(hessian_, variables(x, u));
    priv_check_finite(H);
    return H;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
