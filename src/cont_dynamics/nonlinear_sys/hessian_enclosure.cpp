// hessian_enclosure - the hessian_enclosure of NonlinearSys
//
// Syntax:
//           res = N.hessian_enclosure(x);
//           res = N.hessian_enclosure(x, u);
//
// Inputs:
//           x - a Range
//           u - a std::optional<Range>
//
// Outputs:
//           res - a std::vector<std::optional<Range>>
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

// The constant zeros of the Hessian are skipped: most entries of a typical system.
std::vector<std::optional<Range>>
NonlinearSys::hessian_enclosure(const Range &x, const std::optional<Range> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_point("hessian_enclosure", x.lo, u ? std::optional<Tensor>(u->lo) : std::nullopt);
    }

    // 1. the enclosure of the nonzero Hessian entries
    return Expr::enclose_nonzero(hessian_, variables(x, u));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
