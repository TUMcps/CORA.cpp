// enclosure - the enclosure of NonlinearSys
//
// Syntax:
//           res = N.enclosure(x);
//           res = N.enclosure(x, u);
//
// Inputs:
//           x - a Range
//           u - a std::optional<Range>
//
// Outputs:
//           res - a Range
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

// One range per component, joined into a column.
Range NonlinearSys::enclosure(const Range &x, const std::optional<Range> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_point("enclosure", x.lo, u ? std::optional<Tensor>(u->lo) : std::nullopt);
    }

    // 1. the enclosures: lower and upper bounds
    std::vector<Tensor> lo, hi;
    // 2. the enclosure of each component
    for (const Range &r : Expr::enclose(f_, variables(x, u))) {
        lo.push_back(r.lo);
        hi.push_back(r.hi);
    }
    // 3. the bounds of all components
    return {Tensor::concat(lo, -2), Tensor::concat(hi, -2)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
