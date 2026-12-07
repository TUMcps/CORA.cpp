// tan - the tangent of an interval, elementwise
//
// [tan(inf), tan(sup)] where the entry is narrower than pi and tan(inf) <= tan(sup), so that no
// pole lies inside; else (-Inf, Inf). Nothing rounds outward.
//
// Syntax:
//           R = I.tan();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of tan(x) with bounds (batch..., elem...)
//
// See also: tanh, sin
//
// References:
//    [1] M. Althoff, D. Grebenyuk. "Implementation of interval arithmetic in CORA 2016", ARCH16.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Daniel Althoff, Dmitry Grebenyuk, Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/tan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <limits>
#include <numbers>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::tan() const {
    // check inputs
    InputChecks checks;

    // 1. infinity
    constexpr double kInf = std::numeric_limits<double>::infinity();
    // 2. tan at the ends
    const Tensor lo = inf_.tan(), hi = sup_.tan();
    // 3. no pole inside
    const Tensor no_pole = (sup_ - inf_)
                               .less(inf_.full_like(inf_.shape(), std::numbers::pi))
                               .multiply(lo.less_equal(hi));
    // 4. the bounds
    return with(Tensor::where(no_pole, lo, inf_.full_like(inf_.shape(), -kInf)),
                Tensor::where(no_pole, hi, inf_.full_like(inf_.shape(), kInf)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
