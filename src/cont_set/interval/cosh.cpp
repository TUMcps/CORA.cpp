// cosh - the hyperbolic cosine of an interval, elementwise
//
// cosh decreases left of 0 and increases right of it: [cosh(sup), cosh(inf)] if sup <= 0,
// [cosh(inf), cosh(sup)] if inf >= 0, and else [1, cosh(max(|inf|, |sup|))].
//
// Syntax:
//           R = I.cosh();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of cosh(x) with bounds (batch..., elem...)
//
// See also: cos, exp

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/cosh.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::cosh() const {
    // check inputs
    InputChecks checks;

    // 1. the left of 0
    const Tensor left = sup_.less_equal(sup_.zeros_like()),
                 right = inf_.greater_equal(inf_.zeros_like());
    // 2. cosh at the ends
    const Tensor at_inf = inf_.cosh(), at_sup = sup_.cosh();
    // 3. the lower bound
    const Tensor lower =
        Tensor::where(left, at_sup, Tensor::where(right, at_inf, inf_.ones_like()));
    // 4. the larger end
    const Tensor larger = inf_.abs().maximum(sup_.abs()).cosh();
    // 5. the upper bound
    const Tensor upper = Tensor::where(left, at_inf, Tensor::where(right, at_sup, larger));
    // 6. the bounds
    return with(lower, upper);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
