// dirac - the Dirac delta, or one of its derivatives, of an interval, elementwise
//
// An entry that does not contain 0 gives [0, 0]. For an entry that does, let s = sign(inf) +
// sign(sup): n = 0 gives [0, Inf]; n = 1 gives [-Inf, Inf] for s = 0, [-Inf, 0] if 0 is the lower
// end (s = 1) and [0, Inf] if 0 is the upper end (s = -1); n >= 2 gives [-Inf, Inf].
//
// Syntax:
//           R = I.dirac();
//           R = I.dirac(n);
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//           n - the order of the derivative, n >= 0 (optional, default 0); a negative n is
//             Error::wrong_value
//
// Outputs:
//           R - the interval with bounds (batch..., elem...)
//
// See also: abs

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@interval/dirac.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <limits>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// `value` where the mask is 1, else 0.
Tensor aux_where(const Tensor &mask, double value) {
    return Tensor::where(mask, mask.full_like(mask.shape(), value), mask.zeros_like());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::dirac are wrong.
void aux_check_inputs(int64_t n) {
    if (!(n >= 0)) {
        CORA_FAIL(Error::wrong_value,
                  "dirac: the order of the derivative must be nonnegative, got " +
                      std::to_string(n));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::dirac(int64_t n) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(n);
    }

    // 1. infinity
    const double kInf = std::numeric_limits<double>::infinity();
    // 2. signs of the bounds
    const Tensor s = inf_.sign() + sup_.sign();
    // 3. zero
    const Tensor zero = s.zeros_like();
    // 4. the cases of 0 inside
    const Tensor contains_zero = s.abs().less_equal(s.ones_like()), mid = s.equal(zero);
    // 5. and at an end
    const Tensor lower_end = s.equal(s.ones_like()), upper_end = s.equal(-s.ones_like());
    // 6. order 0
    if (n == 0) {
        return with(zero, aux_where(contains_zero, kInf));
    }
    // 7. order 1
    if (n == 1) {
        return with(aux_where(mid.maximum(lower_end), -kInf),
                    aux_where(mid.maximum(upper_end), kInf));
    }
    // 8. higher orders
    return with(aux_where(contains_zero, -kInf), aux_where(contains_zero, kInf));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
