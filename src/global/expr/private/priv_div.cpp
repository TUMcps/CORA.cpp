// priv_div - the quotient of two ranges
//
// See also: priv_div.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_div.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_constant.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The quotient of two ranges, the product of the dividend with the reciprocal range of the
/// divisor; a divisor range that contains 0 has no enclosure.
Range priv_div(const Range &a, const Range &b) {
    // 1. the bounds of the divisor on the host
    const std::vector<double> lo = b.lo.data(), hi = b.hi.data();
    // 2. no enclosure where the divisor range contains 0
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (lo[i] <= 0 && hi[i] >= 0) {
            CORA_FAIL(Error::out_of_domain, "an expression divides by a range that contains 0; "
                                            "the interval is too large for this dynamics");
        }
    }
    // 3. the numerator 1 of the reciprocal
    const Tensor one = priv_constant(b.lo, 1.0);
    // 4. the dividend times the reciprocal range [1/hi, 1/lo]
    return a * Range(one.divide(b.hi), one.divide(b.lo));
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
