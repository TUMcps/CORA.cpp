// priv_rpow - the range of a real power
//
// See also: priv_rpow.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_rpow.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"

#include <cmath>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// a^p for a real exponent: increasing for p > 0 on a >= 0, decreasing for p < 0 on a > 0.
Range priv_rpow(const Range &a, double p) {
    // 1. no enclosure where the base leaves the domain of the power
    for (const double l : a.lo.data()) {
        if (!(l > 0 || (p > 0 && l >= 0))) {
            CORA_FAIL(Error::out_of_domain,
                      "an expression takes a real power of a range that is not positive; "
                      "the interval is too large for this dynamics");
        }
    }
    // 2. the exponent 1/2 is the square root of the bounds
    if (p == 0.5) {
        return {a.lo.sqrt(), a.hi.sqrt()};
    }
    // 3. a positive exponent keeps the order of the bounds
    if (p > 0) {
        return {a.lo.pow(p), a.hi.pow(p)};
    }
    // 4. a negative exponent reverses it
    return {a.hi.pow(p), a.lo.pow(p)};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
