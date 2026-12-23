// priv_tan - the range of the tangent
//
// See also: priv_tan.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_tan.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_bounds.h"
#include "global/expr/private/priv_has_peak.h"
#include "global/expr/private/priv_pi.h"

#include <cmath>
#include <cstddef>
#include <utility>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// tan is increasing between its poles pi/2 + k pi; a range that holds a pole has no enclosure.
Range priv_tan(const Range &a) {
    // 1. the bounds on the host
    const auto [lo, hi] = priv_bounds(a);
    // 2. no enclosure where a range holds a pole or is as wide as the period
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (priv_has_peak(2 * lo[i], 2 * hi[i], kPi) || !(hi[i] - lo[i] < 3.125)) {
            CORA_FAIL(Error::out_of_domain,
                      "an expression takes tan of a range that holds a pole; the interval is "
                      "too large for this dynamics");
        }
    }
    // 3. tan of the bounds
    return {a.lo.tan(), a.hi.tan()};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
