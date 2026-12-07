// priv_tan - a helper of the functions of Expr that several files share
//
// See also: priv_tan.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_tan.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_bounds.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_has_peak.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_pi.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// tan is increasing between its poles pi/2 + k pi; a range that holds a pole has no enclosure.
Range priv_tan(const Range &a) {
    const auto [lo, hi] = priv_bounds(a);
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (priv_has_peak(2 * lo[i], 2 * hi[i], kPi) || !(hi[i] - lo[i] < kPi)) {
            CORA_FAIL(Error::out_of_domain,
                      "cora: an expression takes tan of a range that holds a pole; the box is "
                      "too large for this dynamics");
        }
    }
    return {a.lo.tan(), a.hi.tan()};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
