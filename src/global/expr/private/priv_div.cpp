// priv_div - a helper of the functions of Expr that several files share
//
// See also: priv_div.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_div.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_constant.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Range priv_div(const Range &a, const Range &b) {
    const std::vector<double> lo = b.lo.data(), hi = b.hi.data();
    // A divisor range that contains 0 has no enclosure.
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (lo[i] <= 0 && hi[i] >= 0) {
            CORA_FAIL(Error::out_of_domain,
                      "cora: an expression divides by a range that contains 0; "
                      "the box is too large for this dynamics");
        }
    }
    const Tensor one = priv_constant(b.lo, 1.0);
    return a * Range(one.divide(b.hi), one.divide(b.lo));
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
