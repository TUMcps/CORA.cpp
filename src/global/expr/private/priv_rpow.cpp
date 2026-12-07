// priv_rpow - a helper of the functions of Expr that several files share
//
// See also: priv_rpow.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_rpow.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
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

/// a^p for a real exponent: increasing for p > 0 on a >= 0, decreasing for p < 0 on a > 0.
Range priv_rpow(const Range &a, double p) {
    for (const double l : a.lo.data()) {
        if (!(l > 0 || (p > 0 && l >= 0))) {
            CORA_FAIL(Error::out_of_domain,
                      "cora: an expression takes a real power of a range that is not positive; "
                      "the box is too large for this dynamics");
        }
    }
    if (p == 0.5) {
        return {a.lo.sqrt(), a.hi.sqrt()};
    }
    if (p > 0) {
        return {a.lo.pow(p), a.hi.pow(p)};
    }
    return {a.hi.pow(p), a.lo.pow(p)};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
