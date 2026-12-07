// priv_power - a helper of the functions of Expr that several files share
//
// See also: priv_power.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_power.h"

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

/// a^n for a tensor and an integer n, by repeated squaring.
Tensor priv_power(const Tensor &a, int n) {
    if (n < 0) {
        return priv_constant(a, 1.0).divide(priv_power(a, -n));
    }
    if (n == 0) {
        return priv_constant(a, 1.0);
    }
    Tensor result, base = a;
    for (int k = n; k > 0; k >>= 1) {
        if (k & 1) {
            result = result.defined() ? result.multiply(base) : base;
        }
        if (k > 1) {
            base = base.multiply(base);
        }
    }
    return result;
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
