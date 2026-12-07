// priv_pow - a helper of the functions of Expr that several files share
//
// See also: priv_pow.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_pow.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_constant.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_mask.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_power.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Range priv_pow(const Range &a, int n) {
    if (n < 0) {
        return priv_div(Range(priv_constant(a.lo, 1.0)), priv_pow(a, -n));
    }
    if (n == 0) {
        return Range(priv_constant(a.lo, 1.0));
    }
    const Tensor p = priv_power(a.lo, n), q = priv_power(a.hi, n);
    if (n % 2 == 1) {
        return {p, q}; // odd powers grow
    }
    // An even power dips to 0 where the range contains 0.
    const std::vector<double> lo = a.lo.data(), hi = a.hi.data();
    std::vector<double> keep(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        keep[i] = !(lo[i] <= 0 && hi[i] >= 0);
    }
    return {p.minimum(q).multiply(priv_mask(a.lo, keep)), p.maximum(q)};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
