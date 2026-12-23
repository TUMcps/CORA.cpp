// priv_pow - the range of an integer power
//
// See also: priv_pow.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_pow.h"
#include "cora/global/tensor/tensor.h"

#include "cora/global/expr.h"
#include "global/expr/private/priv_constant.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_mask.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::tensor {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// a^n for n > 0 by n - 1 multiplications from the left, as Interval.power takes a power.
Tensor aux_repeated(const Tensor &a, int n) {
    Tensor p = a;
    for (int i = 1; i < n; ++i) {
        p = p.multiply(a);
    }
    return p;
}

/// 1 where 0 <= lo or hi <= 0 is certain (the range does not cross 0), else 0.
std::vector<double> aux_one_sided(const Range &a) {
    const std::vector<double> lo = a.lo.data(), hi = a.hi.data();
    std::vector<double> keep(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        keep[i] = 0 <= lo[i] || hi[i] <= 0;
    }
    return keep;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The range of a^n for an integer n: the reciprocal for n < 0, the point 1 for n = 0, monotone for
/// an odd n, and dipping to 0 where the range contains 0 for an even n.
Range priv_pow(const Range &a, int n) {
    // 1. a negative power is the reciprocal of the positive one
    if (n < 0) {
        return priv_div(Range(priv_constant(a.lo, 1.0)), priv_pow(a, -n));
    }
    // 2. the zeroth power is 1
    if (n == 0) {
        return Range(priv_constant(a.lo, 1.0));
    }
    // 3. the powers of the bounds
    const Tensor p = aux_repeated(a.lo, n), q = aux_repeated(a.hi, n);
    // 4. an odd power grows with its argument
    if (n % 2 == 1) {
        return {p, q};
    }
    // 5. the elements whose range does not cross 0: an even power has its minimum at a bound
    const std::vector<double> keep = aux_one_sided(a);
    // 6. the lower bound: the smaller power, or 0 where the range holds 0 (a selection: Inf * 0)
    return {Tensor::where(priv_mask(a.lo, keep), p.minimum(q), a.lo.zeros_like()), p.maximum(q)};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
