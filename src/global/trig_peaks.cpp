// trig_peaks - the ranges of sine, cosine and integer powers as the Taylor models take them
//
// See also: trig_peaks.h, expr/private/priv_trig.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/expr/peak_ranges

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/trig_peaks.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_constant.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_has_peak.h"
#include "global/expr/private/priv_mask.h"
#include "global/expr/private/priv_pi.h"
#include "global/expr/private/priv_power.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::detail {

using tensor::kPi;
using tensor::priv_constant;
using tensor::priv_div;
using tensor::priv_has_peak;
using tensor::priv_mask;
using tensor::priv_power;
using tensor::Range;
using tensor::Tensor;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The elements of a range that hold a maximum or a minimum of the function, as 0/1 masks on the
/// host, with their complements.
struct Peaks {
    std::vector<double> top, bottom, keep_top, keep_bottom;
};

/// Whether the range of each element holds a peak of sin (of cos if `cosine`): a maximum or a
/// minimum, or the whole period.
Peaks aux_peaks(const Range &a, bool cosine) {
    const std::vector<double> lo = a.lo.data(), hi = a.hi.data();
    const double phase = cosine ? kPi / 2 : 0;
    Peaks p{std::vector<double>(lo.size()), std::vector<double>(lo.size()),
            std::vector<double>(lo.size()), std::vector<double>(lo.size())};
    for (std::size_t i = 0; i < lo.size(); ++i) {
        const double l = lo[i] + phase, h = hi[i] + phase;
        const bool wide = h - l >= 2 * kPi;
        p.top[i] = wide || priv_has_peak(l, h, kPi / 2);
        p.bottom[i] = wide || priv_has_peak(l, h, -kPi / 2);
        p.keep_top[i] = 1 - p.top[i];
        p.keep_bottom[i] = 1 - p.bottom[i];
    }
    return p;
}

/// 1 where the range of an element does not contain 0, else 0.
std::vector<double> aux_away_from_zero(const Range &a) {
    const std::vector<double> lo = a.lo.data(), hi = a.hi.data();
    std::vector<double> keep(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        keep[i] = !(lo[i] <= 0 && hi[i] >= 0);
    }
    return keep;
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The range of sin, or of cos (as cos x = sin(x + pi/2)), over [lo, hi]: the values at the
/// ends, moved to +-1 where a peak lies inside.
Range trig_over_peaks(const Range &a, bool cosine) {
    // 1. the elements whose range holds a maximum, and those whose range holds a minimum
    const Peaks peaks = aux_peaks(a, cosine);
    // 2. the function at the two ends
    const Tensor va = cosine ? a.lo.cos() : a.lo.sin(), vb = cosine ? a.hi.cos() : a.hi.sin();
    // 3. the lower bound: the smaller end value, or -1 where the range holds a minimum
    const Tensor lower =
        va.minimum(vb).multiply(priv_mask(a.lo, peaks.keep_bottom)) - priv_mask(a.lo, peaks.bottom);
    // 4. the upper bound: the larger end value, or +1 where the range holds a maximum
    const Tensor upper =
        va.maximum(vb).multiply(priv_mask(a.lo, peaks.keep_top)) + priv_mask(a.lo, peaks.top);
    // 5. the range
    return {lower, upper};
}

/// The range of a^n: the reciprocal for n < 0, the point 1 for n = 0, monotone for an odd n, and
/// dipping to 0 where the range contains 0 for an even n; the powers of the ends by squaring.
Range power_by_squares(const Range &a, int n) {
    // 1. a negative power is the reciprocal of the positive one
    if (n < 0) {
        return priv_div(Range(priv_constant(a.lo, 1.0)), power_by_squares(a, -n));
    }
    // 2. the zeroth power is 1
    if (n == 0) {
        return Range(priv_constant(a.lo, 1.0));
    }
    // 3. the powers of the bounds; an odd power grows with its argument
    const Tensor p = priv_power(a.lo, n), q = priv_power(a.hi, n);
    // 4. then the ends are the range
    if (n % 2 == 1) {
        return {p, q};
    }
    // 5. the elements whose range does not contain 0
    const std::vector<double> keep = aux_away_from_zero(a);
    // 6. the smaller power, or 0 where the range holds 0 (a selection: Inf * 0), and the larger
    return {Tensor::where(priv_mask(a.lo, keep), p.minimum(q), a.lo.zeros_like()), p.maximum(q)};
}

/// The range of sqrt over a: the roots of the two ends.
Range root_of_ends(const Range &a) {
    // 1. no root where the operand can be negative
    for (const double l : a.lo.data()) {
        if (!(l >= 0)) {
            CORA_FAIL(Error::out_of_domain,
                      "an expression takes a real power of a range that is not positive; "
                      "the interval is too large for this dynamics");
        }
    }
    // 2. the roots of the ends
    return {a.lo.sqrt(), a.hi.sqrt()};
}

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
