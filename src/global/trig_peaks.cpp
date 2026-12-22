// trig_peaks - the range of the sine and the cosine as the Taylor models take it
//
// See also: trig_peaks.h, expr/private/priv_trig.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/trig_peaks.h"

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_has_peak.h"
#include "global/expr/private/priv_mask.h"
#include "global/expr/private/priv_pi.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::detail {

using tensor::kPi;
using tensor::priv_has_peak;
using tensor::priv_mask;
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

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
