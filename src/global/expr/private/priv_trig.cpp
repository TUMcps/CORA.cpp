// priv_trig - the range of the sine and the cosine
//
// See also: priv_trig.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_trig.h"

#include "cora/global/expr.h"
#include "global/expr/private/priv_has_peak.h"
#include "global/expr/private/priv_mask.h"
#include "global/expr/private/priv_pi.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::tensor {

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
Range priv_trig(const Range &a, bool cosine) {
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

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
