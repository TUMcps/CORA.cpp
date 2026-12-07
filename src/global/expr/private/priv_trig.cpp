// priv_trig - a helper of the functions of Expr that several files share
//
// See also: priv_trig.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_trig.h"

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_has_peak.h"
#include "global/expr/private/priv_mask.h"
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

/// The range of sin, or of cos (as cos x = sin(x + pi/2)), over [lo, hi]: the values at the
/// ends, moved to +-1 where a peak lies inside.
Range priv_trig(const Range &a, bool cosine) {
    const std::vector<double> lo = a.lo.data(), hi = a.hi.data();
    const double phase = cosine ? kPi / 2 : 0;
    std::vector<double> top(lo.size()), bottom(lo.size());
    std::vector<double> keep_top(lo.size()), keep_bottom(lo.size());
    for (std::size_t i = 0; i < lo.size(); ++i) {
        const double l = lo[i] + phase, h = hi[i] + phase;
        const bool wide = h - l >= 2 * kPi;
        top[i] = wide || priv_has_peak(l, h, kPi / 2);
        bottom[i] = wide || priv_has_peak(l, h, -kPi / 2);
        keep_top[i] = 1 - top[i];
        keep_bottom[i] = 1 - bottom[i];
    }
    const Tensor va = cosine ? a.lo.cos() : a.lo.sin(), vb = cosine ? a.hi.cos() : a.hi.sin();
    return {va.minimum(vb).multiply(priv_mask(a.lo, keep_bottom)) - priv_mask(a.lo, bottom),
            va.maximum(vb).multiply(priv_mask(a.lo, keep_top)) + priv_mask(a.lo, top)};
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
