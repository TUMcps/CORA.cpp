// trig_peaks - the range of the sine and the cosine as the Taylor models take it
//
// See also: trig_peaks.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

namespace cora::detail {

/// The range of sin, or of cos, over [lo, hi]: the values at the ends, moved to +-1 where a peak
/// lies inside; Expr::enclose is wider on a box around an extremal point and near a zero.
tensor::Range trig_over_peaks(const tensor::Range &a, bool cosine);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
