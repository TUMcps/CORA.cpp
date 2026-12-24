// trig_peaks - the ranges of sine, cosine and integer powers as the Taylor models take them
//
// See also: trig_peaks.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/expr/peak_ranges

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

namespace cora::detail {

/// The range of sin, or of cos, over [lo, hi]: the values at the ends, moved to +-1 where a peak
/// lies inside; Expr::enclose is wider on a box around an extremal point and near a zero.
tensor::Range trig_over_peaks(const tensor::Range &a, bool cosine);

/// The range of a^n for an integer n from the powers of the ends by repeated squaring, as the
/// Taylor models take it; Expr::enclose multiplies from the left.
tensor::Range power_by_squares(const tensor::Range &a, int n);

/// The roots of the two ends, as the Taylor models take the square root; raises
/// Error::out_of_domain where the range can be negative.
tensor::Range root_of_ends(const tensor::Range &a);

} // namespace cora::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
