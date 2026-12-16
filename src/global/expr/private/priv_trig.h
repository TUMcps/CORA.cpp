// priv_trig - the range of the sine and the cosine
//
// See also: priv_trig.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>

namespace cora::tensor {

/// The range of sin, or of cos (as cos x = sin(x + pi/2)), over [lo, hi]: the values at the
/// ends, moved to +-1 where a peak lies inside.
Range priv_trig(const Range &a, bool cosine);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
