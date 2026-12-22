// priv_trig - the range of the sine and the cosine
//
// See also: priv_trig.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       29-September-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <cmath>

namespace cora::tensor {

/// The range of sin, or of cos, over [lo, hi] as CORALean's sinRange and cosRange: the values at
/// the ends where the derivative keeps its sign or the box lies on one arch, +-1 past a peak.
Range priv_trig(const Range &a, bool cosine);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
