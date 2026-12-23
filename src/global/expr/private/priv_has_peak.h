// priv_has_peak - whether an interval holds a peak of the sine
//
// See also: priv_has_peak.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //


#include <cmath>

namespace cora::tensor {

/// Whether the interval [lo, hi] contains a point of the form offset + 2 pi k.
bool priv_has_peak(double lo, double hi, double offset);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
