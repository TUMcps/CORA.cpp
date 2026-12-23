// priv_has_peak - whether an interval holds a peak of the sine
//
// See also: priv_has_peak.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/enclose

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_has_peak.h"

#include "global/expr/private/priv_pi.h"

#include <cmath>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// Whether the interval [lo, hi] contains a point of the form offset + 2 pi k.
bool priv_has_peak(double lo, double hi, double offset) {
    // 1. a point offset + 2 pi k lies in [lo, hi] if some integer k does
    return std::ceil((lo - offset) / (2 * kPi)) <= std::floor((hi - offset) / (2 * kPi));
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
