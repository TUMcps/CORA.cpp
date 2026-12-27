// length - the largest size of the element axes of an interval
//
// The largest of the sizes of the elements, and 0 if there is no entry.
//
// Syntax:
//           int64_t longest = I.length();
//
// Inputs:
//           I - an interval
//
// Outputs:
//           longest - the largest size, 0 if one size is 0
//
// See also: interval, reshape

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/length.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"

#include <algorithm>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

int64_t Interval::length() const {
    // check inputs
    InputChecks checks;

    // 1. nothing seen yet
    int64_t longest = 0;
    bool none = false;
    // 2. the largest size, and whether one is 0
    for (const int64_t size : elem_shape()) {
        longest = std::max(longest, size);
        none = none || size == 0;
    }
    // 3. the length
    return none ? 0 : longest;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
