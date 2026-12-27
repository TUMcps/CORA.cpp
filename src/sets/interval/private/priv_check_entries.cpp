// priv_check_entries - the check of the positions of take and assign
//
// Syntax:
//           priv_check_entries(I, indices, axis);
//
// Inputs:
//           I - an interval
//           indices - positions on the axis, 0-based
//           axis - an element axis, counted from the end
//
// Outputs:
//           -
//
// See also: Interval::take, Interval::assign

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB's indexing checks itself

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/interval/private/priv_check_entries.h"
#include "cora/global/error.h"
#include "cora/sets/interval/interval.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_entries(const Interval &I, const std::vector<int64_t> &indices, int axis) {
    // 1. an element axis
    if (!(axis < 0 && -axis <= I.elem_rank())) {
        CORA_FAIL(Error::wrong_value, "the axis must be -1" +
                                          std::string(I.elem_rank() == 2 ? " or -2" : "") +
                                          ", got " + std::to_string(axis));
    }
    // 2. every index on it
    const int64_t n = I.inf().size(axis);
    // 3. index by index
    for (const int64_t i : indices) {
        if (!(i >= 0 && i < n)) {
            CORA_FAIL(Error::wrong_value, "the index " + std::to_string(i) +
                                              " is outside 0, ..., " + std::to_string(n - 1));
        }
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
