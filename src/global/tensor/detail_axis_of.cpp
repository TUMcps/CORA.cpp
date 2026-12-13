// detail_axis_of - the axis of a tensor, a negative one counted from the end
//
// Syntax:
//           a = detail::axis_of(axis, rank);
//
// Inputs:
//           axis - the axis, -rank to rank - 1
//           rank - the number of axes of the tensor
//
// Outputs:
//           a - the axis, 0 to rank - 1; an axis outside raises Error::wrong_value
//
// See also: check_pair, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <source_location>
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

int detail::axis_of(int axis, int64_t rank, const std::source_location &where) {
    // 1. a negative axis counts from the back
    const int64_t a = axis < 0 ? axis + rank : axis;
    // 2. the axis must exist
    if (a < 0 || a >= rank) {
        CORA_FAIL_AT(Error::wrong_value,
                     "no axis " + std::to_string(axis) + " in a tensor of " + std::to_string(rank) +
                         " axes",
                     where);
    }
    // 3. result
    return static_cast<int>(a);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
