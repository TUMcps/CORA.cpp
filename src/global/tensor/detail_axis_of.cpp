// detail_axis_of - the axis of a tensor, a negative one counted from the end
//
// Syntax:
//           a = detail::axis_of(axis, rank, op);
//
// Inputs:
//           axis - the axis, -rank to rank - 1
//           rank - the number of axes of the tensor
//           op - the name of the operation that is named in the error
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
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

int detail::axis_of(int axis, int64_t rank, const char *op) {
    // 1. a negative axis counts from the back
    const int64_t a = axis < 0 ? axis + rank : axis;
    // 2. the axis must exist
    if (a < 0 || a >= rank) {
        CORA_FAIL(Error::wrong_value, std::string("CoraTensor::") + op + ": no axis " +
                                          std::to_string(axis) + " in a tensor of " +
                                          std::to_string(rank) + " axes");
    }
    // 3. result
    return static_cast<int>(a);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
