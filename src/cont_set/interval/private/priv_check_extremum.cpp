// priv_check_extremum - why the other operand of min or max is refused
//
// Syntax:
//           priv_check_extremum(I, Y, "min");
//           priv_check_extremum(I, Y_tensor, operation);
//
// Inputs:
//           I - interval
//           Y - the other operand: a set of the dimension of I, or an array (batch..., n) that is a
//               number or a point of the shape of I
//           operation - "min" or "max", for the message
//           Y_tensor - a tensor
//
// See also: Interval::min, Interval::max

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB checks the dimensions with equalDimCheck

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_check_extremum.h"
#include "cont_set/interval/private/priv_broadcastable.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_extremum(const Interval &I, const ContSet &Y, const char *operation) {
    // 1. the set has the dimension of the interval
    if (!(Y.dim() == I.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": the sets differ in dimension, " +
                      std::to_string(I.dim()) + " and " + std::to_string(Y.dim()));
    }
}

void priv_check_extremum(const Interval &I, const Tensor &Y, const char *operation) {
    // 1. the array is a number or a point of the shape of the interval
    if (!(Y.numel() == 1 || priv_fits_elements(Y, I))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": the array must be a number or a point of the shape " +
                      shape_text(I.elem_shape()) + " of the interval, got the shape " +
                      shape_text(Y.shape()));
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
