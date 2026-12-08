// item - the value of a tensor of one entry
//
// Syntax:
//           x = T.item();
//
// Inputs:
//           T - a tensor of any shape with one entry; any other number of entries raises
//             Error::wrong_value
//
// Outputs:
//           x - the entry, as a double on the host
//
// See also: data, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_text.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

double Tensor::item() const {
    // 1. there is one entry
    if (numel() != 1) {
        CORA_FAIL(Error::wrong_value,
                  "CoraTensor::item: needs one entry, got " + priv_text(shape()));
    }
    // 2. the entry
    return data()[0];
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
