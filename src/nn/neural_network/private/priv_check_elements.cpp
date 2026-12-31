// priv_check_elements - the shape of a set of tensors against the input shape of a network
//
// See also: private/priv_check_elements.h

// Authors:       Claude Sonnet 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA's sets hold column vectors.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "nn/neural_network/private/priv_check_elements.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"

#include <cstdint>
#include <vector>

namespace cora::nn {


// ===========================================  MAIN  =========================================== //

void priv_check_elements(const sets::ContSet &X, const std::vector<int64_t> &shape) {
    // 1. the shape of the set, of a matrix zonotope that of its matrices
    const auto *Z = dynamic_cast<const sets::Zonotope *>(&X);
    const Shape set = Z && Z->elem_rank() == 2 ? Z->elem_shape() : X.tensor_shape();
    // 2. refused if they differ
    if (set.size() > 1 && shape.size() > 1 && !(set == shape)) {
        CORA_FAIL(Error::dimension_mismatch, "the elements of the set have the shape " +
                                                 shape_text(set) + ", the network takes " +
                                                 shape_text(shape));
    }
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
