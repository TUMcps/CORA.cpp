// priv_mask - a mask tensor of 0 and 1 from decisions on the host
//
// Syntax:
//           Tensor m = priv_mask(like, flags);
//
// Inputs:
//           like - the tensor whose shape and backend the mask follows (...)
//           flags - 1 where the entry is set, else 0, one per entry of like
//
// Outputs:
//           m - the mask (...)
//
// See also: priv_mask.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_mask.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <vector>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

/// The mask of `like`'s shape with 1 where the flag is set: a decision made on the host values,
/// applied as a product so that the values stay on the tensor.
Tensor priv_mask(const Tensor &like, const std::vector<double> &flags) {
    // 1. the flags as a tensor of the shape and backend of `like`
    return Tensor::like(like, flags, like.shape());
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
