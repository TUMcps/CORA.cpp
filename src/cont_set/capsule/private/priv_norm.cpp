// priv_norm - the Euclidean length of columns
//
// The squares are summed from the last row up, nested to the right.
//
// Syntax:
//           Tensor len = priv_norm(x);
//
// Inputs:
//           x - columns (..., n, N)
//
// Outputs:
//           len - (..., 1, N): the root of the sum of squares
//
// See also: priv_axis_distance

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: MATLAB calls norm and vecnorm
// CORALean: Global/Float/EuclideanNorm.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/capsule/private/priv.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_norm(const Tensor &x) { return x.vector_norm(Tensor::Norm::two, -2, true); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
