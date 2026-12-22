// priv_sums_dense - whether a backend sums a map as its dense matrix does
//
// The lean backend computes as the CORALean oracle, in which a linear map is its matrix: a product
// with it sums in ascending index order. The transposed convolution sums per kernel offset and
// takes the dense product there to agree bit for bit.
//
// Syntax:
//           bool dense = priv_sums_dense(t);
//
// Inputs:
//           t - a tensor of the backend (batch..., n)
//
// Outputs:
//           dense - true on the lean backend
//
// See also: priv_sums_dense.h, nn/layer/linear_map.cpp

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: which backend sums as the reference (CORA has one backend)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_sums_dense.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

bool priv_sums_dense(const Tensor &t) {
    // 1. the reference backend by its name
    return std::string(t.backend_name()).compare("lean") == 0;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
