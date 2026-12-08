// derived_diag - the portable diagonal matrix of a column
//
// The default of Tensor::diag (libtorch uses diag_embed, eigen and lean their own loop): entry (i,
// j) of each matrix is the column's entry i where i = j, else 0, found by comparing the row index
// with the column index. The shape is checked by Tensor::diag.
//
// Syntax:
//           D = derived::diag(v);
//
// Inputs:
//           v - columns (..., n, 1)
//
// Outputs:
//           D - the diagonal matrices (..., n, n)
//
// See also: diag, diagonal

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The column's entries where row and column agree, zeros elsewhere.
Tensor derived::diag(const Tensor &v) {
    // 1. the size of the diagonal
    const int64_t n = v.size(-2);
    // 2. the vector on the diagonal, zeros elsewhere
    return Tensor::where(v.eye_like(n), v, v.zeros_like({1}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
