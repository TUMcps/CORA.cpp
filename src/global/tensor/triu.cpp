// triu - the upper triangle of matrices
//
// Keeps the entries (i, j) with j - i >= k and sets the others to 0: k = 0 is the main diagonal and
// above, a negative k adds lower diagonals. The batch axes stay. A tensor of fewer than two axes
// raises Error::wrong_value (its axis -2 does not exist).
//
// Syntax:
//           U = A.triu();
//           U = A.triu(k);
//
// Inputs:
//           A - matrices (..., n, m)
//           k - the diagonal: 0 the main one, positive above, negative below; optional, default 0
//
// Outputs:
//           U - the upper triangles (..., n, m)
//
// See also: tril, diagonal

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::triu(int64_t k) const {
    // 1. the size of the matrix
    const int64_t n = size(-2), m = size(-1);
    // 2. the row and column indices
    const Tensor i = arange_like(n).reshape({n, 1}), j = arange_like(m).reshape({1, m});
    // 3. the entries on or above the k-th diagonal
    const Tensor keep = (j - i).scalar_op(Binary::greater_equal, double(k));
    // 4. the others are zero
    return where(keep, *this, zeros_like({1}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
