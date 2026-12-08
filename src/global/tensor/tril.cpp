// tril - the lower triangle of matrices
//
// Keeps the entries (i, j) with j - i <= k and sets the others to 0: k = 0 is the main diagonal and
// below, a positive k adds upper diagonals. The batch axes stay. A tensor of fewer than two axes
// raises Error::dimension_mismatch, as the other matrix operations do.
//
// Syntax:
//           L = A.tril();
//           L = A.tril(k);
//
// Inputs:
//           A - matrices (..., n, m)
//           k - the diagonal: 0 the main one, positive above, negative below; optional, default 0
//
// Outputs:
//           L - the lower triangles (..., n, m)
//
// See also: triu, diagonal

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_text.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// Kept where j - i <= k.
Tensor Tensor::tril(int64_t k) const {
    // 1. matrices are needed
    if (ndim() < 2) {
        CORA_FAIL(Error::dimension_mismatch,
                  "CoraTensor::tril: needs matrices (..., n, m), got " + priv_text(shape()));
    }
    // 2. the size of the matrix
    const int64_t n = size(-2), m = size(-1);
    // 3. the row and column indices
    const Tensor i = arange_like(n).reshape({n, 1}), j = arange_like(m).reshape({1, m});
    // 4. the entries on or below the k-th diagonal
    const Tensor keep = (j - i).scalar_op(Binary::less_equal, double(k));
    // 5. the others are zero
    return where(keep, *this, zeros_like({1}));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
