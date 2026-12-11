// priv_fix_columns - the sign convention of the columns of U and V of svd and eigh
//
// Syntax:
//           [U, V] = priv_fix_columns(U, V);
//
// Inputs:
//           U - the left singular or eigenvectors (..., n, k)
//           V - the right vectors, flipped in the same columns (..., m, k)
//
// Outputs:
//           U - the columns of U flipped (..., n, k)
//           V - the columns of V flipped (..., m, k)
//
// See also: priv_fix_columns.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_fix_columns.h"

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_flip_signs.h"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// Columns of U (and V) flipped so the entry of largest magnitude of each column of U is
/// positive: the sign convention that makes svd and eigh unique.
std::pair<Tensor, Tensor> priv_fix_columns(const Tensor &U, const Tensor &V) {
    // 1. U without its graph, to decide on its values
    const Tensor fixed = U.detach();
    // 2. the row of the entry of largest magnitude, per column
    const Tensor at = fixed.abs().argmax(-2, true);
    // 3. the sign that makes that entry positive
    const Tensor s = priv_flip_signs(fixed.take_along_axis(at, -2));
    // 4. the columns of U and V with the sign applied
    return {U.multiply(s), V.multiply(s)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
