// priv_diag - a helper of the functions of PolyLevelSet that several files share
//
// Syntax:
//           Tensor A = priv_diag(A1, A2);
//
// Inputs:
//           A1 - coefficient block (m1, q1)
//           A2 - coefficient block (m2, q2)
//
// Outputs:
//           A - the blocks on the diagonal, +0 elsewhere (m1 + m2, q1 + q2)
//
// See also: priv_diag.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_level_set/private/priv_diag.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// The coefficient blocks A1 (m1, q1) and A2 (m2, q2) on the diagonal, +0 elsewhere.
Tensor priv_diag(const Tensor &A1, const Tensor &A2) {
    // 1. the sizes (m1, q1) of A1 and (m2, q2) of A2
    const int64_t m1 = A1.shape()[0], q1 = A1.shape()[1], m2 = A2.shape()[0], q2 = A2.shape()[1];
    // 2. the top rows: A1 with zeros on the right
    const Tensor top = Tensor::concat({A1, A1.zeros_like({m1, q2})}, 1);
    // 3. the top rows above the bottom rows: zeros with A2
    return Tensor::concat({top, Tensor::concat({A1.zeros_like({m2, q1}), A2}, 1)}, 0);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
