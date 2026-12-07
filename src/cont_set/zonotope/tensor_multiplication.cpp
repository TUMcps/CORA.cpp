// tensor_multiplication - the image of a zonotope under a third-order tensor, as a zonotope
//
// perm are the ordered triples of generators, comb (its row count is the number of generators of
// the result) and map the column each triple adds to. CORA fails for a center other than the
// origin. The second-order form is not supported: it fails in CORA for every input.
//
// Syntax:
//           R = Z.tensor_multiplication(M, list);
//
// Inputs:
//           M - tensor (n, n, n, n): output i is sum_jkl M[i, j, k, l] x_j x_k x_l
//           list - CORA's options.list: perm, comb and map
//
// Outputs:
//           R - zonotope (0, H) that encloses the image of Z, which must be centered at the origin
//
// See also: tensor_multiplication_zono, cubic_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/tensorMultiplication.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::tensor_multiplication(const Tensor &M, const TensorLists &list) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tensor_multiplication(*this, M, list, "tensor_multiplication");
    }

    // 1. product
    return priv_tensor_multiplication(*this, M, list);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
