// tensor_multiplication - the image of a zonotope under a third-order tensor, as a zonotope
//
// The list holds the ordered triples of generators (perm), the unordered ones (comb, whose row
// count is the number of generators of the result) and the column that each triple adds to (map).
// The zonotope must be centered at the origin. The second-order form is not supported.
//
// Syntax:
//           R = Z.tensor_multiplication(M, list);
//
// Inputs:
//           Z - a zonotope of dimension n, centered at the origin
//           M - the tensor (n, n, n, n): output i is sum_jkl M[i, j, k, l] x_j x_k x_l
//           list - the lists perm, comb and map
//
// Outputs:
//           R - a zonotope with center 0 that contains the image of Z
//
// Guarantee: outer
//
// See also: tensor_multiplication_zono, cubic_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/tensorMultiplication.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::tensor_multiplication(const Tensor &M, const TensorLists &list) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_tensor_multiplication(*this, M, list);
    }

    // 1. product
    return priv_untied(priv_tensor_multiplication(*this, M, list), has_ids());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
