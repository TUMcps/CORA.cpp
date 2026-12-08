// priv_rank - the rank of symmetric matrices by their singular values
//
// Syntax:
//           Tensor r = priv_rank(Q, tol);
//
// Inputs:
//           Q - symmetric matrices (..., n, n)
//           tol - singular values below tol times the largest count as zero
//
// Outputs:
//           r - the number of singular values above zero and tol times the largest, (..., 1, 1)
//
// See also: priv.h, Ellipsoid::is_full_dim

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/rank.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_rank(const Tensor &Q, double tol) {
    // 1. the singular values, the largest first
    const Tensor d = Q.svd()[1];
    // 2. the threshold tol times the largest
    const Tensor threshold = d.slice(-2, 0, 1) * tol;
    // 3. the singular values above zero and the threshold
    const Tensor counted = d.greater(d.zeros_like()).multiply(d.greater_equal(threshold));
    // 4. their number
    return counted.sum(-2, true);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
