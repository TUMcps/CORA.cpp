// priv_rank - the rank of symmetric matrices by their singular values, as CORA's rank(E)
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
    const Tensor d = Q.svd()[1];
    const Tensor threshold = d.slice(-2, 0, 1) * tol;
    const Tensor counted = d.greater(d.zeros_like()).multiply(d.greater_equal(threshold));
    return counted.sum(-2, true);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
