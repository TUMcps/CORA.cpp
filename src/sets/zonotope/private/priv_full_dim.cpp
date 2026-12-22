// priv_full_dim - the rank of a zonotope's generators up to a relative tolerance
//
// Singular values up to tol times the largest count as zero: a numerical answer, not a proof.
//
// Syntax:
//           int64_t r = priv_zonotope_relative_rank(G, tol);
//           bool res = priv_zonotope_full_dim_tolerance(G, tol);
//
// Inputs:
//           G - generators as rows (h, n)
//           tol - relative size below which a singular value is zero
//
// Outputs:
//           r - the number of singular values that count
//           res - true if the generators span the space
//
// See also: Zonotope::is_full_dim, Zonotope::is_full_dim_subspace

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/zonotope/full_dim_tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

/// The number of singular values of G above tol times the largest.
int64_t priv_zonotope_relative_rank(const Tensor &G, double tol) {
    // 1. the singular values, the largest first; none without generators
    const std::vector<double> s = G.numel() == 0 ? std::vector<double>{} : G.svd()[1].data();
    // 2. the number of those above tol times the largest
    return std::count_if(s.begin(), s.end(), [&](double v) { return v > tol * s[0]; });
}

bool priv_zonotope_full_dim_tolerance(const Tensor &G, double tol) {
    // 1. full-dimensional: the generators span the space
    return G.shape()[0] > 0 && priv_zonotope_relative_rank(G, tol) == G.shape()[1];
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
