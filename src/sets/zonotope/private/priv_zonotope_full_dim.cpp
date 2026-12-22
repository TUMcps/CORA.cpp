// priv_zonotope_full_dim - full dimension of a zonotope up to a tolerance, and its span
//
// The rank of the generators, where singular values up to tol times the largest count as zero: a
// numerical answer, not a proof. The subspace is spanned by the leading left singular vectors.
//
// Syntax:
//           bool res = priv_zonotope_full_dim_tolerance(G, tol);
//           [res, subspace] = Z.is_full_dim_subspace(tol);
//
// Inputs:
//           G - generators as rows (h, n)
//           tol - relative size below which a singular value is zero
//           Z - a zonotope of dimension n
//
// Outputs:
//           res - true if the generators span the space
//           subspace - the identity if so, else an orthonormal basis of their span (n, r)
//
// See also: Zonotope::is_full_dim

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA.cpp: coracpp/zonotope/full_dim_tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of singular values of G above tol times the largest.
int64_t aux_relative_rank(const Tensor &G, double tol) {
    if (G.numel() == 0) {
        return 0;
    }
    const std::vector<double> s = G.svd()[1].data();
    int64_t rank = 0;
    for (const double v : s) {
        rank += v > tol * s[0] ? 1 : 0;
    }
    return rank;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::is_full_dim_subspace are wrong: a batch has a rank per
/// zonotope.
void aux_check_inputs(const Tol &tol_arg, const Tensor &G) {
    check_tol(tol_arg, G.dtype());
    if (G.ndim() != 2) {
        CORA_FAIL(Error::not_supported, (std::string("a rank per zonotope: it supports a "
                                                     "single zonotope, not a batch")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_zonotope_full_dim_tolerance(const Tensor &G, double tol) {
    // 1. full-dimensional: the generators span the space
    return G.shape()[0] > 0 && aux_relative_rank(G, tol) == G.shape()[1];
}

std::pair<bool, Tensor> Zonotope::is_full_dim_subspace(Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, G_);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, G_.dtype());
    // 2. dimension
    const int64_t n = dim();
    // 3. no generators: a point
    if (nr_generators() == 0) {
        return {n == 0, G_.zeros_like({n, 0})};
    }
    // 4. rank of the generators
    const int64_t rank = aux_relative_rank(G_, tol);
    // 5. full rank: the whole space
    if (rank == n) {
        return {true, G_.eye_like(n)};
    }
    // 6. the basis (n, r): the left singular vectors of the generators as columns
    return {false, G_.matrix_transpose().svd()[0].slice(-1, 0, rank)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
