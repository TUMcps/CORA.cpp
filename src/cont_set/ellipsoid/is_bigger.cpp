// is_bigger - whether one centered ellipsoid contains another
//
// The largest generalized eigenvalue of Q2 against Q1 must be below 1 + tol or equal to it up to
// tol, tol the least tolerance of the two. If E1 is not full-dimensional the comparison is made in
// the subspace that Q1 + Q2 spans, and the answer is false if E2 is full-dimensional. In dimension
// 1 the ellipsoids are compared (the MATLAB implementation answers true, docs/cora-differences.md).
//
// Syntax:
//           res = E1.is_bigger(E2);
//
// Inputs:
//           E1 - ellipsoid of dimension n, single and not empty
//           E2 - ellipsoid of dimension n, single and not empty
//
// Outputs:
//           res - true if E2 - q2 lies in E1 - q1
//
// See also: is_bad_dir, ellipsoid_norm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/isBigger.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include <algorithm>
#include <cstdint>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The leading r x r block of the shape matrix Q seen in the basis U (columns): the part of
/// the ellipsoid in the first r directions of the subspace.
Tensor aux_subspace_shape(const Tensor &U, const Tensor &Q, int64_t r) {
    return priv_congruence(U.matrix_transpose(), Q).slice(0, 0, r).slice(1, 0, r);
}

/// Whether the shape Q2 lies in Q1 (both unbatched, the first positive definite): the largest
/// generalized eigenvalue is at most 1 + tol up to tol.
bool aux_loewner(const Tensor &Q1, const Tensor &Q2, double tol) {
    const double ratio = priv_simdiag(Q1, Q2, tol).second.diagonal().max().item();
    return ratio < 1.0 + tol || within_tol(ratio, 1.0 + tol, tol);
}

/// Whether E1 is bigger than E2 when both are degenerate: compared in the subspace that both span,
/// seen in the basis U of Q1 + Q2.
bool aux_bigger_in_subspace(const Ellipsoid &E1, const Ellipsoid &E2) {
    const Tensor sum = (E1.Q() + E2.Q()) * 0.5;
    const int64_t r = sum.matrix_rank();
    if (r == E1.dim()) {
        return false;
    }
    if (r == 0) {
        return true;
    }
    const Tensor U = sum.svd()[0];
    const Tensor origin = E1.Q().zeros_like({r});
    return Ellipsoid(origin, aux_subspace_shape(U, E1.Q(), r), E1.tol())
        .is_bigger(Ellipsoid(origin, aux_subspace_shape(U, E2.Q(), r), E2.tol()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::is_bigger(const Ellipsoid &E2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_pair(*this, E2, "is_bigger");
    }

    // 1. tolerance
    const double tol = std::min(tol_, E2.tol());
    // 2. full dimension: Loewner order
    if (is_full_dim()) {
        return aux_loewner(Q_, E2.Q(), tol);
    }
    // 3. the other is full dimension
    if (E2.is_full_dim()) {
        return false;
    }
    // 4. both degenerate: compare in the subspace that both span
    return aux_bigger_in_subspace(*this, E2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
