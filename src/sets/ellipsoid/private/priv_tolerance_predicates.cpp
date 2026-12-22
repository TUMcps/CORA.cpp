// priv_tolerance_predicates - full dimension and containment of ellipsoids up to a tolerance
//
// Numerical answers, not proofs. Full dimension: Q has rank n, where singular values up to tol
// times the largest count as zero. Containment: the largest generalized eigenvalue of Q2 against
// Q1 is below 1 + tol or equal to it up to tol, tol the least tolerance of the two. If E1 is not
// full-dimensional the comparison is made in the subspace that Q1 + Q2 spans, and the answer is
// false if E2 is full-dimensional. In dimension 1 the ellipsoids are compared (the MATLAB
// implementation answers true, docs/cora-differences.md).
//
// Syntax:
//           bool res = priv_is_full_dim_tolerance(E, tol);
//           bool res = priv_is_bigger_tolerance(E1, E2);
//
// Inputs:
//           E - ellipsoid of dimension n, possibly a batch
//           tol - relative size below which a singular value of Q is zero
//           E1, E2 - single nonempty ellipsoids of dimension n
//
// Outputs:
//           res - true if E has an interior, or E2 - q2 lies in E1 - q1
//
// See also: Ellipsoid::is_full_dim, Ellipsoid::is_bigger

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Victor Gassmann
// CORA.cpp: coracpp/ellipsoid/tolerance_predicates

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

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
    // both in the units of the first, so the tolerance is relative to the size of the sets
    const double size = Q1.abs().max().item();
    const double ratio = priv_simdiag(Q1 / size, Q2 / size, tol).second.diagonal().max().item();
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
    return priv_is_bigger_tolerance(Ellipsoid(origin, aux_subspace_shape(U, E1.Q(), r), E1.tol()),
                                    Ellipsoid(origin, aux_subspace_shape(U, E2.Q(), r), E2.tol()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_is_full_dim_tolerance(const Ellipsoid &E, double tol) {
    // 1. empty: no
    if (priv_is_empty(E)) {
        return false;
    }
    // 2. full rank
    const Tensor full = priv_rank(E.Q(), tol).equal(E.Q().ones_like({1, 1}) * double(E.dim()));
    // 3. all members
    return full.reshape({full.numel()}).all(0).item() != 0.0;
}

bool priv_is_bigger_tolerance(const Ellipsoid &E1, const Ellipsoid &E2) {
    // 1. tolerance
    const double tol = std::min(E1.tol(), E2.tol());
    // 2. full dimension: Loewner order
    if (priv_is_full_dim_tolerance(E1, E1.tol())) {
        return aux_loewner(E1.Q(), E2.Q(), tol);
    }
    // 3. the other is full dimension
    if (priv_is_full_dim_tolerance(E2, E2.tol())) {
        return false;
    }
    // 4. both degenerate: compare in the subspace that both span
    return aux_bigger_in_subspace(E1, E2);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
