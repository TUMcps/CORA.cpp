// priv - the private functions of ellipsoid, as CORA's @ellipsoid/private and its helpers
//
// Not for callers of the class: the operations of the class use them.
//
// Syntax:
//           bool empty = priv_is_empty(E);
//           Tensor r = priv_rank(E.Q(), E.tol());
//           auto [T, D] = priv_simdiag(Q1, Q2, tol);
//
// See also: ellipsoid.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/global/tensor/tensor.h"

#include <utility>

namespace cora::sets {
// Predicates --------------------------------------------------------------------------------------

/// Whether E is the empty ellipsoid: every member is flagged in its empty mask.
bool priv_is_empty(const Ellipsoid &E);

/// Whether the shape matrix of the unbatched E is zero up to eps: E is a point (CORA's
/// representsa_(E, 'point', eps)).
bool priv_is_point(const Ellipsoid &E);

/// Why two ellipsoids are refused by an operation that decides for single, nonempty ones: unequal
/// dimensions, a batch, an empty ellipsoid (the identifier and text), if any.
void priv_check_pair(const Ellipsoid &E1, const Ellipsoid &E2, const char *operation);

/// Why a batch is refused by an operation that decides per ellipsoid (the identifier and text of
/// the Error::not_supported), if Q has batch axes.
void priv_check_unbatched(const Ellipsoid &E, const char *operation);


// Linear algebra ----------------------------------------------------------------------------------

/// The rank of the symmetric matrices Q (..., n, n) as CORA's rank(E): the singular values above
/// tol times the largest; as a count (..., 1, 1).
Tensor priv_rank(const Tensor &Q, double tol);

/// The simultaneous diagonalization of two symmetric matrices, the first positive definite (CORA's
/// simdiag): T with T M1 T' = I and D = T M2 T' diagonal. Error::special_error unless the
/// matrices are symmetric up to tol, M1 has eigenvalues at least tol and M2 at least -tol.
std::pair<Tensor, Tensor> priv_simdiag(const Tensor &M1, const Tensor &M2, double tol);

/// The generators of Q (..., n, n), U sqrt(D) from Q = U D U' (G G' = Q), one per column of the
/// matrix (n, n): the kernel of Ellipsoid::generators, which returns them as rows (n, n).
Tensor priv_generator_columns(const Tensor &Q);

/// The factor U_r sqrt(D_r) (n, r) of the unbatched, nonempty E, r its rank: a matrix G with
/// G G' = Q, one generator per column (no columns for a point).
Tensor priv_range_factor(const Ellipsoid &E);

/// The ellipsoid norm of the points p (..., n, 1), one per column, as (..., 1, 1): the kernel of
/// Ellipsoid::ellipsoid_norm, which takes the points as rows.
Tensor priv_ellipsoid_norm(const Ellipsoid &E, const Tensor &p);

/// The shape matrix M Q M' of the image of an ellipsoid under M, symmetrized (CORA's mtimes).
Tensor priv_congruence(const Tensor &M, const Tensor &Q);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
