// priv_certificates - CORALean's checks of full dimension and containment of shapes
//
// The floating-point tests that CORALean proves sound, at round-to-nearest: every operation and
// every order of summation as the definitions Zonotope.isFullDimWith, VPolytope.isFullDimWith,
// Ellipsoid.isFullDim and Ellipsoid.isBigger evaluate them, so the answers agree bit for bit with
// the oracle. A true is the proof; a false refutes nothing.
//
// Syntax:
//           bool res = priv_zonotope_full_dim_certificate(G);
//           bool res = priv_vertex_full_dim_certificate(V);
//           bool res = priv_ellipsoid_full_dim_certificate(Q);
//           bool res = priv_ellipsoid_bigger_certificate(Q1, Q2);
//
// See also: Zonotope::is_full_dim, Polytope::is_full_dim, Ellipsoid::is_bigger

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

namespace cora::sets {

/// Whether a right inverse of the generators (rows, (h, n)) proves an interior point.
bool priv_zonotope_full_dim_certificate(const Tensor &G);

/// Whether a right inverse of the bordered vertex matrix proves an interior point of the hull of
/// the vertices (rows, (p, n)).
bool priv_vertex_full_dim_certificate(const Tensor &V);

/// Whether Q (n, n) is symmetric and proved positive definite by its approximate Cholesky factor.
bool priv_ellipsoid_full_dim_certificate(const Tensor &Q);

/// Whether Q1 - Q2 is proved positive semidefinite, both symmetric (n, n): the centered ellipsoid
/// of Q2 then lies in that of Q1.
bool priv_ellipsoid_bigger_certificate(const Tensor &Q1, const Tensor &Q2);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
