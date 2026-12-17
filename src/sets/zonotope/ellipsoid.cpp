// ellipsoid - an ellipsoid that contains a zonotope or lies in it
//
// The zonotope has n independent generators G (n, n), one per row, and the ellipsoid has the center
// of the zonotope and the shape matrix
//
//           Q = n G' G   (outer modes),   Q = G' G   (inner modes)
//
// A zonotope without generators, or with generators of length 0, is a point: Q = 0. Any other
// zonotope of more than n generators that span the space has the norm-based ellipsoids of [1]:
//
//           outer:norm   Q = (lambda + tol)^2 m G' G, lambda the largest norm of a point of
//                        (m G' G)^(-1/2) (zonotope of G), by the exact norm (at most 24 generators)
//           inner:norm   Q = l^2 G' G, l the distance to the boundary of (G' G)^(-1/2) (zonotope of
//           G)
//
// The minimal-volume ellipsoids ("outer:exact", "inner:exact"), the bound by a semidefinite program
// ("outer:norm_bnd" for more than n generators) and fewer than n independent generators:
// Error::not_supported. Not a batch.
//
// Syntax:
//           E = Z.ellipsoid();
//           E = Z.ellipsoid(method);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch, with n independent generators or none
//           method - which ellipsoid is returned (optional):
//             "outer:norm_bnd" (default)   the ellipsoid through the corners, n G' G
//             "outer:exact"                the same for n independent generators
//             "outer:norm"                 the same for n independent generators, else by the norm
//             "inner:exact"                the ellipsoid inside the zonotope, G' G, for n
//             generators "inner:norm"                 the same for n generators, else by the
//             distance
//
// Outputs:
//           E - the ellipsoid with the center of Z and the shape matrix Q
//
// See also: polytope, Ellipsoid::Ellipsoid
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5
// Written:       07-December-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@zonotope/ellipsoid.m
// CORA: contSet/@zonotope/private/priv_encEllipsoid.m
// CORA: contSet/@zonotope/private/priv_inscEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::ellipsoid are wrong.
void aux_check_inputs(const Zonotope &Z, const std::string &method) {
    if (!(method == "outer:exact" || method == "outer:norm" || method == "outer:norm_bnd" ||
          method == "inner:exact" || method == "inner:norm")) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a zonotope converts one at a time, not as a batch"));
    }
}

/// The inverse of the symmetric square root of the positive definite matrix Q.
Tensor aux_inverse_root(const Tensor &Q) {
    const auto [values, vectors] = Q.eigh();
    const Tensor scale = values.ones_like().divide(values.sqrt());
    return vectors.multiply(scale).matmul(vectors.matrix_transpose());
}

/// The shape matrix of the norm-based ellipsoid ([1], Section 4) of the zonotope of the
/// n-dimensional generators G (m, n), m > n spanning the space: the outer one if `outer`, else the
/// inner one.
Tensor aux_norm_ellipsoid(const Tensor &G, bool outer, double tol) {
    // 1. the ellipsoid E0 of the generators, the transformation that turns it into the unit ball
    const int64_t m = G.shape()[0];
    const Tensor E0 = G.matrix_transpose().matmul(G);
    const Tensor Q0 = outer ? E0 * double(m) : E0;
    const Tensor transformed = G.matmul(aux_inverse_root(Q0));
    // 2. outer: the largest norm of a point of it, the ball of that radius; inner: the largest ball
    if (outer) {
        const double lambda =
            priv_norm_exact(
                transformed.slice(-2, 0, 1).reshape({transformed.shape()[1]}).zeros_like(),
                transformed)
                .vector_norm(Tensor::Norm::two, -1)
                .item();
        return Q0 * ((lambda + tol) * (lambda + tol));
    }
    const double l =
        Zonotope(transformed.slice(-2, 0, 1).reshape({transformed.shape()[1]}).zeros_like(),
                 transformed)
            .minnorm()
            .first.item();
    return Q0 * (l * l);
}

/// Fails unless the zonotope has n independent generators, the one that converts without an SDP;
/// an algorithm that cannot go on fails, checks or not.
void aux_require_independent(const Tensor &G, int64_t n) {
    if (!(G.size(-2) == n && G.matrix_rank() == n)) {
        CORA_FAIL(
            Error::not_supported,
            std::string("only a zonotope of n independent generators converts without an SDP"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Zonotope::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method);
    }

    // 1. the generators are the rows of G (m, n): G' G is the matrix of the columns' G G'
    const Tensor &c = center(), &G = generators();
    // 2. dimension
    const int64_t n = dim();
    // 3. a point: no generator, or generators of length 0
    if (G.size(-2) == 0 || G.abs().max().item() == 0.0) {
        return Ellipsoid(c, c.zeros_like({n, n}));
    }
    // 4. more generators than dimensions: the norm-based ellipsoids need no SDP
    if (G.size(-2) > n && G.matrix_rank() == n && method.size() > 5 &&
        method.compare(method.size() - 5, 5, ":norm") == 0) {
        return Ellipsoid(
            c, aux_norm_ellipsoid(G, method.rfind("outer", 0) == 0, Ellipsoid::empty(1).tol()));
    }
    // 5. otherwise only independent generators convert without an SDP
    aux_require_independent(G, n);
    // 6. the ellipsoid through the corners is n times larger than the inscribed one
    const double factor = method.rfind("outer", 0) == 0 ? static_cast<double>(n) : 1.0;
    // 7. the ellipsoid
    return Ellipsoid(c, G.matrix_transpose().matmul(G) * factor);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
