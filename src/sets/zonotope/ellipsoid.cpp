// ellipsoid - an ellipsoid that contains a zonotope or lies in it
//
// The ellipsoid has the center of the zonotope. For r independent generators G, one per row, that
// span an r-dimensional space its shape matrix is
//
//           Q = r G' G   (outer methods),   Q = G' G   (inner methods),
//
// the ellipsoids of least volume around and of greatest volume inside. For more generators "exact"
// is that ellipsoid by a semidefinite program (outer: around the vertices, inner: in the facets, so
// both only for few generators), and "norm" is by the zonotope norm [1]: Q = (lambda + tol)^2 m G'
// G with the largest norm lambda of a point of (m G' G)^(-1/2) Z, or Q = l^2 G' G with the distance
// l to the boundary of (G' G)^(-1/2) Z. A zonotope that spans less than the space gives the
// ellipsoid of its span; one without generators is a point. Not a batch.
//
// Syntax:
//           E = Z.ellipsoid();
//           E = Z.ellipsoid(method);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           method - which ellipsoid is returned (optional):
//             "outer:norm_bnd" (default)   by the upper bound "ub_convex" of the norm
//             "outer:exact"                of least volume
//             "outer:norm"                 by the exact norm, at most 24 generators
//             "inner:exact"                of greatest volume
//             "inner:norm"                 by the distance to the boundary
//
// Outputs:
//           E - the ellipsoid with the center of Z and the shape matrix Q
//
// See also: polytope, Ellipsoid::Ellipsoid
//
// References:
//    [1] V. Gassmann, M. Althoff. "Scalable zonotope-ellipsoid conversions using the Euclidean
//        zonotope norm", ACC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.6
// Written:       07-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@zonotope/ellipsoid.m
// CORA: contSet/@zonotope/private/priv_MVEE.m
// CORA: contSet/@zonotope/private/priv_MVIE.m
// CORA: contSet/@zonotope/private/priv_encEllipsoid.m
// CORA: contSet/@zonotope/private/priv_inscEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::ellipsoid are wrong.
void aux_check_inputs(const Zonotope &Z, const std::string &method) {
    if (!methods::zonotope_ellipsoid().has(method)) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a zonotope converts one at a time, not as a batch"));
    }
}


// The shape ---------------------------------------------------------------------------------------

/// The inverse of the symmetric square root of the positive definite matrix Q.
Tensor aux_inverse_root(const Tensor &Q) {
    const auto [values, vectors] = Q.eigh();
    // the eigenvalues are a column: each scales its eigenvector
    const Tensor scale = values.ones_like().divide(values.sqrt()).matrix_transpose();
    return vectors.multiply(scale).matmul(vectors.matrix_transpose());
}

/// The shape matrix of the norm-based ellipsoid ([1], Section 4) of the zonotope of the
/// n-dimensional generators G (m, n), m > n spanning the space, by a method "...:norm...".
Tensor aux_norm_ellipsoid(const Tensor &G, const std::string &method, double tol) {
    // 1. the ellipsoid E0 of the generators, the transformation that turns it into the unit ball
    const int64_t m = G.shape()[0];
    const bool outer = method != "inner:norm";
    const Tensor E0 = G.matrix_transpose().matmul(G);
    const Tensor Q0 = outer ? E0 * double(m) : E0;
    const Tensor transformed = G.matmul(aux_inverse_root(Q0));
    // 2. outer: the largest norm of a point of it, the ball of that radius; inner: the largest ball
    if (method == "outer:norm_bnd") {
        const double lambda = priv_norm_ub(transformed);
        return Q0 * (lambda * lambda);
    }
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

/// The ellipsoid of greatest volume inside the zonotope of center 0 and the generators G (m, n)
/// that span the space.
Ellipsoid aux_inscribed(const Tensor &G) {
    const Tensor origin = G.zeros_like({G.shape()[1]});
    const auto [A, b] = priv_zonotope_halfspaces_full(Zonotope(origin, G));
    const HullFrame frame = priv_hull_frame(origin.expand_dims(-1), G.matrix_transpose());
    return priv_max_volume(A, b.squeeze(-1), frame, default_tol(G.dtype()));
}

/// The shape matrix of the ellipsoid of the zonotope of the generators G (m, n) that span the
/// space, by the method.
Tensor aux_shape(const Tensor &G, const std::string &method) {
    const int64_t n = G.shape()[1];
    const bool outer = method.rfind("outer", 0) == 0;
    // independent generators: the ellipsoid through the corners, or n times smaller the inscribed
    if (G.shape()[0] == n) {
        return G.matrix_transpose().matmul(G) * (outer ? double(n) : 1.0);
    }
    if (method == "outer:exact") {
        const Zonotope Z(G.zeros_like({n}), G);
        return Ellipsoid::enclose_points(Z.vertices(), "min-vol").Q();
    }
    if (method == "inner:exact") {
        return aux_inscribed(G).Q();
    }
    return aux_norm_ellipsoid(G, method, Ellipsoid::empty(1).tol());
}

/// Whether E is proved to hold the zonotope: by the weights of the norm bound, else by its corners
/// if it has at most ten generators.
bool aux_held(const Ellipsoid &E, const Zonotope &Z) {
    return E.contains(Z, "approx", 0.0) || (Z.nr_generators() <= 10 && E.contains(Z, "exact", 0.0));
}

/// The ellipsoid of a zonotope that has all of the space as its span; an outer one is proved to
/// hold it while the programs are checked.
Ellipsoid aux_full(const Zonotope &Z, const Tensor &G, const std::string &method) {
    const Ellipsoid E(Z.center(), aux_shape(G, method));
    if (method.rfind("outer", 0) != 0) {
        return E;
    }
    return priv_proved_around(E, [&](const Ellipsoid &R) { return aux_held(R, Z); });
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_ellipsoid_by(const Zonotope &Z, const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. the generators of length above 0 are the rows of G (m, n)
    const int64_t n = Z.dim();
    const Tensor &c = Z.center();
    const Tensor G = Z.compact("zeros", 0.0).generators();
    // 2. none: a point
    if (G.size(-2) == 0) {
        return Ellipsoid(c, c.zeros_like({n, n}));
    }
    // 3. the dimension of their span
    const int64_t r = G.matrix_rank();
    // 4. all of the space
    if (r == n) {
        return aux_full(Z, G, method);
    }
    // 5. else in an orthonormal basis of their span
    const Tensor T = G.matrix_transpose().svd()[0].slice(1, 0, r);
    return Ellipsoid(c, priv_congruence(T, aux_shape(G.matmul(T), method)));
}


Ellipsoid Zonotope::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, method);
        priv_check_range({c_, G_});
    }

    // 1. by the method of that name, of the library or an own one
    return methods::zonotope_ellipsoid().call(method, *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
