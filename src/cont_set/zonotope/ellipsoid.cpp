// ellipsoid - an ellipsoid that contains a zonotope or lies in it
//
// The zonotope has n independent generators G (n, n), one per row, and the ellipsoid has the center
// of the zonotope and the shape matrix
//
//           Q = n G' G   (outer modes),   Q = G' G   (inner modes)
//
// A zonotope without generators, or with generators of length 0, is a point: Q = 0. Any other
// zonotope needs a semidefinite program: Error::not_supported. Not a batch.
//
// Syntax:
//           E = Z.ellipsoid();
//           E = Z.ellipsoid(method);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch, with n independent generators or none
//           method - which ellipsoid is returned (optional):
//             "outer:norm_bnd" (default)   the ellipsoid through the corners, n G' G
//             "outer:exact", "outer:norm"  the same as "outer:norm_bnd"
//             "inner:exact", "inner:norm"  the ellipsoid inside the zonotope, G' G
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
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@zonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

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
        CORA_FAIL(Error::wrong_value, "Ellipsoid: unknown method '" + method + "'");
    }
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("Ellipsoid: a zonotope converts one at a time, not as a batch"));
    }
}

/// Fails unless the zonotope has n independent generators, the one that converts without an SDP;
/// an algorithm that cannot go on fails, checks or not.
void aux_require_independent(const Tensor &G, int64_t n) {
    if (!(G.size(-2) == n && G.matrix_rank() == n)) {
        CORA_FAIL(
            Error::not_supported,
            std::string(
                "Ellipsoid: only a zonotope of n independent generators converts without an SDP"));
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
    // 4. only independent generators convert without an SDP
    aux_require_independent(G, n);
    // 5. the ellipsoid through the corners is n times larger than the inscribed one
    const double factor = method.rfind("outer", 0) == 0 ? static_cast<double>(n) : 1.0;
    // 6. the ellipsoid
    return Ellipsoid(c, G.matrix_transpose().matmul(G) * factor);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
