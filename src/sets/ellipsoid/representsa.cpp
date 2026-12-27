// representsa - whether an ellipsoid is a set of another class
//
// The answer follows from the dimension and the shape Q: a point (Q = 0) or a ball (Q = r^2 I). A
// flat ellipsoid of rank one is a segment, for which "zonotope" and the like still answer false.
// The types polyZonotope, polygon and parallelotope are refused. A batch is refused.
//
// Syntax:
//           res = E.representsa(type);
//           res = E.representsa(type, tol);
//
// Inputs:
//           E - an ellipsoid of dimension n, not a batch
//           type - the class to compare with:
//             "origin"         Q = 0 and q = 0
//             "point"          Q = 0
//             "capsule"        dimension 1, a point or a ball
//             "conHyperplane"  dimension 1 or a point
//             "conZonotope"    dimension 1 or a point
//             "interval"       dimension 1 or a point
//             "polytope"       dimension 1 or a point
//             "zonoBundle"     dimension 1 or a point
//             "zonotope"       dimension 1 or a point
//             "hyperplane"     dimension 1 and a point
//             "emptySet"       the empty ellipsoid, which is every type that has an empty set
//             "ellipsoid", "conPolyZono", "levelSet", "convexSet": always
//             "halfspace", "probZonotope", "fullspace": never
//             "polyZonotope", "polygon", "parallelotope": refused
//           tol - how far a semi-axis, the center or two radii may be off; optional, default 0
//
// Outputs:
//           res - whether the ellipsoid is such a set
//
// See also: is_full_dim, Capsule::representsa

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@ellipsoid/representsa_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_set_type.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// Whether every entry of x is at most tol in magnitude.
bool aux_zero(const Tensor &x, double tol) { return x.numel() == 0 || x.abs().max().item() <= tol; }

/// Whether the shape Q is r^2 I: no entry off the diagonal, and radii that differ by at most tol.
bool aux_ball(const Tensor &Q, double tol) {
    const std::vector<double> q = Q.data(), r = Q.diagonal().sqrt().data();
    const std::size_t n = r.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && q[i * n + j] != 0) {
                return false;
            }
        }
    }
    return aux_zero(Q.diagonal().sqrt() - r[0], tol);
}

/// Whether the ellipsoid, which is not empty, is the set of the type.
bool aux_by_type(const Ellipsoid &E, const std::string &type, bool point, double tol) {
    if (type == "point" || type == "origin") {
        return point && (type == "point" || aux_zero(E.q(), tol));
    }
    // a set with flat sides is one of dimension 1 or a point, a hyperplane of dimension 1 is both
    const bool line = E.dim() == 1;
    if (priv_type_in(type, {"conHyperplane", "conZonotope", "interval", "polytope", "zonoBundle",
                            "zonotope", "capsule"})) {
        return line || point || (type == "capsule" && aux_ball(E.Q(), tol));
    }
    if (type == "hyperplane") {
        return line && point;
    }
    // what every ellipsoid is; none is any other type
    return priv_type_in(type, {"ellipsoid", "conPolyZono", "levelSet", "convexSet"});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the type is unknown or refused, the tolerance is negative or the set is a batch.
void aux_check_inputs(const std::string &type, const Tol &tol_arg, const Tensor &q) {
    if (!priv_is_set_type(type)) {
        CORA_FAIL(Error::wrong_value, "'" + type + "' is no class of sets");
    }
    check_tol(tol_arg, q.dtype());
    if (q.ndim() != 1) {
        CORA_FAIL(Error::not_supported, "it supports a single ellipsoid, not a batch");
    }
    if (priv_type_in(type, {"polyZonotope", "polygon", "parallelotope"})) {
        CORA_FAIL(Error::not_supported,
                  "the comparison of an ellipsoid with '" + type + "' is not supported");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Ellipsoid::representsa(const std::string &type, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, tol_arg, q());
    }

    // 1. the empty ellipsoid is every set that can be empty
    if (is_empty()) {
        return !priv_type_in(type, {"origin", "point", "fullspace"});
    }
    // 2. the tolerance: exact unless the caller says else
    const Tol given = tol_arg || current_tolerance() ? tol_arg : Tol(0.0);
    const double tol = priv_finite_tol(given, q().dtype(), *this);
    // 3. a point: every semi-axis at most tol
    const bool point = tol > 0 ? aux_zero(Q().diagonal().sqrt(), tol) : aux_zero(Q(), 0.0);
    // 4. what the type asks for
    return aux_by_type(*this, type, point, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
