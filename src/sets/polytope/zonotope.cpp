// zonotope - a zonotope that contains a bounded polytope
//
// Method "outer" is the parallelotope along the axes of an ellipsoid E = (c, Q): with R = sqrt(Q)
// the box around R^+ (P - c) is exact from the vertices, and the zonotope is c + R times that box.
// E is the covariance ellipsoid of the vertices (docs/cora-differences.md has the largest
// inscribed ellipsoid, a semidefinite program); every E gives an enclosure. R^n and unbounded sets
// are Error::special_error; the empty set has no zonotope. Not a batch.
//
// Syntax:
//           Z = P.zonotope();
//           Z = P.zonotope(method);
//
// Inputs:
//           P - bounded polytope of dimension n, not a batch
//           method - which zonotope is returned (optional):
//             "outer" (default)   a zonotope that contains the set
//             "inner"             Error::not_supported
//             "exact"             Error::not_supported
//
// Outputs:
//           Z - a zonotope that contains the set
//
// Guarantee: outer
//
// See also: Polytope::zono_bundle, Polytope::ellipsoid, Polytope::interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Niklas Kochdumper
// CORA: contSet/@polytope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/polytope/private/priv.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The square root of a symmetric positive semidefinite matrix, by its eigendecomposition.
Tensor aux_sqrtm(const Tensor &Q) {
    const auto [values, vectors] = Q.eigh();
    const Tensor roots = values.maximum(0.0).sqrt();
    return vectors.multiply(roots.matrix_transpose()).matmul(vectors.matrix_transpose());
}


/// A polytope in halfspace form as a constrained zonotope that holds it.
std::vector<HeldSet> aux_held(const Polytope &P) {
    return {{priv_host_con_zonotope(P.con_zonotope("exact:supportFunc"))}};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::zonotope are wrong.
void aux_check_inputs(const std::string &method) {
    if (!(method == "outer" || method == "inner" || method == "exact")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be exact, outer or inner, got '" + method + "'");
    }
    if (!(method == "outer")) {
        CORA_FAIL(Error::not_supported, "the method '" + method + "' is not supported");
    }
}

/// Fails for the empty set: it is no zonotope.
void aux_require_points(const Polytope &self) {
    if (priv_polytope_is_empty(self)) {
        CORA_FAIL(Error::special_error, std::string("The empty set is no zonotope."));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Polytope::zonotope(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
        priv_check_range({A_, b_, Ae_, be_, V_});
    }

    // 1. the source must be a single, bounded set
    priv_require_enclosable(*this, "a zonotope");
    // 2. that is not empty
    aux_require_points(*this);
    // 3. the vertices as columns
    const Tensor V = priv_points_tensor(is_h_rep() ? A_ : V_, dim(), priv_polytope_vertices(*this))
                         .matrix_transpose();
    // 4. the axes of the covariance ellipsoid, and the box around the vertices in them
    const Ellipsoid E = Ellipsoid::enclose_points(V.matrix_transpose());
    // 5. the axes
    const Tensor R = aux_sqrtm(E.Q()), q = E.q().expand_dims(-1);
    // 6. the vertices in them
    const Tensor Y = R.pinv().matmul(V - q);
    // 7. their box
    const Tensor lower = Y.min(-1, true), upper = Y.max(-1, true);
    // 8. center and radius
    const Tensor center = (upper + lower) * 0.5, radius = (upper - lower) * 0.5;
    // 9. the zonotope
    const Zonotope Z((q + R.matmul(center)).squeeze(-1),
                     (R.multiply(radius.matrix_transpose())).matrix_transpose());
    // 10. checked: it is proved to hold the halfspace form
    return linprog_checked() && is_h_rep() ? priv_proved_to_hold(Z, aux_held(*this)) : Z;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
