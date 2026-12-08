// ellipsoid - an ellipsoid that contains a bounded polytope
//
// Method "outer" is the covariance ellipsoid of the vertices (Ellipsoid::enclose_points). The empty
// set gives the empty ellipsoid. The minimum-volume ellipsoid and the largest inscribed one are
// semidefinite programs, for which no solver is available: Error::not_supported. Not a batch.
//
// Syntax:
//           E = P.ellipsoid();
//           E = P.ellipsoid(method);
//
// Inputs:
//           P - bounded polytope of dimension n, not a batch
//           method - which ellipsoid is returned (optional):
//             "outer" (default)   the covariance ellipsoid of the vertices
//             "outer:min-vol"     Error::not_supported
//             "inner"             Error::not_supported
//
// Outputs:
//           E - an ellipsoid that contains the set
//
// See also: Polytope::zonotope, Ellipsoid::enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@polytope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cont_set/polytope/private/priv.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::ellipsoid are wrong.
void aux_check_inputs(const std::string &method) {
    if (!(method == "outer" || method == "outer:min-vol" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "ellipsoid: the method must be outer, outer:min-vol or inner, got '" + method +
                      "'");
    }
    if (!(method == "outer")) {
        CORA_FAIL(Error::not_supported,
                  "ellipsoid: '" + method +
                      "' is a semidefinite program, which has no solver here");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Polytope::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. the backend of the points
    const Tensor &like = is_h_rep() ? A_ : V_;
    // 2. a single, bounded set
    priv_require_enclosable(*this, "ellipsoid", "an ellipsoid");
    // 3. the empty set has the empty ellipsoid
    if (representsa("emptySet", machine_eps(like.dtype()))) {
        return Ellipsoid::empty(dim());
    }
    // 4. the ellipsoid around the vertices
    return Ellipsoid::enclose_points(
        priv_points_tensor(like, dim(), priv_polytope_vertices(*this)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
