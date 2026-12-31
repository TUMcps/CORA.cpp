// ellipsoid - an ellipsoid that contains a bounded polytope or lies in it
//
// Method "outer" is the covariance ellipsoid of the vertices and "outer:min-vol" the ellipsoid of
// least volume around them (Ellipsoid::enclose_points); "inner" is the ellipsoid of greatest volume
// inside (priv_max_volume). They are flat where the polytope is. The empty set gives the empty
// ellipsoid. Every method computes the vertices. Not a batch.
//
// Syntax:
//           E = P.ellipsoid();
//           E = P.ellipsoid(method);
//
// Inputs:
//           P - bounded polytope of dimension n, not a batch
//           method - which ellipsoid is returned (optional):
//             "outer" (default)   the covariance ellipsoid of the vertices
//             "outer:min-vol"     the ellipsoid of least volume that contains the set
//             "inner"             the ellipsoid of greatest volume inside the set
//
// Outputs:
//           E - the ellipsoid
//
// See also: Polytope::zonotope, Ellipsoid::enclose_points

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       06-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@polytope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/polytope/private/priv.h"

#include <cmath>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::ellipsoid are wrong.
void aux_check_inputs(const std::string &method) {
    if (!methods::polytope_ellipsoid().has(method)) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be outer, outer:min-vol or inner, got '" + method + "'");
    }
}

/// The ellipsoid of greatest volume inside the polytope of the vertices V (p, n).
Ellipsoid aux_inner(const Polytope &P, const Tensor &V) {
    // a single vertex is the polytope
    const Tensor mean = V.mean(0, true).matrix_transpose();
    const Tensor directions = V.matrix_transpose() - mean;
    if (directions.matrix_rank() == 0) {
        return Ellipsoid(mean.squeeze(-1), V.zeros_like({V.shape()[1], V.shape()[1]}));
    }
    const Polytope::Constraints c = P.constraints();
    const double mass = std::sqrt(double(V.shape()[0]));
    const HullFrame frame = priv_hull_frame(mean, directions * (1.0 / mass));
    return priv_max_volume(c.A, c.b, frame, default_tol(V.dtype()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid priv_ellipsoid_by(const Polytope &P, const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. the backend of the points
    const Tensor &like = P.is_h_rep() ? P.A() : P.V();
    // 2. a single, bounded set
    priv_require_enclosable(P, "an ellipsoid");
    // 3. the empty set has the empty ellipsoid
    if (P.representsa("emptySet", machine_eps(like.dtype()))) {
        return Ellipsoid::empty(P.dim());
    }
    // 4. the ellipsoid inside or around the vertices
    const Tensor V = priv_points_tensor(like, P.dim(), priv_polytope_vertices(P));
    return method == "inner" ? aux_inner(P, V)
                             : Ellipsoid::enclose_points(V, method == "outer" ? "cov" : "min-vol");
}


Ellipsoid Polytope::ellipsoid(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
        priv_check_range({A_, b_, Ae_, be_, V_});
    }

    // 1. by the method of that name, of the library or an own one
    return methods::polytope_ellipsoid().call(method, *this);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
