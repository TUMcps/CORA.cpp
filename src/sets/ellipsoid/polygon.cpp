// polygon - a polygon with N vertices on the boundary of a planar ellipsoid
//
// The vertices are the boundary points of Ellipsoid::boundary, N = 1000 by default; the polygon
// is their convex hull and lies in the ellipsoid. A point ellipsoid gives the polygon of its
// center.
//
// Syntax:
//           pgon = E.polygon();
//           pgon = E.polygon(N);
//           Polygon pgon(E);
//
// Inputs:
//           E - ellipsoid of dimension 2, single and not empty
//           N - number of vertices, at least 3; optional, default 1000
//
// Outputs:
//           pgon - the polygon
//
// Guarantee: inner
//
// See also: boundary, vertices

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polygon/polygon.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::polygon are wrong.
void aux_check_inputs(const Ellipsoid &self, int64_t N) {
    if (!(self.dim() == 2)) {
        CORA_FAIL(Error::wrong_value, std::string("the ellipsoid must be two-dimensional"));
    }
    if (!(N >= 3)) {
        CORA_FAIL(Error::wrong_value,
                  "a polygon needs at least 3 vertices, got " + std::to_string(N));
    }
    if (!(!priv_is_empty(self))) {
        CORA_FAIL(Error::empty_set, std::string("the ellipsoid is empty"));
    }
    priv_check_unbatched(self);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Ellipsoid::polygon(int64_t N) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, N);
    }

    // 1. only the center remains: a point has a polygon of one vertex
    if (priv_is_point(*this)) {
        return Polygon(q_.expand_dims(0));
    }
    // 2. else the polygon of the boundary points
    return Polygon(boundary(N).first);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
