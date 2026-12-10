// vertices - the vertices of a set, exact or an enclosure
//
// The class gives its vertices as a tensor (batch..., p, n) on its backend, in any dimension: the
// true vertices of a polytopic set (interval, zonotope, polytope, constrained zonotope, zonotope
// bundle, polygon), and for a curved set (ellipsoid, capsule, polynomial zonotope, constrained
// polynomial zonotope) points whose convex hull contains it. In the plane they are an ordered
// outline, counter-clockwise, non-convex for a non-convex set (a polygon, a polynomial zonotope);
// several regions are separated by a NaN row. A member of a batch with fewer vertices repeats its
// last, which leaves its outline unchanged; an empty member is rows of NaN. Error::not_supported
// for a set of dimension 0 or of matrices. The plot draws the outline, Polygon(S) is its polygon.
//
// Syntax:
//           V = S.vertices();
//
// Inputs:
//           S - a set of dimension n
//
// Outputs:
//           V - the vertices (batch..., p, n), an ordered outline in the plane
//
// See also: project, Zonotope::vertices, plotting::plot

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@contSet/vertices.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_matrix_set.h"
#include "cora/cont_set/cont_set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ContSet::vertices are wrong.
void aux_check_inputs(const ContSet &self) {
    if (!(self.dim() >= 1 && !priv_is_matrix_set(self))) {
        CORA_FAIL(Error::not_supported,
                  "vertices: needs a set of vectors of at least one dimension, this one has " +
                      std::to_string(self.dim()) + " dimensions or holds matrices");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ContSet::vertices() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the class checks the rest
    checks.hand_over();

    // 2. the class operation
    return vertices_impl();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
