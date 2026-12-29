// vertices - the vertices of a zonotope bundle, exactly
//
// The vertices of the constrained zonotope of the bundle, in any dimension. CORA intersects the
// polytopes of the members; the set is the same. Not a batch. While the programs are checked
// (linprog_checked), the points are proved to lie in every member up to rounding.
//
// Syntax:
//           V = bundle.vertices();
//
// Inputs:
//           bundle - a zonotope bundle of dimension n
//
// Outputs:
//           V - the vertices (p, n), counter-clockwise in the plane
//
// See also: con_zonotope, ConZonotope::vertices, ContSet::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/zono_bundle/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ZonoBundle::vertices_impl() const {
    // 1. the vertices of the intersection of the members
    Tensor points = con_zonotope().vertices();
    // 2. checked: points of it
    priv_require_in_bundle(*this, points);
    return points;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
