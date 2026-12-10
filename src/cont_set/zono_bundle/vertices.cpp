// vertices - the vertices of a zonotope bundle, exactly
//
// The vertices of the constrained zonotope of the bundle, in any dimension. CORA intersects the
// polytopes of the members; the set is the same. Not a batch.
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

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ZonoBundle::vertices_impl() const {
    // 1. the vertices of the intersection of the members
    return con_zonotope().vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
