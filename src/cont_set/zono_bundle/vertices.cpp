// vertices - the vertices of a zonotope bundle (plane and space)
//
// The vertices of the constrained zonotope of the bundle. CORA intersects the polytopes of the
// members; the set is the same. Not a batch.
//
// Syntax:
//           std::vector<Outline> V = bundle.vertices();
//           auto V3 = bundle.vertices_3d();
//
// Inputs:
//           -
//
// Outputs:
//           V - the vertices of a planar bundle, counter-clockwise
//           V3 - the vertices of a bundle in space, in no order
//
// See also: con_zonotope, ConZonotope::vertices

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonoBundle/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/zono_bundle/zono_bundle.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Outline> ZonoBundle::vertices_impl() const { return con_zonotope().vertices(); }

std::vector<std::vector<Point3>> ZonoBundle::vertices_3d_impl() const {
    // 1. the vertices of the intersection of the members
    return con_zonotope().vertices_3d();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
