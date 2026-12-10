// vertices - the vertices of a constrained zonotope, exactly
//
// Without constraints the zonotope's. With constraints the vertex candidates
// (priv_vertex_candidates) contain the vertices and are reduced to them: by their convex hull in
// the plane (priv_plane_hull, counter-clockwise), by their extreme points (Polytope::vertices) in
// any other dimension. The empty set has none (p = 0). A template method is not ported. A set with
// constraints is not a batch.
//
// Syntax:
//           V = cz.vertices();
//
// Inputs:
//           cz - a constrained zonotope of dimension n
//
// Outputs:
//           V - the vertices (batch..., p, n), counter-clockwise in the plane
//
// See also: ContSet::vertices, priv_vertex_candidates, Zonotope::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cont_set/cont_set/private/priv_plane_hull.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ConZonotope::vertices_impl() const {
    // 1. no constraint: the zonotope's
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_).vertices();
    }
    // 2. the candidates (n, K), which contain the vertices
    const Tensor V = priv_vertex_candidates(*this);
    // 3. in the plane their hull, counter-clockwise
    if (dim() == 2) {
        return priv_plane_hull({V.matrix_transpose()}, V);
    }
    // 4. none: the empty set
    if (V.size(-1) == 0) {
        return V.matrix_transpose();
    }
    // 5. elsewhere their extreme points
    return Polytope(V.matrix_transpose()).vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
