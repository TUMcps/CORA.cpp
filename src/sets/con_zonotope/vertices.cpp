// vertices - the vertices of a constrained zonotope, exactly
//
// Without constraints the zonotope's. With constraints the vertex candidates
// (priv_vertex_candidates) contain the vertices and are reduced to them: by their convex hull in
// the plane (priv_plane_hull, counter-clockwise), by their extreme points (Polytope::vertices) in
// any other dimension. The empty set has none (p = 0). A template method is not ported. A set with
// constraints is not a batch. While the programs are checked (linprog_checked), every point is
// proved to lie in the set up to rounding (priv_points_proved).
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

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_plane_hull.h"
#include "sets/cont_set/private/priv_require_proved.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ConZonotope::vertices_impl() const {
    // 1. the data in a range where no point is lost
    priv_check_range({c_, G_, A(), b()});
    // 2. no constraint: the zonotope's
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_).vertices();
    }
    // 3. the candidates (n, K), which contain the vertices
    const Tensor V = priv_vertex_candidates(*this);
    // 4. none: the empty set
    if (V.size(-1) == 0) {
        return dim() == 2 ? priv_plane_hull({V.matrix_transpose()}, V) : V.matrix_transpose();
    }
    // 5. in the plane their hull, counter-clockwise, elsewhere their extreme points
    Tensor points = dim() == 2 ? priv_plane_hull({V.matrix_transpose()}, V)
                               : Polytope(V.matrix_transpose()).vertices();
    // 6. checked: points of the set
    priv_require_proved([&] { return priv_points_proved(priv_host_con_zonotope(*this), points); });
    return points;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
