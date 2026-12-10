// vertices - an outline around a constrained polynomial zonotope (an enclosure)
//
// In the plane the outer outline (priv_union_outline) of the union of the zonotopes of the pieces
// of priv_constrained_plane_pieces: the set split four times along its longest generators, the
// pieces that cannot hold dropped; counter-clockwise, non-convex where the set is, several regions
// separated by a NaN row. In any other dimension the vertices of the zonotope zonotope(). The
// points need not lie on the boundary, and a set whose pieces all drop gives none (p = 0).
//
// Syntax:
//           V = cPZ.vertices();
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//
// Outputs:
//           V - points (p, n) whose convex hull contains cPZ, counter-clockwise in the plane
//
// See also: ContSet::vertices, zonotope, split_longest_gen

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cont_set/cont_set/private/priv_union_outline.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ConPolyZono::vertices_impl() const {
    // 1. elsewhere than the plane: the vertices of the zonotope
    if (dim() != 2) {
        return zonotope().vertices();
    }
    // 2. the outline of the zonotopes of the pieces, counter-clockwise
    return priv_union_outline(priv_constrained_plane_pieces(*this), poly_.center());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
