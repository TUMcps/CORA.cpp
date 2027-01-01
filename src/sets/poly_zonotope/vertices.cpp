// vertices - an outline around a polynomial zonotope, non-convex in the plane (an enclosure)
//
// In the plane the set is halved four times along its longest generator (priv_plane_pieces), and
// the outer outline of the union of the zonotopes of the 16 pieces (priv_union_outline) is the
// polygon around it, counter-clockwise and non-convex where the set is; its convex hull contains
// the set. In any other dimension the vertices of the zonotope zonotope(). The points need not lie
// on the boundary; several regions are separated by a NaN row.
//
// Syntax:
//           V = pZ.vertices();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           V - points (p, n) whose convex hull contains pZ, an ordered outline in the plane
//
// See also: ContSet::vertices, zonotope, split_longest_gen

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/cont_set/private/priv_union_outline.h"
#include "sets/poly_zonotope/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::vertices_impl() const {
    // 1. the data in a range where no point is lost
    priv_check_range({c_, G_, GI_});
    // 2. in the plane the outline of the zonotopes of the pieces after the halvings
    if (dim() == 2) {
        return priv_union_outline(priv_plane_pieces(*this), c_);
    }
    // 3. elsewhere the vertices of the zonotope
    return priv_zonotope(*this).vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
