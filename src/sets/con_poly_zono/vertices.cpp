// vertices - an outline around a constrained polynomial zonotope (an enclosure)
//
// In the plane the factors that a constraint determines are fixed first
// (priv_analytical_elimination). Then the outer outline (priv_union_outline) of the union of the
// zonotopes of the pieces of priv_constrained_plane_pieces: each set split four times along its
// longest generators, the pieces that cannot hold dropped; counter-clockwise, non-convex where the
// set is, several regions separated by a NaN row. In any other dimension the vertices of the
// zonotope zonotope(). The points need not lie on the boundary, and a set whose pieces all drop
// gives none (p = 0).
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
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/cont_set/private/priv_union_outline.h"

#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The vertices of the pieces of every set that the determined factors leave.
std::vector<Tensor> aux_pieces(const ConPolyZono &set) {
    std::vector<Tensor> pieces;
    for (const ConPolyZono &S : priv_analytical_elimination(set)) {
        const std::vector<Tensor> of_set = priv_constrained_plane_pieces(S);
        pieces.insert(pieces.end(), of_set.begin(), of_set.end());
    }
    return pieces;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConPolyZono::vertices_impl() const {
    // 1. elsewhere than the plane: the vertices of the zonotope
    if (dim() != 2) {
        return zonotope().vertices();
    }
    // 2. the pieces of each set that the determined factors leave
    const std::vector<Tensor> pieces = aux_pieces(*this);
    // 3. their outline, counter-clockwise
    return priv_union_outline(pieces, poly_.center());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
