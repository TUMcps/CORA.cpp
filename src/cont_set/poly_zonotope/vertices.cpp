// vertices - points whose convex hull contains a polynomial zonotope (an enclosure)
//
// In the plane the set is halved four times along its longest generator (split_longest_gen), and
// the hull (priv_plane_hull) of the vertices of the zonotopes of the 16 pieces is the polygon
// around it, counter-clockwise; the pieces hug the curved boundary better than one zonotope. In any
// other dimension the vertices of the zonotope zonotope(). The points need not lie on the boundary.
// CORA has no vertices of a polynomial zonotope; its polygon(pZ) splits the set the same way.
//
// Syntax:
//           V = pZ.vertices();
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//
// Outputs:
//           V - points (p, n) whose convex hull contains pZ, counter-clockwise in the plane
//
// See also: ContSet::vertices, zonotope, split_longest_gen

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_plane_hull.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of halvings in the plane.
constexpr int kRounds = 4;

/// The pieces after kRounds halvings; a set without dependent generators stays.
std::vector<PolyZonotope> aux_pieces(const PolyZonotope &set) {
    std::vector<PolyZonotope> pieces = {set};
    for (int round = 0; round < kRounds; ++round) {
        std::vector<PolyZonotope> next;
        for (const PolyZonotope &S : pieces) {
            if (S.ids().empty() || S.generators().size(-2) == 0) {
                next.push_back(S);
                continue;
            }
            auto [a, b] = S.split_longest_gen();
            next.push_back(std::move(a));
            next.push_back(std::move(b));
        }
        pieces = std::move(next);
    }
    return pieces;
}

/// The vertices of the zonotopes of the pieces.
std::vector<Tensor> aux_zonotope_vertices(const std::vector<PolyZonotope> &pieces) {
    std::vector<Tensor> out;
    out.reserve(pieces.size());
    for (const PolyZonotope &S : pieces) {
        out.push_back(S.zonotope().vertices());
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::vertices_impl() const {
    // 1. in the plane the hull of the zonotopes of the pieces after the halvings
    if (dim() == 2) {
        return priv_plane_hull(aux_zonotope_vertices(aux_pieces(*this)), c_);
    }
    // 2. elsewhere the vertices of the zonotope
    return zonotope().vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
