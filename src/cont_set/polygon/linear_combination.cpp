// linear_combination - the linear combination of two polygons
//
//           { a x + (1 - a) y | x in pgon, y in S, a in [0, 1] }
//
// For every pair of pieces, one of each, the convex hull of both: the vertex lists joined.
//
// Syntax:
//           L = pgon.linear_combination(S);
//
// Inputs:
//           pgon - a polygon
//           S - a polygon
//
// Outputs:
//           L - the polygon of the pairwise hulls
//
// See also: convex_hull, unite

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/linComb.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polygon Polygon::linear_combination(const Polygon &S) const {
    // check inputs
    InputChecks checks;

    // 1. the pieces
    std::vector<Polytope> pieces;
    // 2. combined with every piece
    for (const Polytope &P : pieces_) {
        for (const Polytope &Q : S.pieces_) {
            pieces.emplace_back(Tensor::concat({P.V(), Q.V()}, 0));
        }
    }
    // 3. the polygon
    return priv_polygon(std::move(pieces), like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
