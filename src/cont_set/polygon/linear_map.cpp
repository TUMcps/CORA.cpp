// linear_map - the image of a polygon under a matrix
//
//           M pgon = { M x | x in pgon }
//
// Every piece is mapped by M (2, 2), each vertex row by Polytope::linear_map. A matrix with another
// number of rows leaves the plane, which a polygon cannot hold: it raises
// Error::dimension_mismatch. ContSet::times with a vector v maps by diag(v) through this function.
//
// Syntax:
//           R = pgon.linear_map(M);
//           R = M * pgon;
//
// Inputs:
//           pgon - a polygon
//           M - the matrix (2, 2)
//
// Outputs:
//           R - the polygon M pgon
//
// See also: times, Polytope::linear_map

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/mtimes.m
// CORA: contSet/@polygon/times.m
// CORALean: ContSet/Polygon/Float/Operations/Times.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Polygon::linear_map_impl(const Tensor &M) const {
    // 1. a matrix of two rows
    if (M.ndim() != 2 || M.size(0) != 2) {
        CORA_FAIL(
            Error::dimension_mismatch,
            "linear_map: a polygon maps by a matrix (2, 2) only, so that the image is a polygon");
    }
    // 2. the pieces
    std::vector<Polytope> pieces;
    // 3. room
    pieces.reserve(pieces_.size());
    // 4. each mapped
    for (const Polytope &P : pieces_) {
        pieces.push_back(P.linear_map(M));
    }
    // 5. the polygon
    return priv_polygon(std::move(pieces), like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
