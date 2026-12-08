// project - a polygon at one or two of its coordinates
//
// Two coordinates: every piece is read at dims (Polytope::project), a swap or the same polygon. One
// coordinate: the interval hull of that coordinate. Raises Error::dimension_mismatch for another
// number of coordinates.
//
// Syntax:
//           R = pgon.project(dims);
//
// Inputs:
//           pgon - a polygon
//           dims - one or two coordinates, 0-based
//
// Outputs:
//           R - a polygon for two coordinates, an interval for one
//
// See also: interval, linear_map

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polygon/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Polygon::project_impl(const std::vector<int64_t> &dims) const {
    // 1. one dimension: the interval
    if (dims.size() == 1) {
        return interval_impl().project(dims);
    }
    // 2. only two dimensions
    if (dims.size() != 2) {
        CORA_FAIL(Error::dimension_mismatch,
                  "project: a polygon keeps one or two of its coordinates");
    }
    // 3. the pieces
    std::vector<Polytope> pieces;
    // 4. room
    pieces.reserve(pieces_.size());
    // 5. each projected
    for (const Polytope &P : pieces_) {
        pieces.push_back(P.project(dims));
    }
    // 6. the polygon
    return priv_polygon(std::move(pieces), like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
