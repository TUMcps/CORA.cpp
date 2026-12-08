// from - a set of the plane as a polygon
//
// The outline of the set (ContSet::vertices, counter-clockwise), cut into convex pieces if it is
// not convex; a polygon is returned as it is. Raises Error::dimension_mismatch if the set is not
// two-dimensional and Error::not_supported for a batch.
//
// Syntax:
//           pgon = Polygon::from(S);
//
// Inputs:
//           S - a set of dimension 2, bounded, not a batch
//
// Outputs:
//           pgon - the polygon of the outline of S
//
// See also: polygon, vertices

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::from are wrong.
void aux_check_inputs(const ContSet &S) {
    if (!(S.dim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "from: a polygon is two-dimensional, the set has dimension " +
                      std::to_string(S.dim()));
    }
}

/// The outlines of the set; a batch of sets fails, checks or not, as the algorithm cannot go on.
std::vector<Outline> aux_single_outlines(const ContSet &S) {
    std::vector<Outline> outlines = S.vertices();
    if (!(outlines.size() <= 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("from: the set must be a single set, not a batch"));
    }
    return outlines;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::from(const ContSet &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(S);
    }

    // 1. a polygon already
    if (S.class_id() == kClassId) {
        return static_cast<const Polygon &>(S);
    }
    // 2. the outlines
    const std::vector<Outline> outlines = aux_single_outlines(S);

    // 3. the outline as a boundary
    const Tensor like = S.interval().inf().zeros_like({0, 2});
    // 4. the pieces
    std::vector<Piece> pieces;
    // 5. each outline
    if (!outlines.empty()) {
        pieces = priv_convex_split(Piece(outlines.front().begin(), outlines.front().end()));
    }
    // 6. the polygon
    return priv_polygon_of(pieces, like);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
