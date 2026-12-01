// from - a two-dimensional set as a polygon, as CORA's polygon(S)
//
// The outline of the set (ContSet::vertices, counter-clockwise), cut into convex pieces if
// it is not convex; a polygon is itself.
//
// Syntax:
//           Polygon pgon = Polygon::from(Z);
//
// Inputs:
//           S - a set of two dimensions, bounded, not a batch
//
// Outputs:
//           pgon - the polygon of its outline
//
// See also: polygon, vertices

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/polygon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::from are wrong.
void aux_check_inputs(const ContSet &S) {
    if (!(S.dim() == 2))
        CORA_FAIL(Error::dimension_mismatch,
                  "from: a polygon is two-dimensional, the set has dimension " +
                      std::to_string(S.dim()));
}

/// Raises if the inputs of Polygon::from are wrong.
void aux_check_late(const std::vector<Outline> &outlines) {
    if (!(outlines.size() <= 1))
        CORA_FAIL(Error::not_supported,
                  std::string("from: the set must be a single set, not a batch"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::from(const ContSet &S) {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(S);

    if (S.class_id() == kClassId) return static_cast<const Polygon &>(S);
    const std::vector<Outline> outlines = S.vertices();

    if (checks.on()) aux_check_late(outlines);

    // the outline as a boundary
    const Tensor like = S.interval().inf().zeros_like({0, 2});
    std::vector<Piece> pieces;
    if (!outlines.empty())
        pieces = priv_convex_split(Piece(outlines.front().begin(), outlines.front().end()));
    return priv_polygon_of(pieces, like);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
