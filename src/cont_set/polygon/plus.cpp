// plus - the Minkowski sum of a polygon with a polygon or a point, as CORA's plus and minus
//
// With a polygon: every pair of pieces, this one's outer, summed vertex by vertex, k1 k2
// vertices each (CORALean's Polygon.plus, VPolytope.plus). With a point: every vertex shifted,
// which is minus(-p) (CORALean's Polygon.minus, the sum with the piece {-p}).
//
// Syntax:
//           Polygon R = pgon.plus(S);
//           Polygon R = pgon.plus(p);
//           Set R = pgon.minus(p);
//
// Inputs:
//           S - a polygon
//           p - a point (2)
//
// Outputs:
//           R - the sum
//
// See also: unite, linear_map

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@polygon/plus.m
// CORA: contSet/@polygon/minus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pieces shifted by v (2).
std::vector<Polytope> aux_shifted(const std::vector<Polytope> &pieces, const Tensor &v) {
    std::vector<Polytope> out;
    out.reserve(pieces.size());
    for (const Polytope &P : pieces) {
        out.emplace_back(P.V() + v.reshape({1, 2}));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polygon::plus are wrong.
void aux_check_inputs(const Tensor &p) {
    if (!(p.defined() && p.numel() == 2)) {
        CORA_FAIL(Error::dimension_mismatch, std::string("plus: the point must have two entries"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polygon Polygon::plus(const Polygon &S) const {
    // check inputs
    InputChecks checks;

    // 1. the pieces
    std::vector<Polytope> pieces;
    // 2. every pair of pieces
    for (const Polytope &P : pieces_) {
        for (const Polytope &Q : S.pieces_) {
            // the vertex l = i k2 + j is p_i + q_j
            const int64_t k1 = P.V().size(0), k2 = Q.V().size(0);
            const Tensor sums = P.V().reshape({k1, 1, 2}) + Q.V().reshape({1, k2, 2});
            pieces.emplace_back(sums.reshape({k1 * k2, 2}));
        }
    }
    // 3. the polygon
    return priv_polygon(std::move(pieces), like_);
}

Polygon Polygon::plus(const Tensor &p) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(p);
    }

    // 1. shifted
    return priv_polygon(aux_shifted(pieces_, p), like_);
}

Set Polygon::translate_impl(const Tensor &v) const {
    // 1. shifted
    return priv_polygon(aux_shifted(pieces_, v), like_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
