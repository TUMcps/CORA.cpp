// interval - the interval enclosure of a polygon
//
// The union of the interval enclosures of the pieces, each by Polytope::interval, combined from the
// last piece to the first; a polygon without piece gives the empty interval.
//
// Syntax:
//           I = pgon.interval();
//
// Inputs:
//           pgon - a polygon
//
// Outputs:
//           I - the smallest interval that holds the polygon, of dimension 2
//
// See also: Polytope::interval, center

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polygon/interval.m
// CORALean: ContSet/Polygon/Float/Operations/IntervalOfList.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cont_set/polygon/private/priv.h"
#include "cora/cont_set/polygon/polygon.h"
#include "cora/cont_set/polytope/polytope.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bounds of the union of the pieces' intervals: box_0 or (box_1 or (... or box_last)), from
/// the last piece.
std::pair<std::vector<double>, std::vector<double>>
aux_bounds(const std::vector<Polytope> &pieces) {
    const Interval last = pieces.back().interval();
    std::vector<double> lo = last.inf().data(), hi = last.sup().data();
    for (std::size_t i = pieces.size() - 1; i-- > 0;) {
        const Interval box = pieces[i].interval();
        const std::vector<double> l = box.inf().data(), h = box.sup().data();
        for (int j = 0; j < 2; ++j) {
            lo[j] = priv_minimum(l[j], lo[j]);
            hi[j] = priv_maximum(h[j], hi[j]);
        }
    }
    return {lo, hi};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Polygon::interval_impl() const {
    // 1. no piece: empty
    if (pieces_.empty()) {
        return Interval::empty(2);
    }
    // 2. the bounds of the pieces' intervals
    const auto [lo, hi] = aux_bounds(pieces_);
    // 3. the interval
    return Interval(Tensor::like(like_, lo, {2}), Tensor::like(like_, hi, {2}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
