// priv_halves - the pieces of a box of verify and the zonotope of a piece
//
// The box (inf, sup) cut at the middle (inf_d + sup_d) * 0.5 of the dimension d, the lower half
// first, and the zonotope of a box: the center (inf + sup) * 0.5 and the radius
// max(sup - c, c - inf) on the diagonal, far enough from the stored center to reach both ends.
//
// Syntax:
//           auto [lo, hi] = priv_halves(box, d);
//           Zonotope Z = priv_piece_zonotope(box);
//
// See also: verify.cpp, split_pieces.cpp

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA.cpp only: the two files of verify share these steps.
// CORA: contDynamics/@neurNetContrSys/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <utility>

namespace cora::dynamics {

/// The two halves of the box cut at the middle of dimension n, the lower half first.
inline std::pair<sets::Interval, sets::Interval> priv_halves(const sets::Interval &box, int64_t n) {
    const Tensor mid = (box.inf().slice(-1, n, n + 1) + box.sup().slice(-1, n, n + 1)) * 0.5;
    const auto cut = [&](const Tensor &bound, const Tensor &value) {
        // the bound with coordinate n replaced
        return Tensor::concat(
            {bound.slice(-1, 0, n), value, bound.slice(-1, n + 1, bound.size(-1))}, -1);
    };
    return {sets::Interval(box.inf(), cut(box.sup(), mid)),
            sets::Interval(cut(box.inf(), mid), box.sup())};
}

/// The zonotope of the box: its center and the radius from it that reaches both ends.
inline sets::Zonotope priv_piece_zonotope(const sets::Interval &box) {
    const Tensor c = (box.inf() + box.sup()) * 0.5;
    const Tensor r = (box.sup() - c).maximum(c - box.inf());
    return sets::Zonotope(c, r.expand_dims(-1).diag());
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
