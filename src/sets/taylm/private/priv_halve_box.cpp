// priv_halve_box - the halves of a box of the variables of a Taylor model, and the model on a box
//
// A box is halved across its widest variable (the first of the widest), at its center; the lower
// half comes first. The model on a box is Taylm::reexpand of the box as an interval. Both serve the
// branch and bound of priv_opt_bnb, priv_opt_bnb_adv and priv_opt_lin_quad.
//
// Syntax:
//           halves = priv_halve_box(box);
//           S = priv_reexpand_box(T, box);
//
// Inputs:
//           box - one interval per variable, inside [-1, 1]
//           T - a Taylor model of as many variables as the box has
//
// Outputs:
//           halves - the lower and the upper half of the box
//           S - the model of T on the box, over new variables on [-1, 1]
//
// See also: priv_opt_bnb, reexpand

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's optBnb.m, optBnbAdv.m and optLinQuad.m each have their aux_halve

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_opt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::array<TaylmBox, 2> priv_halve_box(const TaylmBox &box) {
    // 1. the widest variable, the first of them
    std::size_t j = 0;
    // 2. the search over the others
    for (std::size_t i = 1; i < box.size(); ++i) {
        if (box[i].rad() > box[j].rad()) {
            j = i;
        }
    }
    // 3. the halves at its center
    std::array<TaylmBox, 2> out = {box, box};
    out[0][j].hi = box[j].center();
    out[1][j].lo = box[j].center();
    // 4. the lower and the upper half
    return out;
}

CORA_FROM_NUMBERS Taylm priv_reexpand_box(const Taylm &T, const TaylmBox &box) {
    // 1. the bounds of the box
    std::vector<double> lo, hi;
    // 2. one coordinate after the other
    for (const auto &b : box) {
        lo.push_back(b.lo);
        hi.push_back(b.hi);
    }
    // 3. the model on the box as an interval
    const auto k = int64_t(box.size());
    return T.reexpand(Interval(Tensor::from_data(lo, {k}), Tensor::from_data(hi, {k})));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
