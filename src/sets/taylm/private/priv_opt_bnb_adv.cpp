// priv_opt_bnb_adv - the bounds of a Taylor model by branch and bound on re-expanded models
//
// Each box of the variables carries the model re-expanded on it (Taylm::reexpand) and its
// monomial bounds, the remainder included. Starting from [-1, 1]^k, the box of the largest upper
// bound and the box of the smallest lower bound are replaced by their halves (one box if they are
// the same), until neither extreme moves by more than 2 eps. The re-expanded models are exact on
// their boxes, so their bounds enclose the model there, and the extremes enclose it on the whole.
//
// Syntax:
//           b = priv_opt_bnb_adv(T, eps);
//
// Inputs:
//           T - a Taylor model with finite coefficients and remainder
//           eps - the absolute precision of the stopping rule, positive
//
// Outputs:
//           b - the bounds [lo, hi] of T
//
// Guarantee: outer
//
// See also: interval, priv_opt_bnb, reexpand
//
// References:
//    [1] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/optBnbAdv.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"
#include "global/scalar_interval.h"
#include "sets/taylm/private/priv_opt.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = cora::detail::ScalarInterval;

/// The boxes and the bounds of the models on them.
struct Pieces {
    std::vector<TaylmBox> boxes; ///< the boxes of the variables
    std::vector<Bounds> bounds;  ///< the bounds of the model on each box
};

/// The index of the largest upper bound and of the smallest lower bound, the first of each.
std::array<std::size_t, 2> aux_extremes(const std::vector<Bounds> &b) {
    std::size_t mx = 0, mn = 0;
    for (std::size_t i = 1; i < b.size(); ++i) {
        mx = b[i].hi > b[mx].hi ? i : mx;
        mn = b[i].lo < b[mn].lo ? i : mn;
    }
    return {mx, mn};
}

/// The pieces with the boxes `drop` removed and the halves of each appended, in order.
Pieces aux_split(const Taylm &T, const Pieces &p, const std::vector<std::size_t> &drop) {
    Pieces out;
    for (std::size_t i = 0; i < p.boxes.size(); ++i) {
        if (i != drop.front() && i != drop.back()) {
            out.boxes.push_back(p.boxes[i]);
            out.bounds.push_back(p.bounds[i]);
        }
    }
    for (const std::size_t i : drop) {
        for (const TaylmBox &half : priv_halve_box(p.boxes[i])) {
            const std::array<double, 2> b = priv_reexpand_box(T, half).bounds();
            out.boxes.push_back(half);
            out.bounds.push_back({b[0], b[1]});
        }
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::array<double, 2> priv_opt_bnb_adv(const Taylm &T, double eps) {
    // 1. the unit box with the monomial bounds of T
    Pieces p = {{TaylmBox(std::size_t(T.num_vars()), Bounds{-1.0, 1.0})},
                {Bounds{T.bounds()[0], T.bounds()[1]}}};
    // 2. the extremes of the previous step, none at first
    Bounds last = Bounds::whole();
    // 3. the boxes of the extremes halved until neither extreme moves by more than 2 eps
    while (true) {
        const auto [mx, mn] = aux_extremes(p.bounds);
        const Bounds now = {p.bounds[mn].lo, p.bounds[mx].hi};
        if (std::abs(last.hi - now.hi) <= 2 * eps && std::abs(last.lo - now.lo) <= 2 * eps) {
            return {now.lo, now.hi};
        }
        last = now;
        p = aux_split(T, p,
                      mx == mn ? std::vector<std::size_t>{mx} : std::vector<std::size_t>{mx, mn});
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
