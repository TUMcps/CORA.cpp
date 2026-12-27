// priv_opt_bnb - the bounds of a Taylor model by branch and bound on its polynomial part
//
// The polynomial part is bounded over a box by interval arithmetic, sum_m c_m prod_i B_i^m_i
// (B_i the interval of variable i in the box). Starting from [-1, 1]^k, the box with the largest
// upper bound and the box with the smallest lower bound (the first of each) are halved across
// their widest variable, until the hull of the bounds of all boxes moves by at most eps times its
// former width at both ends. The remainder is added at the end. The interval bounds of a box
// enclose the polynomial there, so the hull of the boxes does too.
//
// Syntax:
//           b = priv_opt_bnb(T, eps);
//
// Inputs:
//           T - a Taylor model with finite coefficients and remainder
//           eps - the relative precision of the stopping rule, positive
//
// Outputs:
//           b - the bounds [lo, hi] of T
//
// Guarantee: outer
//
// See also: interval, priv_opt_bnb_adv
//
// References:
//    [1] M. Althoff, D. Grebenyuk, N. Kochdumper. "Implementation of Taylor models in CORA 2018",
//        ARCH18.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/optBnb.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"
#include "global/scalar_interval.h"
#include "sets/taylm/private/priv_opt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = cora::detail::ScalarInterval;

/// The power x^e of e >= 1 by repeated squaring, the squares first multiplied where a bit is set.
double aux_square_power(double x, int e) {
    std::optional<double> out;
    for (double b = x; e > 0; e /= 2, b = b * b) {
        if (e % 2 == 1) {
            out = out ? *out * b : b;
        }
    }
    return *out;
}

/// The interval power x^e of an integer e >= 0: an even power of an interval around 0 starts at 0.
Bounds aux_power(const Bounds &x, int e) {
    if (e == 0) {
        return {1.0, 1.0};
    }
    const double a = aux_square_power(x.lo, e), b = aux_square_power(x.hi, e);
    if (e % 2 == 1 || x.lo >= 0.0) {
        return {std::min(a, b), std::max(a, b)};
    }
    return x.hi <= 0.0 ? Bounds{b, a} : Bounds{0.0, std::max(a, b)};
}

/// The interval of the polynomial part of T over the box.
Bounds aux_range(const Taylm &T, const TaylmBox &box) {
    Bounds sum = {0.0, 0.0};
    for (const auto &[m, c] : T.get_coef()) {
        Bounds term = {c, c};
        for (std::size_t i = 0; i < m.size(); ++i) {
            term = cora::detail::times_zero_inf(term, aux_power(box[i], m[i]));
        }
        sum = sum + term;
    }
    return sum;
}

/// The box i replaced by its halves, with their intervals.
void aux_halve(const Taylm &T, std::vector<TaylmBox> &boxes, std::vector<Bounds> &ranges,
               std::size_t i) {
    const std::array<TaylmBox, 2> h = priv_halve_box(boxes[i]);
    boxes[i] = h[0];
    ranges[i] = aux_range(T, h[0]);
    boxes.insert(boxes.begin() + std::ptrdiff_t(i) + 1, h[1]);
    ranges.insert(ranges.begin() + std::ptrdiff_t(i) + 1, aux_range(T, h[1]));
}

/// One step: the boxes of the largest upper and of the smallest lower bound halved.
void aux_step(const Taylm &T, std::vector<TaylmBox> &boxes, std::vector<Bounds> &ranges) {
    std::size_t mx = 0, mn = 0;
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        mx = ranges[i].hi > ranges[mx].hi ? i : mx;
        mn = ranges[i].lo < ranges[mn].lo ? i : mn;
    }
    aux_halve(T, boxes, ranges, mx);
    // the box of the lower bound moved one place if it stood behind the halved one
    if (mn != mx) {
        aux_halve(T, boxes, ranges, mn > mx ? mn + 1 : mn);
    }
}

/// The hull of the intervals.
Bounds aux_hull(const std::vector<Bounds> &ranges) {
    Bounds out = ranges.front();
    for (const Bounds &r : ranges) {
        out = {std::min(out.lo, r.lo), std::max(out.hi, r.hi)};
    }
    return out;
}

/// Whether the hull moved by at most eps times the width of the former one at both ends.
bool aux_settled(const Bounds &before, const Bounds &now, double eps) {
    const double w = before.hi - before.lo;
    return std::abs(before.hi - now.hi) <= eps * w && std::abs(now.lo - before.lo) <= eps * w;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::array<double, 2> priv_opt_bnb(const Taylm &T, double eps) {
    // 1. the unit box and the interval of the polynomial over it
    std::vector<TaylmBox> boxes = {TaylmBox(std::size_t(T.num_vars()), Bounds{-1.0, 1.0})};
    std::vector<Bounds> ranges = {aux_range(T, boxes[0])};
    // 2. the hull so far
    Bounds before = ranges[0], now = before;
    // 3. the boxes of the extreme bounds halved until the hull settles
    do {
        before = now;
        aux_step(T, boxes, ranges);
        now = aux_hull(ranges);
    } while (!aux_settled(before, now, eps));
    // 4. the hull plus the remainder
    return {now.lo + T.remainder()[0], now.hi + T.remainder()[1]};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
