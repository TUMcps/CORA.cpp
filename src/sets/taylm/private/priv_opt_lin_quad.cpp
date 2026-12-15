// priv_opt_lin_quad - the bounds of a Taylor model by linear and quadratic dominance
//
// The minimum (and, on -T, the maximum) is found by branch and bound over boxes of the variables,
// each with the model re-expanded on it, split into its linear part L (degree <= 1) and the rest
// H, the remainder included. A box is done when the width of H exceeds that of the remainder by
// less than eps, and then gives the lower bound min L + min H. It is dropped when min L + min H
// exceeds the best upper bound of the minimum so far (min L + max H of a box), or when the
// quadratic part is positive definite and the model without it is bounded below above that upper
// bound. Otherwise the box shrinks to where the linear part can still reach the minimum (a slope s
// limits its variable to within 2 rad(H) / |s| of the minimizing corner) and is halved there. The
// bound is the smallest lower bound of the boxes that are done.
//
// Syntax:
//           b = priv_opt_lin_quad(T, eps);
//
// Inputs:
//           T - a Taylor model with finite coefficients and remainder
//           eps - the precision of the stopping rule, positive
//
// Outputs:
//           b - the bounds [lo, hi] of T
//
// Guarantee: outer
//
// See also: interval, priv_opt_bnb_adv, reexpand
//
// References:
//    [1] K. Makino, M. Berz. "Verified global optimization with Taylor model-based range
//        bounders", Transactions on Computers, 2005.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@taylm/optLinQuad.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"
#include "global/scalar_interval.h"
#include "sets/taylm/private/priv_opt.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = cora::detail::ScalarInterval;

/// A box of the variables of T and the model of T re-expanded on it.
using Piece = std::pair<TaylmBox, Taylm>;

/// The state of the search for the minimum: the boxes left, the bound so far and the cut-off.
struct Search {
    std::deque<Piece> queue;                                  ///< the boxes still to visit
    double min = std::numeric_limits<double>::infinity();     ///< the lower bound of the done boxes
    double cut_off = std::numeric_limits<double>::infinity(); ///< an upper bound of the minimum
};


// The quadratic part ------------------------------------------------------------------------------

/// Whether the symmetric matrix A (n x n, row by row) is positive definite: Cholesky succeeds.
bool aux_positive_definite(std::vector<double> A, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) {
        double d = A[j * n + j];
        for (std::size_t k = 0; k < j; ++k) {
            d -= A[j * n + k] * A[j * n + k];
        }
        if (!(d > 0.0)) {
            return false;
        }
        A[j * n + j] = std::sqrt(d);
        for (std::size_t i = j + 1; i < n; ++i) {
            double v = A[i * n + j];
            for (std::size_t k = 0; k < j; ++k) {
                v -= A[i * n + k] * A[j * n + k];
            }
            A[i * n + j] = v / A[j * n + j];
        }
    }
    return true;
}

/// The Hessian of the terms of degree 2 of t, row by row.
std::vector<double> aux_hessian(const Taylm &t) {
    const auto n = std::size_t(t.num_vars());
    std::vector<double> H(n * n, 0.0);
    for (const auto &[m, c] : t.get_coef()) {
        std::vector<std::size_t> at;
        for (std::size_t i = 0; i < n; ++i) {
            at.insert(at.end(), std::size_t(m[i]), i);
        }
        // a square a_i^2 adds 2c on the diagonal, a product a_i a_j adds c on both sides
        if (at.size() == 2) {
            H[at[0] * n + at[1]] += at[0] == at[1] ? 2.0 * c : c;
            H[at[1] * n + at[0]] += at[0] == at[1] ? 0.0 : c;
        }
    }
    return H;
}

/// A lower bound of t from its positive definite quadratic part Q (t >= t - Q), or -Inf if Q is
/// not positive definite.
double aux_quadratic_bound(const Taylm &t) {
    if (!aux_positive_definite(aux_hessian(t), std::size_t(t.num_vars()))) {
        return -std::numeric_limits<double>::infinity();
    }
    return priv_split_degree(t, 1)[0].plus(priv_split_degree(t, 2)[1]).bounds()[0];
}

/// The part of the box where the linear part L can still reach the minimum, and the corner of
/// the box where L is smallest; `ho` bounds the rest of the model.
std::pair<TaylmBox, std::vector<double>> aux_reduced(const Taylm &L, const Bounds &ho,
                                                     const TaylmBox &box) {
    TaylmBox reduced = box;
    std::vector<double> corner(box.size());
    for (std::size_t i = 0; i < box.size(); ++i) {
        Taylm::Monomial unit(box.size(), 0);
        unit[i] = 1;
        const auto it = L.get_coef().find(unit);
        const double s = it == L.get_coef().end() ? 0.0 : it->second;
        // the minimizing end b1 and the end b2 of the part that can still reach the minimum
        const double b1 = s > 0.0 ? -1.0 : 1.0, r = s != 0.0 ? 2.0 * ho.rad() / s + b1 : -b1;
        const double b2 = (s != 0.0 && r > -1.0 && r < 1.0) ? r : -b1;
        reduced[i] = {box[i].center() + box[i].rad() * std::min(b1, b2),
                      box[i].center() + box[i].rad() * std::max(b1, b2)};
        corner[i] = box[i].center() + box[i].rad() * b1;
    }
    return {reduced, corner};
}


// The search --------------------------------------------------------------------------------------

/// Whether the point lies in the box.
bool aux_contains(const TaylmBox &box, const std::vector<double> &x) {
    for (std::size_t i = 0; i < box.size(); ++i) {
        if (x[i] < box[i].lo || x[i] > box[i].hi) {
            return false;
        }
    }
    return true;
}

/// The front box visited: done, dropped, or replaced by the halves of its reduced part (the half
/// with the minimizing corner first).
void aux_visit(const Taylm &T, Search &s, double eps) {
    const auto [box, t] = s.queue.front();
    const std::array<Taylm, 2> parts = priv_split_degree(t, 1);
    const std::array<double, 2> l = parts[0].bounds(), h = parts[1].bounds();
    s.cut_off = std::min(s.cut_off, l[0] + h[1]);
    const bool done = 0.5 * (h[1] - h[0]) - 0.5 * (T.remainder()[1] - T.remainder()[0]) < eps / 2;
    if (done) {
        s.min = std::min(s.min, h[0] + l[0]);
    }
    if (l[0] + h[0] > s.cut_off || done || aux_quadratic_bound(t) > s.cut_off) {
        s.queue.pop_front();
        return;
    }
    const auto [reduced, corner] = aux_reduced(parts[0], {h[0], h[1]}, box);
    const std::array<TaylmBox, 2> halves = priv_halve_box(reduced);
    const std::size_t first = aux_contains(halves[0], corner) ? 0 : 1;
    s.queue.front() = {halves[first], priv_reexpand_box(T, halves[first])};
    s.queue.emplace_back(halves[1 - first], priv_reexpand_box(T, halves[1 - first]));
}

/// The smallest value of T over [-1, 1]^k, from below; the monomial bound if no box was done.
double aux_minimum(const Taylm &T, double eps) {
    Search s;
    s.queue.emplace_back(TaylmBox(std::size_t(T.num_vars()), Bounds{-1.0, 1.0}), T);
    while (!s.queue.empty()) {
        aux_visit(T, s, eps);
    }
    return std::isfinite(s.min) ? s.min : T.bounds()[0];
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::array<double, 2> priv_opt_lin_quad(const Taylm &T, double eps) {
    // 1. the smallest value of T from below
    const double lo = aux_minimum(T, eps);
    // 2. the largest from above, as the smallest of -T
    const double hi = -aux_minimum(T.uminus(), eps);
    // 3. the bounds
    return {lo, hi};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
