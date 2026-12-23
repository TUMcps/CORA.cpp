// is_intersecting - whether a zonotope and a zonotope, an interval or points intersect
//
// "approx" can say true for disjoint sets. A point meets Z if it lies in Z, as decided by an exact
// contains with the tolerance tol, whatever the method. Not a batch.
//
// "exact" is a linear program. While its answers are checked (linprog_checked: by default on the
// lean backend), false comes only with a proof: a direction y with
// y'(c2 - c1) > |[G1 G2 tol I]'y|_1, which the program suggests and a sum in directed rounding
// checks. Without one the answer is true: sets that are closer than the solver's tolerances can be
// called intersecting. Unchecked, both answers are the solver's within its tolerance.
//
// NaN or an infinite entry in a center, a generator or a point is Error::reach_set_explosion, a NaN
// in an interval too. The infinite ends of an interval are meant.
//
// Syntax:
//           res = Z.is_intersecting(S);
//           res = Z.is_intersecting(S, method);
//           res = Z.is_intersecting(S, method, tol);
//           res = Z.is_intersecting(I, method, tol);
//           mask = Z.is_intersecting(p, method, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - a zonotope of dimension n
//           I - an interval of dimension n
//           p - points (..., n), one per row
//           method - how the intersection is decided (optional):
//             "exact" (default)   a linear program
//             "approx"            the interval enclosures only
//           tol - how far S is enlarged in every coordinate; optional, default: the repository
//             tolerance (docs/architecture.md)
//
// Outputs:
//           res - whether the sets intersect
//           mask - for points, one flag per point (...): whether it lies in Z
//
// See also: contains, intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/scalar_interval.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the interval enclosure of Z and the interval S, S enlarged by tol, overlap in every
/// coordinate.
bool aux_boxes_overlap(const Zonotope &Z, const Interval &S, double tol) {
    const Interval box = Z.interval();
    const Tensor apart = box.inf().subtract(S.sup() + tol).maximum(S.inf() - tol - box.sup());
    return apart.max().item() <= 0;
}


// A separating direction --------------------------------------------------------------------------

/// Whether y proves that c1 + G beta = c2, |beta| <= 1, has no solution: y'(c2 - c1) > |G'y|_1,
/// the left side rounded down and the right side up.
bool aux_separates(const std::vector<double> &y, const HostZonotope &Z,
                   const std::vector<double> &c2) {
    using cora::detail::add_down, cora::detail::add_up;
    using cora::detail::mul_down, cora::detail::mul_up;
    using cora::detail::sub_down, cora::detail::sub_up;
    if (int64_t(y.size()) != Z.n) {
        return false;
    }
    // 1. y'(c2 - c1), each difference by its end that gives the smaller product
    double distance = 0, reach = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double d = y[i] < 0 ? sub_up(c2[i], Z.c[i]) : sub_down(c2[i], Z.c[i]);
        distance = add_down(distance, mul_down(y[i], d));
    }
    // 2. the sum of |y'g| over the generators
    for (int64_t j = 0; j < Z.m; ++j) {
        double lo = 0, hi = 0;
        for (int64_t i = 0; i < Z.n; ++i) {
            const double g = Z.G[std::size_t(i * Z.m + j)];
            lo = add_down(lo, mul_down(y[std::size_t(i)], g));
            hi = add_up(hi, mul_up(y[std::size_t(i)], g));
        }
        if (std::isnan(lo) || std::isnan(hi)) {
            return false;
        }
        reach = add_up(reach, std::max(-lo, hi));
    }
    // 3. strictly farther; an overflow is NaN and proves nothing
    return distance > reach;
}

/// The direction y in [-1, 1]^n of the largest gap y'p - |G'y|_1, by the program of the least
/// distance |p - G beta|_1, |beta| <= 1, which always has a solution. The rows of (G, p) are scaled
/// by powers of two.
std::vector<double> aux_widest_gap(const HostZonotope &Z, const std::vector<double> &p) {
    // 1. the variables beta, then the parts e+ and e- of the distance
    LinProg lp;
    const std::size_t n = std::size_t(Z.n), m = std::size_t(Z.m), width = m + 2 * n;
    lp.n = int(width);
    lp.f.assign(width, 1.0);
    std::fill(lp.f.begin(), lp.f.begin() + std::ptrdiff_t(m), 0.0);
    lp.lb.assign(width, 0.0);
    std::fill(lp.lb.begin(), lp.lb.begin() + std::ptrdiff_t(m), -1.0);
    lp.ub.assign(width, std::numeric_limits<double>::infinity());
    std::fill(lp.ub.begin(), lp.ub.begin() + std::ptrdiff_t(m), 1.0);
    // 2. the rows G beta + e+ - e- = p, the largest value of (G, p) of the size one
    std::vector<int> exponent(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        double largest = std::abs(p[i]);
        for (std::size_t j = 0; j < m; ++j) {
            largest = std::max(largest, std::abs(Z.G[i * m + j]));
        }
        exponent[i] = largest > 0 && std::isfinite(largest) ? -std::ilogb(largest) : 0;
        std::vector<double> row(width, 0.0);
        for (std::size_t j = 0; j < m; ++j) {
            row[j] = std::ldexp(Z.G[i * m + j], exponent[i]);
        }
        row[m + i] = 1.0;
        row[m + n + i] = -1.0;
        lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
        lp.beq.push_back(std::ldexp(p[i], exponent[i]));
    }
    // 3. the multipliers of the rows
    const LinProgResult r = linprog(lp);
    std::vector<double> y;
    y.reserve(r.dual_eq.size());
    for (std::size_t i = 0; i < r.dual_eq.size(); ++i) {
        y.push_back(std::ldexp(-r.dual_eq[i], exponent[i]));
    }
    return y;
}


// The program -------------------------------------------------------------------------------------

/// Whether c1 + G1 a = c2 + G2 b + e, |a|, |b| <= 1, |e| <= tol has a solution: the point c2 - c1
/// is in the zonotope with the generators [G1 G2 tol I], a linear program. False is proved
/// while its answers are checked.
bool aux_overlap_exact(const Zonotope &Z, const Zonotope &S, double tol) {
    // 1. the sum of the sets about c1, and the point c2
    const Tensor slack = Z.center().expand_dims(-1).eye_like(Z.dim()) * tol;
    const HostZonotope sum = priv_host_zonotope(Zonotope(
        Z.center(),
        (Tensor::concat(
             {Z.generators().matrix_transpose(), S.generators().matrix_transpose(), slack}, -1))
            .matrix_transpose()));
    const std::vector<double> c2 = S.center().data();
    std::vector<double> p = c2;
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] -= sum.c[i];
    }
    // 2. the solver's norm of the point: at most 1, the sets meet
    const ZonotopeNorm norm = priv_zonotope_norm_minimizer(sum, p);
    if (norm.value <= 1 || within_tol(norm.value, 1, default_tol(Z.center().dtype()))) {
        return true;
    }
    if (!linprog_checked()) {
        return false;
    }
    // 3. checked, apart only with a direction that separates them: the program's, or the widest gap
    return !aux_separates(norm.normal, sum, c2) && !aux_separates(aux_widest_gap(sum, p), sum, c2);
}

/// The interval I with finite ends for the program: an infinite end is moved beyond the zonotope
/// and tol, or to the other end if that is farther out, which cuts off no point near Z.
Interval aux_bounded(const Interval &I, const Zonotope &Z, double tol) {
    if (priv_all_finite(I.inf()) && priv_all_finite(I.sup())) {
        return I;
    }
    const Interval box = Z.interval();
    // farther out than the box by its largest entry and tol, so that no rounding matters
    const double margin =
        box.inf().abs().max().item() + box.sup().abs().max().item() + 1.0 + 2.0 * tol;
    const Tensor low =
        Tensor::where(I.inf().isfinite(), I.inf(), (box.inf() - margin).minimum(I.sup()));
    const Tensor high =
        Tensor::where(I.sup().isfinite(), I.sup(), (box.sup() + margin).maximum(low));
    return Interval(low, high);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::is_intersecting are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Zonotope &S,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    // two zonotopes: a program on the sum, or their interval enclosures
    priv_check_zonotopes(self, S);
    // the method, then the batch: the centers as columns
    const Tensor mine = c.expand_dims(-1), theirs = S.center().expand_dims(-1);
    priv_check_intersecting(method, mine, theirs);
}

/// Raises if the inputs of Zonotope::is_intersecting are wrong.
void aux_check_inputs(const Zonotope &self, const Interval &I, const Tol &tol_arg, const Tensor &c,
                      const std::string &method) {
    // an interval is the zonotope of its axes
    priv_check_box(self, I, "is_intersecting");
    check_tol(tol_arg, c.dtype());
    priv_check_intersecting(method, c.expand_dims(-1), I.inf().expand_dims(-1));
}

/// Raises if the inputs of Zonotope::is_intersecting are wrong.
void aux_check_inputs(const Tol &tol_arg, const Tensor &c, const std::string &method,
                      const Tensor &p) {
    check_tol(tol_arg, c.dtype());
    // points are in the set or not: both types decide by containment
    priv_check_intersecting_points(method, c, p);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool Zonotope::is_intersecting(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(S);
    // 2. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 3. exact: the sets overlap; approx: the interval enclosures overlap
    return method == "exact" ? aux_overlap_exact(*this, S, tol)
                             : aux_boxes_overlap(*this, S.interval(), tol);
}

bool Zonotope::is_intersecting(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I, tol_arg, c_, method);
    }

    // 1. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(I);
    // 2. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 3. the empty interval intersects nothing
    if (I.is_empty()) {
        return false;
    }
    // 4. approx: the interval enclosures overlap
    if (method != "exact") {
        return aux_boxes_overlap(*this, I, tol);
    }
    // 5. exact: the sets overlap, the interval as a zonotope; checked, one that encloses it
    const Interval box = aux_bounded(I, *this, tol);
    return aux_overlap_exact(*this, linprog_checked() ? priv_zonotope_around(box) : box.zonotope(),
                             tol);
}

Mask Zonotope::is_intersecting(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(tol_arg, c_, method, p);
    }

    // 1. tolerance
    const double tol = resolve_tol(tol_arg, c_.dtype());
    // 2. a point intersects if the zonotope contains it
    return contains(p, "exact", tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
