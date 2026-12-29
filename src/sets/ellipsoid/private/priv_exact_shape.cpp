// priv_exact_shape - verdicts on ellipsoids that exact arithmetic proves
//
// The shape matrices are read as the rationals they are, made symmetric. The ellipsoid of Q about 0
// holds the point d if and only if d d' <= Q in the semidefinite order, a zonotope if and only if
// it holds its corners, and the ellipsoid of S about d if and only if d d' / (1 - p) + S / p <= Q
// for some p in (0, 1), which is bisected. Two ellipsoids are apart if and only if for some p the
// point of least weighted measure has a measure above one, bisected too. Q grows by the tolerance,
// which is of rounding size. The bounds that end the search over the corners early change no
// answer.
//
// Syntax:
//           ExactBody B = priv_exact_body(c, G);
//           ExactBody B = priv_exact_box(lower, upper);
//           ExactBody B = priv_exact_body(S);
//           ExactShape shape = priv_exact_shape(S, tol);
//           bool verdict = priv_exact_contains(E, B, tol);
//           bool verdict = priv_exact_contains(E, B, weights, tol);
//           bool verdict = priv_exact_meets(E1, E2, tol);
//           bool verdict = priv_exact_bad_dir(E1, E2, l, tol);
//
// Inputs:
//           E - a single ellipsoid, not empty
//           B - the center c and the generators G (one per row) of a zonotope, or of a box between
//             two corners, or the center and the shape matrix S of an ellipsoid
//           S - an ellipsoid, or its shape matrix (n, n)
//           weights - the dual solution of the semidefinite bound of the zonotope, one number per
//             offset and generator, positive and of sum at most one
//           l - a direction (n values)
//           tol - the tolerance
//
// Outputs:
//           shape - the shape matrix over the rationals and its inverse, none if there is none
//           verdict - contains, bad_dir: true only with a proof; meets: false only with a proof
//             that they are more than tol apart
//
// See also: Ellipsoid::contains, Ellipsoid::is_intersecting, Ellipsoid::is_bad_dir
//
// References:
//    [1] E. A. Yildirim. "On the minimum volume covering ellipsoid of ellipsoids", SIAM Journal on
//        Optimization 17(3), 2006, pp. 621-641.

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Niklas Kochdumper, Adrian Kulmburg, Mark Wetzlinger
// CORA: contSet/@ellipsoid/contains_.m
// CORA: contSet/@ellipsoid/isIntersecting_.m
// CORA: contSet/@ellipsoid/isBadDir.m
// CORALean: ContSet/Ellipsoid/Float/Operations/ContainsExact.lean, ContainsWeighted.lean,
// CORALean: MeetsShifted.lean, IsBadDirExact.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/ellipsoid/private/priv_exact_shape.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "global/exact_rational.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;

/// How often a weight is bisected.
constexpr int kSteps = 60;


// Rationals ---------------------------------------------------------------------------------------

/// The shape matrix made symmetric and grown by the tolerance, at most by the default one.
std::vector<Qs> aux_shape(const Tensor &S, double tol) {
    const auto n = std::size_t(S.shape()[0]);
    const Qs a = priv_exact_vector(S.data());
    const Q half = (Q(1) + std::min(Q::from_double(tol), Q(100) * Q::pow2(-52))) * Q::pow2(-1);
    std::vector<Qs> out(n, Qs(n));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            out[i][j] = half * (a[i * n + j] + a[j * n + i]);
        }
    }
    return out;
}

/// The first vector plus s times the second.
Qs aux_moved(const Qs &a, const Q &s, const Qs &b) {
    Qs out;
    out.reserve(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out.push_back(a[i] + s * b[i]);
    }
    return out;
}

/// The matrix with f(i, j) taken off the entry (i, j).
template <class F>
std::vector<Qs> aux_less(std::vector<Qs> M, const F &f) {
    for (std::size_t i = 0; i < M.size(); ++i) {
        for (std::size_t j = 0; j < M.size(); ++j) {
            M[i][j] = M[i][j] - f(i, j);
        }
    }
    return M;
}


// Points and corners ------------------------------------------------------------------------------

/// The shape with its inverse; without one where it is not positive definite.
ExactShape aux_measured(std::vector<Qs> S) {
    ExactShape out{std::move(S), {}};
    if (exact_negative_direction(out.S)) {
        return out;
    }
    for (std::size_t j = 0; j < out.S.size(); ++j) {
        Qs unit(out.S.size());
        unit[j] = Q(1);
        const std::optional<Qs> column = exact_solve(out.S, unit, unit.size());
        if (!column) {
            out.inverse.clear();
            return out;
        }
        out.inverse.push_back(*column);
    }
    return out;
}

/// Whether the ellipsoid holds the point d: d d' <= S, by the inverse where there is one.
bool aux_holds(const ExactShape &E, const Qs &d) {
    if (!E.inverse.empty()) {
        return priv_exact_form(E.inverse, d) <= Q(1);
    }
    return !exact_negative_direction(
        aux_less(E.S, [&](std::size_t i, std::size_t j) { return d[i] * d[j]; }));
}

/// A number no less than the norm sqrt(d' S^-1 d), infinite without an inverse.
double aux_norm_up(const ExactShape &E, const Qs &d) {
    if (E.inverse.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    // rat_up and the root are nearest or above: two steps up are above
    double r = std::sqrt(std::nextafter(priv_exact_form(E.inverse, d).rat_up(), HUGE_VAL));
    r = std::nextafter(r, HUGE_VAL);
    return std::nextafter(r, HUGE_VAL);
}

/// Whether the ellipsoid holds every corner d +- g_k +- ... +- g_m. rest[k] is no less than the sum
/// of the norms of g_k, ..., g_m.
bool aux_holds_corners(const ExactShape &E, const Qs &d, const std::vector<Qs> &gs, const Qs &rest,
                       std::size_t k) {
    // the point d is a mean of the corners
    if (!aux_holds(E, d)) {
        return false;
    }
    if (k == gs.size()) {
        return true;
    }
    // the norms add up to at most one: every corner is held
    const double norm = aux_norm_up(E, d);
    if (std::isfinite(norm) && Q::from_double(norm) + rest[k] <= Q(1)) {
        return true;
    }
    return aux_holds_corners(E, aux_moved(d, Q(1), gs[k]), gs, rest, k + 1) &&
           aux_holds_corners(E, aux_moved(d, Q(-1), gs[k]), gs, rest, k + 1);
}

/// Whether the ellipsoid holds the zonotope d + sum [-1, 1] g_k: its corners, the longest
/// generators first.
bool aux_holds_zonotope(const ExactShape &E, const Qs &d, const std::vector<Qs> &gs) {
    std::vector<double> norms;
    norms.reserve(gs.size());
    for (const Qs &g : gs) {
        norms.push_back(aux_norm_up(E, g));
    }
    std::vector<std::size_t> order(gs.size());
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return norms[a] > norms[b] || (norms[a] == norms[b] && a < b);
    });
    std::vector<Qs> sorted;
    sorted.reserve(gs.size());
    for (const std::size_t j : order) {
        sorted.push_back(gs[j]);
    }
    // the sums from the end; above one without a norm, where they prove nothing
    Qs rest(gs.size() + 1);
    for (std::size_t k = gs.size(); k-- > 0;) {
        const double norm = norms[order[k]];
        rest[k] = rest[k + 1] + (std::isfinite(norm) ? Q::from_double(norm) : Q(2));
    }
    return aux_holds_corners(E, d, sorted, rest, 0);
}


// Ellipsoids --------------------------------------------------------------------------------------

/// Whether the ellipsoid of Q1 about 0 holds that of S about d.
bool aux_holds_ellipsoid(const std::vector<Qs> &Q1, const Qs &d, const std::vector<Qs> &S) {
    // 1. one center: the order of the shapes
    if (std::all_of(d.begin(), d.end(), [](const Q &x) { return x.is_zero(); })) {
        return !exact_negative_direction(
            aux_less(Q1, [&](std::size_t i, std::size_t j) { return S[i][j]; }));
    }
    // 2. else the weight p of the bound of both, bisected
    Q lo(0), hi(1);
    for (int step = 0; step < kSteps; ++step) {
        const Q p = (lo + hi) * Q::pow2(-1), r = Q(1) - p;
        const std::optional<Qs> v = exact_negative_direction(aux_less(
            Q1, [&](std::size_t i, std::size_t j) { return d[i] * d[j] / r + S[i][j] / p; }));
        if (!v) {
            return true;
        }
        // how far the parts and the ellipsoid reach along v, squared
        const Q along = priv_exact_dot(d, *v), a = along * along, b = priv_exact_form(S, *v);
        const Q c = priv_exact_form(Q1, *v), gap = c - a - b;
        if (gap.sign() < 0 || gap * gap < Q(4) * a * b) {
            return false;
        }
        // the side on which a / (1 - p) + b / p is less
        (b / (p * p) < a / (r * r) ? hi : lo) = p;
    }
    return false;
}

/// The largest multiple of 2^-80 whose square is at most q >= 0.
Q aux_sqrt_down(const Q &q) {
    const ExactInt n = (q * Q::pow2(160)).floor();
    // the root of the integer bit by bit
    ExactInt root;
    for (std::int64_t bit = n.bit_length() / 2; bit >= 0; --bit) {
        const ExactInt next = root + ExactInt::pow2(bit);
        if (ExactInt::compare(next * next, n) <= 0) {
            root = next;
        }
    }
    return Q(root, ExactInt::pow2(80));
}

/// Whether all are positive, of sum at most one.
bool aux_are_weights(const Qs &w) {
    Q sum;
    for (const Q &x : w) {
        if (x.sign() <= 0) {
            return false;
        }
        sum = sum + x;
    }
    return sum <= Q(1);
}

/// The entry (i, j) of the sum of g g' / w over the generators g and their weights w.
Q aux_bound(const std::vector<Qs> &gs, const Qs &w, std::size_t i, std::size_t j) {
    Q entry;
    for (std::size_t k = 0; k < gs.size(); ++k) {
        entry = entry + gs[k][i] * gs[k][j] / w[k];
    }
    return entry;
}


// Two ellipsoids ----------------------------------------------------------------------------------

/// The matrix divided by m.
std::vector<Qs> aux_divided(std::vector<Qs> M, const Q &m) {
    for (Qs &row : M) {
        for (Q &x : row) {
            x = x / m;
        }
    }
    return M;
}

/// What a weight of the first of two ellipsoids shows: whether they meet, or else whether the
/// measure of the first is the larger one.
struct Weighted {
    std::optional<bool> meets;
    bool first_larger = false;
};

/// The point of least measure for the weight p of the first ellipsoid, d the offset of the centers:
/// it separates them by more than `above`, or lies in both, or neither.
Weighted aux_weighted(const std::vector<Qs> &Q1, const std::vector<Qs> &Q2, const Qs &d, const Q &p,
                      const Q &above) {
    const Q r = Q(1) - p;
    std::vector<Qs> M = Q1;
    for (std::size_t i = 0; i < M.size(); ++i) {
        for (std::size_t j = 0; j < M.size(); ++j) {
            M[i][j] = Q1[i][j] / p + Q2[i][j] / r;
        }
    }
    const std::optional<Qs> y = exact_solve(M, d, d.size());
    if (!y) {
        return {true};
    }
    if (priv_exact_dot(d, *y) > above) {
        return {false};
    }
    const Q f1 = priv_exact_form(Q1, *y) / (p * p), f2 = priv_exact_form(Q2, *y) / (r * r);
    if (f1 <= Q(1) && f2 <= Q(1)) {
        return {true};
    }
    return {std::nullopt, f2 < f1};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<ExactRational> priv_exact_vector(const std::vector<double> &v) {
    // 1. number by number
    std::vector<ExactRational> out(v.size());
    // 2. from its bits
    std::transform(v.begin(), v.end(), out.begin(), [](double x) { return Q::from_double(x); });
    // 3. the vector
    return out;
}

ExactRational priv_exact_dot(const std::vector<ExactRational> &a,
                             const std::vector<ExactRational> &b) {
    // 1. the sum of the products
    return std::inner_product(a.begin(), a.end(), b.begin(), Q());
}

ExactRational priv_exact_form(const std::vector<std::vector<ExactRational>> &M,
                              const std::vector<ExactRational> &v) {
    // 1. the sum
    Q sum;
    // 2. row by row
    for (std::size_t i = 0; i < v.size(); ++i) {
        sum = sum + v[i] * priv_exact_dot(M[i], v);
    }
    // 3. the value
    return sum;
}

ExactShape priv_exact_shape(const Tensor &S, double tol) {
    // 1. the inverse of the exact shape
    return aux_measured(aux_shape(S, tol));
}

ExactBody priv_exact_body(const Tensor &c, const Tensor &G) {
    // 1. the center and the generators
    ExactBody B{priv_exact_vector(c.data()), {}, std::nullopt};
    const auto n = std::ptrdiff_t(B.c.size());
    const Qs all = G.numel() == 0 ? Qs{} : priv_exact_vector(G.data());
    // 2. row by row
    for (auto g = all.begin(); g != all.end(); g += n) {
        B.G.emplace_back(g, g + n);
    }
    // 3. the body
    return B;
}

ExactBody priv_exact_box(const Tensor &lower, const Tensor &upper) {
    // 1. the middle and the half widths, exactly
    const Qs lo = priv_exact_vector(lower.data()), hi = priv_exact_vector(upper.data());
    ExactBody B{Qs(lo.size()), std::vector<Qs>(lo.size(), Qs(lo.size())), std::nullopt};
    // 2. coordinate by coordinate
    for (std::size_t i = 0; i < lo.size(); ++i) {
        B.c[i] = (lo[i] + hi[i]) * Q::pow2(-1);
        B.G[i][i] = (hi[i] - lo[i]) * Q::pow2(-1);
    }
    // 3. the box
    return B;
}

ExactBody priv_exact_body(const Ellipsoid &S) {
    // 1. the center and the shape matrix
    return {priv_exact_vector(S.q().data()), {}, S.Q()};
}

bool priv_exact_contains(const Ellipsoid &E, const ExactBody &B, double tol) {
    // 1. the shape and the offset of the centers
    std::vector<Qs> S = aux_shape(E.Q(), tol);
    const Qs d = aux_moved(B.c, Q(-1), priv_exact_vector(E.q().data()));
    // 2. an ellipsoid, or a zonotope by its corners
    return B.S ? aux_holds_ellipsoid(S, d, aux_shape(*B.S, 0.0))
               : aux_holds_zonotope(aux_measured(std::move(S)), d, B.G);
}

bool priv_exact_contains(const Ellipsoid &E, const ExactBody &B, const std::vector<double> &weights,
                         double tol) {
    // 1. the offset is one more generator
    std::vector<Qs> gs{aux_moved(B.c, Q(-1), priv_exact_vector(E.q().data()))};
    gs.insert(gs.end(), B.G.begin(), B.G.end());
    // 2. positive weights of sum at most one
    const Qs w = priv_exact_vector(weights);
    // 3. else no proof
    if (!aux_are_weights(w)) {
        return false;
    }
    // 4. the shape of the bound, at most that of the ellipsoid
    return !exact_negative_direction(
        aux_less(aux_shape(E.Q(), tol),
                 [&](std::size_t i, std::size_t j) { return aux_bound(gs, w, i, j); }));
}

bool priv_exact_meets(const Ellipsoid &E1, const Ellipsoid &E2, double tol) {
    // 1. the shapes and the offset of the centers
    const std::vector<Qs> Q1 = aux_shape(E1.Q(), 0.0), Q2 = aux_shape(E2.Q(), 0.0);
    const Qs d =
        aux_moved(priv_exact_vector(E2.q().data()), Q(-1), priv_exact_vector(E1.q().data()));
    // 2. the range of the weight of the first, bisected
    Q lo(0), hi(1);
    // 3. one of the answers, or the half to look at
    for (int step = 0; step < kSteps; ++step) {
        const Q p = (lo + hi) * Q::pow2(-1);
        const Weighted at = aux_weighted(Q1, Q2, d, p, Q(1) + Q::from_double(tol));
        if (at.meets) {
            return *at.meets;
        }
        (at.first_larger ? lo : hi) = p;
    }
    // 4. nothing separates them
    return true;
}

bool priv_exact_bad_dir(const Ellipsoid &E1, const Ellipsoid &E2, const std::vector<double> &l,
                        double tol) {
    // 1. the extents along the direction, squared
    const std::vector<Qs> Q1 = aux_shape(E1.Q(), 0.0), Q2 = aux_shape(E2.Q(), 0.0);
    const Qs v = priv_exact_vector(l);
    const Q a = priv_exact_form(Q1, v), b = priv_exact_form(Q2, v);
    // 2. a flat one decides alone
    if (b.sign() <= 0 || a.sign() < 0) {
        return b.sign() <= 0 && a.sign() > 0;
    }
    // 3. their ratio less the tolerance
    const Q m = aux_sqrt_down(a / b) - Q::from_double(tol);
    // 4. a direction in which the second is more than 1 / m of the first
    return m.sign() > 0 &&
           exact_negative_direction(aux_less(aux_divided(Q1, m), [&](std::size_t i, std::size_t j) {
               return Q2[i][j];
           })).has_value();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
