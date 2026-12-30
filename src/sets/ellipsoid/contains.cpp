// contains - whether an ellipsoid contains points, a zonotope, an interval or an ellipsoid
//
// A point is contained if its ellipsoid norm (x - q)' Q^+ (x - q) is at most 1, up to rounding, or
// for a given tol if it is at most tol from E (Euclidean distance). A zonotope (an interval is its
// zonotope) is contained if its vertices are, found by a search over the signs of the generators,
// longest first. An ellipsoid is contained if the greatest squared scaling s of it against this
// one (a secular equation) is at most 1, or for a given tol if (sqrt(s) - 1) r_max <= tol, which
// is sufficient only; not if it reaches out of the affine hull of a degenerate one. An unbounded
// set is not contained, an empty one is; a point ellipsoid holds the points within tol of it, an
// empty one only the empty set (docs/cora-differences.md). Not a batch.
// While the programs are checked (linprog_checked), at a tolerance of rounding size, a set in an
// ellipsoid with an interior is contained only with a proof in exact arithmetic (priv_exact_shape).
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           m = E.contains(p);
//           m = E.contains(p, method);
//           m = E.contains(p, method, tol);
//           res = E.contains(Z, method, tol);
//           res = E.contains(I, method, tol);
//           res = E.contains(S, method, tol);
//
// Inputs:
//           E - ellipsoid of dimension n, not a batch
//           p - points (..., n), one per row
//           Z - zonotope of dimension n
//           I - interval of dimension n
//           S - ellipsoid of dimension n
//           method - how containment is decided (optional):
//             "exact" (default)   decided exactly
//             "approx"            for a zonotope and an interval sufficient only, by a semidefinite
//                                 program instead of the search [2]; else the same as "exact"
//           tol - Euclidean distance allowed outside; optional, default: the repository tolerance
//
// Outputs:
//           m - mask with one flag per point (...): true if the point is contained
//           res - true if the whole set is contained
//
// See also: ellipsoid_norm, Zonotope::contains
//
// References:
//    [1] E. A. Yildirim. "On the minimum volume covering ellipsoid of ellipsoids", SIAM Journal on
//        Optimization 17(3), 2006, pp. 621-641.
//    [2] A. Kulmburg, L. Schaefer, M. Althoff. "Approximability of the containment problem for
//        zonotopes and ellipsotopes", IEEE TAC, 2025.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   28-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Niklas Kochdumper, Adrian Kulmburg, Mark Wetzlinger
// CORA: contSet/@ellipsoid/contains_.m
// CORA: contSet/@ellipsoid/private/priv_containsPoint.m
// CORA: contSet/@ellipsoid/private/priv_venumZonotope.m
// CORA: contSet/@ellipsoid/private/priv_containsEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"
#include "sets/ellipsoid/private/priv_exact_shape.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Scale -------------------------------------------------------------------------------------------

/// The power of two 2^k that brings E to unit size where its radii are below 2^-20 (the absolute
/// tolerances of the tests cannot judge it there); 0 for every other E, a point and a batch.
int aux_magnification(const Ellipsoid &E) {
    if (E.Q().ndim() != 2 || E.Q().numel() == 0) {
        return 0;
    }
    const double size = E.Q().abs().max().item();
    return size > 0 && size < 0x1p-40 ? -(std::ilogb(size) / 2) : 0;
}

/// Raises for a shape matrix beyond 2^80 or below 2^-40 with a diagonal entry that vanishes next
/// to the largest one: the rounded tests treat that direction, of any length, as flat.
void aux_check_condition(const Ellipsoid &E) {
    if (linprog_checked() || E.Q().ndim() != 2 || E.Q().numel() == 0) {
        return;
    }
    const double largest = E.Q().abs().max().item();
    const bool huge = largest > 0x1p80;
    if (!huge && !(largest > 0 && largest < 0x1p-40)) {
        return;
    }
    const std::vector<double> Q = E.Q().data();
    const std::size_t n = std::size_t(E.dim());
    for (std::size_t i = 0; i < n; ++i) {
        const double d = Q[i * n + i];
        // in a huge shape also an exactly flat direction: the other set may be long in it
        if ((huge || d > 0) && d < largest * 0x1p-52) {
            CORA_FAIL(
                Error::not_supported,
                std::string("containment cannot be decided for an ellipsoid this large or small "
                            "whose radii differ by more than 2^26"));
        }
    }
}

/// x times 2^k, exact.
Tensor aux_times(const Tensor &x, int k) { return x * std::ldexp(1.0, k); }

/// E times 2^k: containment does not change if the other set is scaled by 2^k as well.
Ellipsoid aux_times(const Ellipsoid &E, int k) {
    return {aux_times(E.q(), k), aux_times(aux_times(E.Q(), k), k), E.tol()};
}

/// The tolerance for the scaled sets: a tol beyond rounding is a distance and is scaled too.
Tol aux_times(const Tol &tol_arg, DType dtype, int k) {
    const double tol = resolve_tol(tol_arg, dtype);
    return distance_beyond_rounding(tol) > 0 ? Tol(std::ldexp(tol, k)) : tol_arg;
}


/// S times 2^k, exact.
Zonotope aux_times(const Zonotope &S, int k) {
    return {aux_times(S.center(), k), aux_times(S.generators(), k)};
}

/// S times 2^k, exact.
Interval aux_times(const Interval &S, int k) {
    return {aux_times(S.inf(), k), aux_times(S.sup(), k)};
}

/// The answer for a tiny E, asked at unit size, and nothing else; raises for an E that cannot be
/// judged. Contained: the flags of points or one bool.
template <class Result, class Set>
std::optional<Result> aux_at_unit_size(const Ellipsoid &E, const Set &S, const std::string &method,
                                       const Tol &tol_arg) {
    aux_check_condition(E);
    const int k = aux_magnification(E);
    if (k == 0) {
        return std::nullopt;
    }
    return aux_times(E, k).contains(aux_times(S, k), method, aux_times(tol_arg, E.Q().dtype(), k));
}


// Search ------------------------------------------------------------------------------------------

// The search works on columns: points and generators are the columns of P and G (n, N).

/// The center of E as a column (n, 1).
Tensor aux_center(const Ellipsoid &E) { return E.q().expand_dims(-1); }

/// The ellipsoid norm of every column of P (n, N) after the center q is subtracted, on the host.
std::vector<double> aux_norms(const Ellipsoid &E, const Tensor &P) {
    std::vector<double> norms;
    norms.reserve(std::size_t(P.shape()[1]));
    for (int64_t j = 0; j < P.shape()[1]; ++j) {
        norms.push_back(priv_ellipsoid_norm(E, P.slice(1, j, j + 1) - aux_center(E)).item());
    }
    return norms;
}

/// The Euclidean distance of the point p (n, 1) to E, never too small: in the axes of Q the
/// nearest point is r_i^2 y_i / (r_i^2 + m), with the m >= 0 of the boundary found by bisection.
double aux_distance(const Ellipsoid &E, const Tensor &p) {
    // the squared radii d and the coordinates y in the axes; flat up to rounding is radius 0
    const auto [values, axes] = E.Q().eigh();
    const std::vector<double> d = values.data(),
                              y = axes.matrix_transpose().matmul(p - aux_center(E)).data();
    const double flat = default_tol(E.Q().dtype()) * *std::max_element(d.begin(), d.end());
    const auto radius = [&](std::size_t i) { return d[i] > flat ? d[i] : 0.0; };
    const auto beyond = [&](double m) {
        double sum = 0;
        for (std::size_t i = 0; i < d.size(); ++i) {
            const double r = radius(i);
            sum += r > 0 ? r * y[i] * y[i] / ((r + m) * (r + m)) : 0.0;
        }
        return sum > 1.0;
    };
    // bisection from the outside: high keeps the point inside E
    double low = 0, high = 0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        high += radius(i) * y[i] * y[i];
    }
    high = beyond(0.0) ? std::sqrt(high) : 0.0;
    for (int step = 0; step < 100 && high > 0; ++step) {
        const double middle = (low + high) / 2;
        (beyond(middle) ? low : high) = middle;
    }
    // the distance to that point
    double squared = 0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        const double r = radius(i), off = r > 0 ? y[i] * high / (r + high) : y[i];
        squared += off * off;
    }
    return std::sqrt(squared);
}

/// How far per coordinate from the center of a point ellipsoid a point of the magnitude `size`
/// still counts as in it: tol, and for the shape matrix 0 tol of that size. A shape matrix that is
/// a point only up to tol keeps tol: its points may lie beyond their size.
double aux_point_reach(const Ellipsoid &E, double tol, double size) {
    return E.Q().abs().max().item() == 0 ? tol_of_size(tol, size) : tol;
}

/// How far from E the point p (n, 1) may lie at tol: one number, of its largest coordinate.
double aux_reach(const Tensor &p, double tol) { return outside_reach(tol, p.abs().max().item()); }

/// Whether the point p (n, 1) of ellipsoid norm `norm` is in E: the norm at most 1 up to rounding,
/// or, for a tol beyond rounding, the point at most tol from E.
bool aux_holds(const Ellipsoid &E, const Tensor &p, double norm, double tol) {
    return norm <= 1.0 + rounding_share(tol) ||
           (distance_beyond_rounding(tol) > 0 && aux_distance(E, p) <= aux_reach(p, tol));
}

/// Whether every column of P (n, N) lies in the nondegenerate or degenerate ellipsoid E, up to tol.
bool aux_contains_points(const Ellipsoid &E, const Tensor &P, double tol) {
    const std::vector<double> norms = aux_norms(E, P);
    for (std::size_t j = 0; j < norms.size(); ++j) {
        if (!aux_holds(E, P.slice(1, int64_t(j), int64_t(j) + 1), norms[j], tol)) {
            return false;
        }
    }
    return true;
}

/// Whether the zonotope q + G [-1, 1]^m lies in E up to tol: a search over the signs of the
/// generators, longest first. rest and length bound the ellipsoid norm and the Euclidean length of
/// what the generators not yet signed add.
bool aux_inside(const Ellipsoid &E, const Tensor &G, const std::vector<double> &norms,
                const std::vector<int64_t> &order, std::size_t next, const Tensor &sum, double rest,
                double length, double tol) {
    const double value = priv_ellipsoid_norm(E, sum).item();
    // a partial sum is a point of the set
    const Tensor point = sum + aux_center(E);
    if (!aux_holds(E, point, value, tol)) {
        return false;
    }
    if (next == order.size() || value + rest <= 1.0 + rounding_share(tol) ||
        (distance_beyond_rounding(tol) > 0 &&
         aux_distance(E, point) + length <= aux_reach(point, tol))) {
        return true;
    }
    const int64_t j = order[next];
    const double remaining = rest - norms[j];
    const Tensor column = G.slice(1, j, j + 1);
    const double left = length - column.square().sum().sqrt().item();
    return aux_inside(E, G, norms, order, next + 1, sum + column, remaining, left, tol) &&
           aux_inside(E, G, norms, order, next + 1, sum - column, remaining, left, tol);
}

/// Whether the zonotope c + G [-1, 1]^m lies in E up to tol (the offset c - q is a generator with
/// a factor of +-1, which the symmetry of the norm makes equivalent).
bool aux_contains_zonotope(const Ellipsoid &E, const Tensor &c, const Tensor &G, double tol) {
    const Tensor all = Tensor::concat({c - aux_center(E), G}, 1);
    std::vector<double> norms = aux_norms(E, all);
    std::vector<int64_t> order(norms.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        return norms[a] > norms[b] || (norms[a] == norms[b] && a < b);
    });
    const double total = std::accumulate(norms.begin(), norms.end(), 0.0);
    const double length = all.square().sum(0).sqrt().sum().item();
    return aux_inside(E, all, norms, order, 0, all.zeros_like({E.dim(), 1}), total, length, tol);
}

/// Whether the zonotope c + G [-1, 1]^m surely lies in E up to tol: by the upper bound s of the
/// norm of the zonotope relative to E, as in aux_contains_ellipsoid.
bool aux_surely_contains(const Ellipsoid &E, const Tensor &c, const Tensor &G, double tol) {
    const Tensor all = Tensor::concat({c - aux_center(E), G}, 1);
    const std::vector<double> norms = aux_norms(E, all);
    if (std::any_of(norms.begin(), norms.end(), [](double x) { return !std::isfinite(x); })) {
        return false;
    }
    const Tensor inverse = priv_range_factor(E).pinv();
    const double s = priv_norm_ub(inverse.matmul(all).matrix_transpose());
    if (s <= 1.0 + rounding_share(tol) || distance_beyond_rounding(tol) == 0) {
        return s <= 1.0 + rounding_share(tol);
    }
    const double radius = std::sqrt(E.Q().eigh().first.max().item());
    return (s - 1.0) * radius <= aux_reach(c, tol);
}

/// Whether the ellipsoid S, neither empty nor a point, lies in E: the greatest squared scaling s of
/// S against E is at most 1, or (sqrt(s) - 1) times the largest radius of E at most tol.
bool aux_contains_ellipsoid(const Ellipsoid &E, const Ellipsoid &S, double tol) {
    const double s = priv_contains_ellipsoid_scaling(E, S);
    if (s <= 1.0 + rounding_share(tol) || distance_beyond_rounding(tol) == 0) {
        return s <= 1.0 + rounding_share(tol);
    }
    const double radius = std::sqrt(E.Q().eigh().first.max().item());
    return (std::sqrt(s) - 1.0) * radius <= aux_reach(S.q().expand_dims(-1), tol);
}

/// Whether the answer of E needs a proof: the programs are checked, the tolerance is of rounding
/// size and E has an interior.
bool aux_needs_proof(const Ellipsoid &E, double tol) {
    return linprog_checked() && distance_beyond_rounding(tol) == 0 &&
           priv_is_full_dim_tolerance(E, E.tol());
}

/// Whether the zonotope c + G [-1, 1]^m (c (n, 1), G (n, m)) is proved inside E by the weights of
/// the semidefinite bound, scaled to a sum just below one.
bool aux_proved_by_weights(const Ellipsoid &E, const ExactBody &B, const Tensor &c, const Tensor &G,
                           double tol) {
    const Tensor all = Tensor::concat({c - aux_center(E), G}, 1);
    std::vector<double> d =
        priv_norm_ub_dual(priv_range_factor(E).pinv().matmul(all).matrix_transpose());
    const double sum = std::accumulate(d.begin(), d.end(), 0.0);
    // a share of the sum on every entry, so that none is zero
    for (double &x : d) {
        x = (sum > 0 ? x / sum * (1.0 - 0x1p-30) : 0.0) + 0x1p-32 / double(d.size());
    }
    return priv_exact_contains(E, B, d, tol);
}

/// Whether the zonotope B = c + G [-1, 1]^m is proved inside E by the method.
bool aux_proved(const Ellipsoid &E, const ExactBody &B, const Tensor &c, const Tensor &G,
                const std::string &method, double tol) {
    return method == "approx" ? aux_proved_by_weights(E, B, c, G, tol)
                              : priv_exact_contains(E, B, tol);
}

/// One flag per point of p (..., n), 1 if the ellipsoid E contains it up to tol; an empty
/// ellipsoid contains none, and no points violate nothing.
Tensor aux_point_flags(const Ellipsoid &E, const Tensor &p, double tol) {
    Shape batch = p.shape();
    batch.pop_back();
    const int64_t n = E.dim(), N = n == 0 ? 0 : p.numel() / n;
    std::vector<double> flags(std::size_t(std::max<int64_t>(N, 0)), 0.0);
    if (N > 0 && !priv_is_empty(E)) {
        // a point ellipsoid holds the points within tol of it: rounding entry by entry
        if (priv_is_point(E)) {
            const std::vector<double> x = p.data(), c = E.q().data();
            for (int64_t k = 0; k < N; ++k) {
                double far = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    far = std::max(far, std::abs(x[k * n + i] - c[i]));
                }
                double size = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    size = std::max({size, std::abs(x[k * n + i]), std::abs(c[i])});
                }
                flags[k] = far <= aux_point_reach(E, tol, size) ? 1.0 : 0.0;
                if (distance_beyond_rounding(tol) > 0) {
                    double squared = 0;
                    for (int64_t i = 0; i < n; ++i) {
                        squared += (x[k * n + i] - c[i]) * (x[k * n + i] - c[i]);
                    }
                    const Tensor point = p.reshape({N, n}).slice(0, k, k + 1);
                    flags[k] = std::sqrt(squared) <= aux_reach(point, tol) ? 1.0 : 0.0;
                }
            }
        } else if (aux_needs_proof(E, tol)) {
            // proved
            const Tensor points = p.reshape({N, n}), none = p.zeros_like({0, n});
            for (int64_t k = 0; k < N; ++k) {
                const ExactBody B = priv_exact_body(points.slice(0, k, k + 1), none);
                flags[k] = priv_exact_contains(E, B, tol) ? 1.0 : 0.0;
            }
        } else {
            // else by the ellipsoid norm, and by the distance for a tol beyond rounding
            const Tensor columns = p.reshape({N, n}).matrix_transpose();
            const std::vector<double> norms = aux_norms(E, columns);
            for (int64_t k = 0; k < N; ++k) {
                flags[k] = aux_holds(E, columns.slice(1, k, k + 1), norms[k], tol) ? 1.0 : 0.0;
            }
        }
    }
    return Tensor::like(E.Q(), flags, batch);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the call is refused: a batch, a method, or the wrong dimension.
void aux_check_inputs(const Ellipsoid &E, int64_t n, const std::string &method) {
    if (E.Q().ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string("it decides one ellipsoid; "
                                                    "a batch is not supported"));
    }
    if (method != "exact" && method != "approx") {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact' or 'approx', got '" + method + "'");
    }
    if (n != E.dim()) {
        CORA_FAIL(Error::dimension_mismatch, "the set has dimension " + std::to_string(n) +
                                                 ", the ellipsoid " + std::to_string(E.dim()));
    }
}

/// The outcome for an ellipsoid that is a point p0 or empty, if it is one: whether the set
/// (a point `q`, a column, empty, or neither) is contained.
std::optional<bool> aux_degenerate(const Ellipsoid &E, bool s_empty, const Tensor *s_point,
                                   double tol) {
    if (s_empty || priv_is_empty(E)) {
        return s_empty;
    }
    if (!priv_is_point(E)) {
        return std::nullopt;
    }
    if (s_point) {
        const Tensor off = *s_point - aux_center(E);
        return distance_beyond_rounding(tol) > 0
                   ? off.square().sum().sqrt().item() <= aux_reach(*s_point, tol)
                   : off.abs().max().item() <=
                         aux_point_reach(E, tol,
                                         std::max(s_point->abs().max().item(),
                                                  aux_center(E).abs().max().item()));
    }
    return false;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::contains are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q, const Tensor &p,
                      const std::string &method) {
    check_tol(tol_arg, Q.dtype());
    if (!(p.defined() && p.ndim() >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the points must be (..., n), one point per row"));
    }
    aux_check_inputs(self, p.size(-1), method);
}

/// Raises if the inputs of Ellipsoid::contains are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q, const Zonotope &S,
                      const std::string &method) {
    check_tol(tol_arg, Q.dtype());
    aux_check_inputs(self, S.dim(), method);
}

/// Raises if the inputs of Ellipsoid::contains are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q, const Interval &S,
                      const std::string &method) {
    check_tol(tol_arg, Q.dtype());
    aux_check_inputs(self, S.dim(), method);
}

/// Raises if the inputs of Ellipsoid::contains are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q,
                      const Ellipsoid &S, const std::string &method) {
    check_tol(tol_arg, Q.dtype());
    aux_check_inputs(self, S.dim(), method);
    if (!(S.Q().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("it decides one ellipsoid; a batch is not supported"));
    }
}

/// The box S in an ellipsoid with an interior, with a proof.
bool aux_proved_box(const Ellipsoid &E, const Interval &S, const std::string &method, double tol) {
    // the generators of the box, one per side as the proof takes them
    const Tensor half = ((S.sup() - S.inf()) * 0.5).expand_dims(-1);
    return aux_proved(E, priv_exact_box(S.inf(), S.sup()), S.center().expand_dims(-1),
                      E.Q().eye_like(E.dim()).multiply(half), method, tol);
}

/// The zonotope S in an ellipsoid that is neither empty nor degenerate: with a proof where one is
/// asked for, else as a point, by the bound or by the search.
bool aux_contains_proper(const Ellipsoid &E, const Zonotope &S, bool s_point,
                         const std::string &method, double tol) {
    const Tensor c = S.center().expand_dims(-1), G = S.generators().matrix_transpose();
    if (aux_needs_proof(E, tol)) {
        return aux_proved(E, priv_exact_body(S.center(), S.generators()), c, G, method, tol);
    }
    if (s_point) {
        return aux_contains_points(E, c, tol);
    }
    return method == "approx" ? aux_surely_contains(E, c, G, tol)
                              : aux_contains_zonotope(E, c, G, tol);
}

} // namespace


// ===========================================  MAIN  =========================================== //


// Entries -----------------------------------------------------------------------------------------

Mask Ellipsoid::contains(const Tensor &p, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, p, method);
    }

    // 1. a tiny ellipsoid is asked at unit size, an unjudgeable one refused
    if (const auto done = aux_at_unit_size<Mask>(*this, p, method, tol_arg)) {
        return *done;
    }
    // 2. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, p);

    // 3. one flag per point
    const Tensor flags = aux_point_flags(*this, p, tol);
    // 4. the mask
    return Mask(flags);
}

bool Ellipsoid::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, S, method);
    }

    // 1. a tiny ellipsoid is asked at unit size, an unjudgeable one refused
    if (const auto done = aux_at_unit_size<bool>(*this, S, method, tol_arg)) {
        return *done;
    }
    // 2. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, S);

    // 3. a zonotope that is a point is decided as a point
    const Tensor &c = S.center().expand_dims(-1);
    // 4. a point
    const bool s_point = S.representsa("point");
    // 5. degenerate cases
    if (const auto done = aux_degenerate(*this, false, s_point ? &c : nullptr, tol)) {
        return *done;
    }
    // 6. proved, a point, or by the bound or the search
    return aux_contains_proper(*this, S, s_point, method, tol);
}

bool Ellipsoid::contains(const Interval &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, S, method);
    }

    // 1. a tiny ellipsoid is asked at unit size, an unjudgeable one refused
    if (const auto done = aux_at_unit_size<bool>(*this, S, method, tol_arg)) {
        return *done;
    }
    // 2. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 3. an empty interval is contained anywhere, an unbounded one nowhere (E is bounded)
    if (S.is_empty() || !S.is_bounded().all()) {
        return S.is_empty();
    }
    // 4. the tolerance
    const double tol = resolve_tol(tol_arg, Q_.dtype());
    // 5. proved, of the box itself
    if (!priv_is_empty(*this) && aux_needs_proof(*this, tol)) {
        return aux_proved_box(*this, S, method, tol);
    }
    // 6. else via the zonotope
    return contains(S.zonotope(), method, tol_arg);
}

bool Ellipsoid::contains(const Ellipsoid &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, S, method);
    }

    // 1. a tiny ellipsoid is asked at unit size, an unjudgeable one refused
    if (const auto done = aux_at_unit_size<bool>(*this, S, method, tol_arg)) {
        return *done;
    }
    // 2. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, S);

    // 3. a point
    const bool s_point = priv_is_point(S);
    // 4. its center
    const Tensor c = aux_center(S);
    // 5. degenerate cases
    if (const auto done = aux_degenerate(*this, priv_is_empty(S), s_point ? &c : nullptr, tol)) {
        return *done;
    }
    // 6. proved
    if (aux_needs_proof(*this, tol)) {
        return priv_exact_contains(*this, priv_exact_body(S), tol);
    }
    // 7. a point, or an ellipsoid in an ellipsoid
    return s_point ? aux_contains_points(*this, c, tol) : aux_contains_ellipsoid(*this, S, tol);
}

Mask Ellipsoid::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
