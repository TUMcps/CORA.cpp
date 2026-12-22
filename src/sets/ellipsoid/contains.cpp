// contains - whether an ellipsoid contains points, a zonotope, an interval or an ellipsoid
//
// A point x is contained if its ellipsoid norm (x - q)' Q^+ (x - q) is at most 1 + tol. A zonotope
// (an interval is its zonotope) is contained if all its vertices are, found by a search over the
// signs of the generators, longest first, that cuts a branch when no completion can exceed 1 + tol.
// An unbounded set is not contained, an empty one is. An ellipsoid that is a point contains only
// points within tol of it, an empty one only the empty set. A contained set that is a point is
// compared with the tolerance (docs/cora-differences.md). Another ellipsoid is contained if the
// greatest squared scaling of it against this one, a convex quadratic over a ball solved by its
// secular equation, is at most 1 + tol; it is not contained if it reaches out of the affine hull
// of a degenerate ellipsoid. Not a batch.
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
//             "approx"            for points the same as "exact"; for a set Error::not_supported
//           tol - allowed excess of the ellipsoid norm over 1; optional, default: the repository
//             tolerance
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

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Niklas Kochdumper, Adrian Kulmburg, Mark Wetzlinger
// CORA: contSet/@ellipsoid/contains_.m
// CORA: contSet/@ellipsoid/private/priv_containsPoint.m
// CORA: contSet/@ellipsoid/private/priv_venumZonotope.m
// CORA: contSet/@ellipsoid/private/priv_containsEllipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/ellipsoid/private/priv.h"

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

/// Whether every column of P (n, N) lies in the nondegenerate or degenerate ellipsoid E, up to tol.
bool aux_contains_points(const Ellipsoid &E, const Tensor &P, double tol) {
    const std::vector<double> norms = aux_norms(E, P);
    return std::all_of(norms.begin(), norms.end(), [&](double x) { return x <= 1.0 + tol; });
}

/// Whether the zonotope with the generators G (n, m) lies in the ball of the ellipsoid norm of E,
/// up to tol: a search over the signs of the generators, longest first.
bool aux_inside(const Ellipsoid &E, const Tensor &G, const std::vector<double> &norms,
                const std::vector<int64_t> &order, std::size_t next, const Tensor &sum, double rest,
                double tol) {
    const double value = priv_ellipsoid_norm(E, sum).item();
    // a partial sum is a point of the set
    if (value > 1.0 + tol) {
        return false;
    }
    if (next == order.size() || value + rest <= 1.0 + tol) {
        return true;
    }
    const int64_t j = order[next];
    const double remaining = rest - norms[j];
    const Tensor column = G.slice(1, j, j + 1);
    return aux_inside(E, G, norms, order, next + 1, sum + column, remaining, tol) &&
           aux_inside(E, G, norms, order, next + 1, sum - column, remaining, tol);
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
    return aux_inside(E, all, norms, order, 0, all.zeros_like({E.dim(), 1}), total, tol);
}

/// One flag per point of p (..., n), 1 if the ellipsoid E contains it up to tol; an empty
/// ellipsoid contains none, and no points violate nothing.
Tensor aux_point_flags(const Ellipsoid &E, const Tensor &p, double tol) {
    Shape batch = p.shape();
    batch.pop_back();
    const int64_t n = E.dim(), N = n == 0 ? 0 : p.numel() / n;
    std::vector<double> flags(std::size_t(std::max<int64_t>(N, 0)), 0.0);
    if (N > 0 && !priv_is_empty(E)) {
        // a point ellipsoid holds the points within tol of it, entry by entry
        if (priv_is_point(E)) {
            const std::vector<double> x = p.data(), c = E.q().data();
            for (int64_t k = 0; k < N; ++k) {
                double far = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    far = std::max(far, std::abs(x[k * n + i] - c[i]));
                }
                flags[k] = far <= tol ? 1.0 : 0.0;
            }
        } else {
            // else the ellipsoid norm of each point at most 1 + tol
            const std::vector<double> norms = aux_norms(E, p.reshape({N, n}).matrix_transpose());
            for (int64_t k = 0; k < N; ++k) {
                flags[k] = norms[k] <= 1.0 + tol ? 1.0 : 0.0;
            }
        }
    }
    return Tensor::like(E.Q(), flags, batch);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the call is refused: a batch, a method, or the wrong dimension. Only points
/// are decided with "approx" (exactly); for a set it needs an SDP.
void aux_check_inputs(const Ellipsoid &E, int64_t n, const std::string &method, bool is_set) {
    if (E.Q().ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string("it decides one ellipsoid; "
                                                    "a batch is not supported"));
    }
    if (method != "exact" && method != "approx") {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'exact' or 'approx', got '" + method + "'");
    }
    if (is_set && method == "approx") {
        CORA_FAIL(Error::not_supported, std::string("the method 'approx' needs an SDP solver"));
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
    if (priv_is_empty(E)) {
        return s_empty;
    }
    if (!priv_is_point(E)) {
        return std::nullopt;
    }
    if (s_point) {
        return (*s_point - aux_center(E)).abs().max().item() <= tol;
    }
    return s_empty;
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
    aux_check_inputs(self, p.size(-1), method, false);
}

/// Raises if the inputs of Ellipsoid::contains are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q, const Zonotope &S,
                      const std::string &method) {
    check_tol(tol_arg, Q.dtype());
    aux_check_inputs(self, S.dim(), method, true);
}

/// Raises if the inputs of Ellipsoid::contains are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q, const Interval &S,
                      const std::string &method) {
    check_tol(tol_arg, Q.dtype());
    aux_check_inputs(self, S.dim(), method, true);
}

/// Raises if the inputs of Ellipsoid::contains are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tol &tol_arg, const Tensor &Q,
                      const Ellipsoid &S, const std::string &method) {
    check_tol(tol_arg, Q.dtype());
    aux_check_inputs(self, S.dim(), method, true);
    if (!(S.Q().ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("it decides one ellipsoid; a batch is not supported"));
    }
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

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, p);

    // 2. one flag per point
    const Tensor flags = aux_point_flags(*this, p, tol);
    // 3. the mask
    return Mask(flags);
}

bool Ellipsoid::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, S, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, S);

    // 2. a zonotope that is a point is decided as a point
    const Tensor &c = S.center().expand_dims(-1);
    // 3. a point
    const bool s_point = S.representsa("point");
    // 4. degenerate cases
    if (const auto done = aux_degenerate(*this, false, s_point ? &c : nullptr, tol)) {
        return *done;
    }
    // 5. a point zonotope
    if (s_point) {
        return aux_contains_points(*this, c, tol);
    }
    // 6. the zonotope
    return aux_contains_zonotope(*this, c, S.generators().matrix_transpose(), tol);
}

bool Ellipsoid::contains(const Interval &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, S, method);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_data(S);
    // 2. an empty interval is contained anywhere, an unbounded one nowhere (E is bounded)
    if (S.is_empty()) {
        return true;
    }
    // 3. unbounded: not contained
    if (!S.is_bounded().all()) {
        return false;
    }
    // 4. via the zonotope
    return contains(S.zonotope(), method, tol_arg);
}

bool Ellipsoid::contains(const Ellipsoid &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, Q_, S, method);
    }

    // 1. the tolerance, of finite data only
    const double tol = priv_finite_tol(tol_arg, Q_.dtype(), *this, S);

    // 2. a point
    const bool s_point = priv_is_point(S);
    // 3. its center
    const Tensor c = aux_center(S);
    // 4. degenerate cases
    if (const auto done = aux_degenerate(*this, priv_is_empty(S), s_point ? &c : nullptr, tol)) {
        return *done;
    }
    // 5. empty: contained
    if (priv_is_empty(S)) {
        return true;
    }
    // 6. a point
    if (s_point) {
        return aux_contains_points(*this, c, tol);
    }
    // 7. an ellipsoid in an ellipsoid: the greatest squared scaling of E2 against E1 is at most 1
    return priv_contains_ellipsoid_scaling(*this, S) <= 1.0 + tol;
}

Mask Ellipsoid::contains_points_impl(const Tensor &p, const std::string &method, Tol tol) const {
    // 1. the point test of the class
    return contains(p, method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
