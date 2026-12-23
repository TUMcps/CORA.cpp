// intersect - the intersection of a level set f(x) = 0 with a polynomial zonotope
//
// The steps of CORALean LevelSet.intersectSoundFloat at nearest. The box of the set is contracted
// to the level set (tighten_domain), and f is expanded to second order about its midpoint with the
// third-order remainder and solved for the state with the largest partial derivative. The lower
// end of each coefficient goes into the factor of its monomial, the widths, roundings and the
// remainder into one independent generator. The contracted box is returned where a derivative is
// not certified defined or nonzero, the expansion is coarser than the box or a coefficient
// overflows, and for a function with an operation that the trees lack (without a theorem); a set
// with an infinite box is returned as it is. Raises Error::not_supported unless the level set has
// one constraint with '=='; Error::dimension_mismatch if the dimensions differ.
//
// Syntax:
//           R = L.intersect(S);
//
// Inputs:
//           L - a level set of dimension n with the one constraint f(x) == 0
//           S - a polynomial zonotope of dimension n
//
// Outputs:
//           R - a polynomial zonotope that holds the intersection; none if it is empty
//
// See also: tighten_domain, PolyZonotope
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Reachability analysis for hybrid systems with nonlinear guard
//        sets", HSCC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/and_.m
// CORALean: HybridDynamics/Operations/LevelSetIntersectSound.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "global/expr/private/priv_dyn_expr.h"
#include "global/nearest_interval.h"
#include "sets/level_set/private/priv_tighten_float.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The boxes ---------------------------------------------------------------------------------------

using Box = std::vector<Iv>;

/// Whether the set has no extent: no independent generator, and no dependent one with an exponent.
bool aux_is_point(const PolyZonotope &S) {
    if (S.independent_generators().shape()[0] > 0) {
        return false;
    }
    const auto zero = [](const std::vector<int> &e) {
        return std::all_of(e.begin(), e.end(), [](int x) { return x == 0; });
    };
    return std::all_of(S.exponents().begin(), S.exponents().end(), zero);
}

/// The box of the set: its point where it has no extent, else its interval.
Box aux_set_box(const PolyZonotope &S) {
    const auto n = std::size_t(S.dim());
    Box box(n);
    if (!aux_is_point(S)) {
        const Interval I = S.interval();
        const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
        for (std::size_t i = 0; i < n; ++i) {
            box[i] = {lo[i], hi[i]};
        }
        return box;
    }
    const std::vector<double> c = S.center().data(), G = S.generators().data();
    const std::size_t h = G.size() / n;
    for (std::size_t i = 0; i < n; ++i) {
        // the generators summed from the last one
        double sum = 0;
        for (std::size_t l = h; l-- > 0;) {
            sum = G[l * n + i] + sum;
        }
        box[i] = priv_point((c[i] + sum) + 0.0);
    }
    return box;
}

/// Whether every number is finite.
bool aux_finite(const std::vector<double> &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

/// Whether every bound of the box is finite.
bool aux_finite(const Box &box) {
    return std::all_of(box.begin(), box.end(),
                       [](const Iv &b) { return std::isfinite(b.lo) && std::isfinite(b.hi); });
}

/// The box as a polynomial zonotope, on the backend of `like`.
PolyZonotope aux_box_set(const Box &box, const Tensor &like) {
    std::vector<double> lo, hi;
    for (const Iv &b : box) {
        lo.push_back(b.lo);
        hi.push_back(b.hi);
    }
    const auto n = int64_t(box.size());
    return PolyZonotope(Interval(Tensor::like(like, lo, {n}), Tensor::like(like, hi, {n})));
}

/// Whether the point box is certified off the level set, beyond the tolerance.
bool aux_point_excluded(const DynExpr &f, const Box &box, double tol) {
    DynRanges ranges;
    if (!priv_dyn_regular(f, box, ranges)) {
        return false;
    }
    const Iv R = priv_dyn_range(f, box, ranges);
    return (0 < R.lo || R.hi < 0) && !(std::fabs(R.lo) <= tol && std::fabs(R.hi) <= tol);
}

/// The box contracted to the level set f = 0, none if empty; unchanged where the step overflows.
std::optional<Box> aux_contracted(const DynExpr &f, const Box &box) {
    std::optional<Box> cut = priv_tighten_float(f, box);
    if (!cut) {
        return std::nullopt;
    }
    if (std::any_of(cut->begin(), cut->end(),
                    [](const Iv &b) { return std::isnan(b.lo) || std::isnan(b.hi); })) {
        return box;
    }
    if (std::any_of(cut->begin(), cut->end(), [](const Iv &b) { return b.lo > b.hi; })) {
        return std::nullopt;
    }
    return cut;
}


// The derivatives ---------------------------------------------------------------------------------

/// f, its gradient, Hessian and third derivatives (the derivative u of the Hessian entry v w).
struct Trees {
    DynExpr f;
    std::vector<DynExpr> grad, hess, third;
};

Trees aux_trees(const DynExpr &f, std::size_t n) {
    Trees T{f, {}, {}, {}};
    for (std::size_t v = 0; v < n; ++v) {
        T.grad.push_back(priv_dyn_diff(f, int(v)));
    }
    for (std::size_t v = 0; v < n; ++v) {
        for (std::size_t w = 0; w < n; ++w) {
            T.hess.push_back(priv_dyn_diff(T.grad[v], int(w)));
        }
    }
    for (std::size_t v = 0; v < n * n; ++v) {
        for (std::size_t u = 0; u < n; ++u) {
            T.third.push_back(priv_dyn_diff(T.hess[v], int(u)));
        }
    }
    return T;
}

/// Whether every tree is certified defined on the box.
bool aux_regular(const Trees &T, const Box &box) {
    DynRanges ranges;
    const auto ok = [&](const DynExpr &e) { return priv_dyn_regular(e, box, ranges); };
    return ok(T.f) && std::all_of(T.grad.begin(), T.grad.end(), ok) &&
           std::all_of(T.hess.begin(), T.hess.end(), ok) &&
           std::all_of(T.third.begin(), T.third.end(), ok);
}


// The quadratic forms -----------------------------------------------------------------------------

/// x' Q x for x in the intervals d (Q row-major), the cross terms of each row summed first.
Iv aux_quad(const std::vector<Iv> &Q, const std::vector<Iv> &d) {
    const std::size_t n = d.size();
    Iv res = priv_point(0);
    for (std::size_t k = 0; k < n; ++k) {
        Iv cross = priv_point(0);
        for (std::size_t l = k + 1; l < n; ++l) {
            cross = priv_plus(cross, priv_times(priv_plus(Q[k * n + l], Q[l * n + k]), d[l]));
        }
        res = priv_plus(res, priv_plus(priv_times(Q[k * n + k], priv_int_power(d[k], 2)),
                                       priv_times(cross, d[k])));
    }
    return res;
}


// The expansion -----------------------------------------------------------------------------------

/// The expansion of f about the midpoint of the box.
struct Expansion {
    std::vector<double> m, r, g, h; ///< midpoint, radius about it, gradient and Hessian at m
    double f = 0;                   ///< the lower end of f at m
    std::vector<Iv> d;              ///< the deviations x - m over the box
    std::size_t var = 0;            ///< the state to solve for: the largest |g| (first on a tie)
    Iv rem;                         ///< the Lagrange remainder
    Iv left;                        ///< what f, g and h leave of f over the box
};

/// sum_u 1/6 d_u (d' T_u d), T_u the derivative of the Hessian by x_u over the box.
Iv aux_remainder(const Trees &T, const Box &B, const std::vector<Iv> &d) {
    const std::size_t n = d.size();
    DynRanges over;
    // 1 / 6, the sum of six ones
    const Iv sixth = priv_point(1.0 / 6.0);
    Iv rem = priv_point(0);
    for (std::size_t u = 0; u < n; ++u) {
        std::vector<Iv> Q(n * n);
        for (std::size_t k = 0; k < n * n; ++k) {
            Q[k] = priv_dyn_range(T.third[k * n + u], B, over);
        }
        rem = priv_plus(rem, priv_times(priv_times(sixth, d[u]), aux_quad(Q, d)));
    }
    return rem;
}

/// The midpoint, the radius and the deviations of the box.
void aux_center(Expansion &X, const Box &B) {
    for (const Iv &b : B) {
        const double mid = 0.5 * (b.lo + b.hi);
        const double m = priv_max(b.lo, priv_min(b.hi, mid));
        X.m.push_back(m);
        X.r.push_back(priv_max(m - b.lo, b.hi - m));
        X.d.push_back({b.lo - m, b.hi - m});
    }
}

/// The expansion on the box, whose trees are certified there and at the midpoint.
Expansion aux_expansion(const Trees &T, const Box &B, Expansion X) {
    const std::size_t n = B.size();
    Box at;
    at.reserve(n);
    for (const double m : X.m) {
        at.push_back(priv_point(m));
    }
    DynRanges here;
    const auto value = [&](const DynExpr &e) { return priv_dyn_range(e, at, here); };
    const Iv F = value(T.f);
    X.f = F.lo;
    // what the value, the slope and the curvature at m leave
    Iv slope = priv_point(0);
    for (std::size_t v = 0; v < n; ++v) {
        const Iv G = value(T.grad[v]);
        X.g.push_back(G.lo);
        slope = priv_plus(slope, priv_times(priv_minus(G, priv_point(G.lo)), X.d[v]));
    }
    std::vector<Iv> spread;
    for (const DynExpr &e : T.hess) {
        const Iv H = value(e);
        X.h.push_back(H.lo);
        spread.push_back(priv_minus(H, priv_point(H.lo)));
    }
    for (std::size_t i = 1; i < n; ++i) {
        if (std::fabs(X.g[X.var]) < std::fabs(X.g[i])) {
            X.var = i;
        }
    }
    X.rem = aux_remainder(T, B, X.d);
    X.left = priv_plus(priv_plus(priv_plus(priv_minus(F, priv_point(F.lo)), slope),
                                 priv_times(priv_point(0.5), aux_quad(spread, X.d))),
                       X.rem);
    return X;
}

/// Whether the expansion can be solved and gains on the box: a nonzero partial, and an error
/// 2 rad(rem + 1/2 d' H d) within twice the radius.
bool aux_usable(const Expansion &X) {
    std::vector<Iv> H;
    H.reserve(X.h.size());
    for (const double h : X.h) {
        H.push_back(priv_point(h));
    }
    const Iv total = priv_plus(X.rem, priv_times(priv_point(0.5), aux_quad(H, X.d)));
    const double g = X.g[X.var];
    return (0 < g || g < 0) && !(2.0 * X.r[X.var] < 2.0 * (0.5 * (total.hi - total.lo)));
}


// The polynomial zonotope -------------------------------------------------------------------------

/// The dependent generators (row-major) with their exponents, and the widths of the coefficients.
struct Columns {
    std::size_t n;
    std::vector<double> G, width;
    Exponents E;

    /// Appends the column of the exponent e, its entry `value` in the row `row`.
    std::size_t push(std::vector<int> e, std::size_t row, const Iv &value) {
        const std::size_t first = G.size();
        G.resize(first + n, 0.0);
        // + 0.0: the oracle's rationals have no -0
        G[first + row] = value.lo + 0.0;
        width.push_back(value.hi - value.lo);
        E.push_back(std::move(e));
        return first;
    }
};

/// The columns: -1/2 r_i r_j (H_ij + H_ji) / g for alpha_i alpha_j, then -g_o r_o / g for alpha_o
/// with x_o = m_o + r_o alpha_o.
Columns aux_columns(const Expansion &X) {
    const std::size_t n = X.m.size(), var = X.var;
    Columns C{n, {}, {}, {}};
    const Iv g = priv_point(X.g[var]);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            const Iv h = i == j ? priv_point(X.h[i * n + i])
                                : priv_plus(priv_point(X.h[i * n + j]), priv_point(X.h[j * n + i]));
            const Iv a =
                priv_times(priv_point(-0.5),
                           priv_times(priv_times(priv_point(X.r[i]), priv_point(X.r[j])), h));
            std::vector<int> e(n, 0);
            ++e[i];
            ++e[j];
            C.push(std::move(e), var, priv_rdivide(a, g));
        }
    }
    // the columns of the other factors, their widths on the generators of their own state
    for (std::size_t o = 0; o < n; ++o) {
        if (o == var) {
            continue;
        }
        std::vector<int> e(n, 0);
        e[o] = 1;
        const Iv a = priv_times(priv_point(-X.g[o]), priv_point(X.r[o]));
        const std::size_t first = C.push(std::move(e), var, priv_rdivide(a, g));
        C.G[first + o] = X.r[o];
    }
    return C;
}

/// The polynomial zonotope that solves the expansion for the state var; none where it overflows.
std::optional<PolyZonotope> aux_solved_set(const Expansion &X, const Tensor &like) {
    const std::size_t n = X.m.size(), var = X.var;
    Columns C = aux_columns(X);
    // the center of the solved state, and the radius about it
    const Iv Q = priv_minus(priv_point(X.m[var]),
                            priv_rdivide(priv_plus(priv_point(X.f), X.left), priv_point(X.g[var])));
    const double cv = 0.5 * (Q.lo + Q.hi);
    const double radius = priv_max(Q.hi - cv, cv - Q.lo);
    // the widths of the coefficients, summed from the last one
    double slack = 0;
    for (std::size_t k = C.width.size(); k-- > 0;) {
        slack = C.width[k] + slack;
    }
    std::vector<double> c = X.m, GI(n, 0.0);
    c[var] = cv;
    GI[var] = radius + slack;
    if (!(aux_finite(c) && aux_finite(C.G) && aux_finite(GI))) {
        return std::nullopt;
    }
    std::vector<int64_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = int64_t(i) + 1;
    }
    const auto h = int64_t(C.E.size()), m = int64_t(n);
    return PolyZonotope(Tensor::like(like, c, {m}), Tensor::like(like, C.G, {h, m}),
                        Tensor::like(like, GI, {1, m}), std::move(C.E), std::move(ids));
}

/// The expansion on the contracted box: the box where it cannot or does not gain.
PolyZonotope aux_expand(const DynExpr &f, const Box &B, const Tensor &like) {
    const Trees T = aux_trees(f, B.size());
    Expansion X;
    aux_center(X, B);
    Box at;
    for (const double m : X.m) {
        at.push_back(priv_point(m));
    }
    if (aux_regular(T, B) && aux_regular(T, at)) {
        X = aux_expansion(T, B, std::move(X));
        if (aux_usable(X)) {
            if (std::optional<PolyZonotope> P = aux_solved_set(X, like)) {
                return *P;
            }
        }
    }
    return aux_box_set(B, like);
}


/// A point box as a set; none where f is certified nonzero there and beyond the tolerance.
std::optional<PolyZonotope> aux_point_set(const DynExpr &f, const Box &box, const Tensor &like) {
    if (aux_point_excluded(f, box, resolve_tol(std::nullopt, like.dtype()))) {
        return std::nullopt;
    }
    return aux_box_set(box, like);
}

/// The intersection for a tree: a point box stays or goes, else the box is contracted and f
/// expanded.
std::optional<PolyZonotope> aux_intersect_tree(const DynExpr &f, const Box &box,
                                               const Tensor &like) {
    // a box without extent has nothing to expand
    if (std::all_of(box.begin(), box.end(), [](const Iv &b) { return b.hi <= b.lo; })) {
        return aux_point_set(f, box, like);
    }
    const std::optional<Box> B = aux_contracted(f, box);
    if (!B) {
        return std::nullopt;
    }
    return aux_expand(f, *B, like);
}

/// The interval of S contracted to the level set, for an f without a tree; none if empty.
std::optional<PolyZonotope> aux_box_only(const LevelSet &ls, const PolyZonotope &S) {
    const std::optional<Interval> cut = ls.tighten_domain(S.interval());
    return cut ? std::optional<PolyZonotope>(PolyZonotope(*cut)) : std::nullopt;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::intersect are wrong.
void aux_check_inputs(const LevelSet &self, const std::vector<CompOp> &ops, const PolyZonotope &S) {
    if (!(self.num_equations() == 1 && ops[0] == CompOp::eq)) {
        CORA_FAIL(Error::not_supported, std::string("one constraint f(x) == 0 is supported"));
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the set has the dimension " +
                                                 std::to_string(S.dim()) + ", the level set " +
                                                 std::to_string(self.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<PolyZonotope> LevelSet::intersect(const PolyZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, ops_, S);
    }

    // 1. the box of the set
    const Box box = aux_set_box(S);
    // 2. an unbounded set stays as it is
    if (!aux_finite(box)) {
        return S;
    }
    // 3. the tree of f, none for an operation that the trees lack
    const std::optional<DynExpr> f = priv_dyn_expr(eq_.front());
    // 4. without a tree: the contracted box
    if (!f) {
        return aux_box_only(*this, S);
    }
    // 5. with it: the contracted box, or f solved for one state over it
    return aux_intersect_tree(*f, box, S.center());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
