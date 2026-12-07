// intersect - the level set f(x) = 0 with a polynomial zonotope, as CORA's levelSet and_ ("approx")
//
// The method of Kochdumper et al. (HSCC 2020, Sec. 4.3) for an equation that is not solved for
// one state. The box of the set is contracted to the level set (tighten_domain); then f is
// expanded to second order at the center m of the box, with the Lagrange remainder rem of the
// third derivatives over the box, and solved for the state `var` of the largest partial
// derivative: x_var = m_var + (-f(m) - rem - sum_{i != var} f_i d_i - 1/2 d' H d) / f_var for the
// deviations d_i = r_i alpha_i, alpha in [-1, 1]. The result is a polynomial zonotope with the
// factors alpha_i (the image of this map is the set, together with the independent remainder).
// If the error 2 rad(rem + 1/2 d' H d) exceeds twice the radius of the box in `var`, or f_var is
// 0, the box itself is the result. A set that is a point is kept if f(point) <= 0.
//
// Not ported: the branch for an equation solved symbolically for one state (the solved forms of
// CORA's levelSet), the '<=' and '<' constraints, several constraints.
//
// Syntax:
//           std::optional<PolyZonotope> R = ls.intersect(pZ);
//
// Inputs:
//           pZ - a polynomial zonotope of the dimension of the level set
//
// Outputs:
//           R - a polynomial zonotope that holds the intersection, none if it is empty
//
// See also: tighten_domain, PolyZonotope
//
// References:
//    [1] N. Kochdumper, M. Althoff. "Reachability analysis for hybrid systems with nonlinear guard
//        sets", HSCC 2020.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@levelSet/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/level_set/level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "global/scalar_interval.h"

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
// Intervals of numbers ----------------------------------------------------------------------------

using Bounds = cora::detail::ScalarInterval;

/// CORA's aux_quadEval: x' Q x for x in the box d, with the cross terms summed first.
Bounds aux_quad_eval(const std::vector<std::vector<Bounds>> &Q, const std::vector<Bounds> &d) {
    Bounds res;
    for (std::size_t k = 0; k < d.size(); ++k) {
        Bounds cross;
        for (std::size_t l = k + 1; l < d.size(); ++l) {
            cross = cross + cora::detail::times(Q[k][l] + Q[l][k], d[l]);
        }
        res = res + (cora::detail::times(Q[k][k], cora::detail::square(d[k])) +
                     cora::detail::times(cross, d[k]));
    }
    return res;
}


// The derivatives ---------------------------------------------------------------------------------

/// The derivatives of f at the center m and over the box: grad, Hessian, and the third derivative
/// matrices T[k] = d/dx_k of the Hessian.
struct Derivatives {
    double f = 0;
    std::vector<double> grad;
    std::vector<std::vector<double>> hess;
    std::vector<std::vector<std::vector<Bounds>>> third;
};

Derivatives aux_derivatives(const LevelSet &ls, const std::vector<double> &m,
                            const std::vector<double> &lo, const std::vector<double> &hi,
                            const Tensor &ref) {
    const auto n = std::size_t(ls.dim());
    // the expressions: f, f_i, f_ij and f_ijk
    std::vector<Expr> grad, hess, third;
    for (std::size_t i = 0; i < n; ++i) {
        grad.push_back(ls.gradient(0, int64_t(i)));
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            hess.push_back(grad[i].diff(int(j)));
        }
    }
    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                third.push_back(hess[i * n + j].diff(int(k)));
            }
        }
    }
    // the values at the center, one scalar per state
    std::vector<Tensor> at;
    std::vector<Range> box;
    for (std::size_t i = 0; i < n; ++i) {
        at.push_back(Tensor::like(ref, {m[i]}, {1, 1}));
        box.emplace_back(Tensor::like(ref, {lo[i]}, {1, 1}), Tensor::like(ref, {hi[i]}, {1, 1}));
    }
    Derivatives d;
    d.f = Expr::eval_tensor(ls.equations(), at).front().item();
    for (const Tensor &g : Expr::eval_tensor(grad, at)) {
        d.grad.push_back(g.item());
    }
    const std::vector<Tensor> h = Expr::eval_tensor(hess, at);
    d.hess.assign(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n * n; ++i) {
        d.hess[i / n][i % n] = h[i].item();
    }
    // the third derivatives over the box
    const std::vector<Range> t = Expr::enclose(third, box);
    d.third.assign(n, std::vector<std::vector<Bounds>>(n, std::vector<Bounds>(n)));
    for (std::size_t i = 0; i < n * n * n; ++i) {
        d.third[i / (n * n)][(i / n) % n][i % n] = {t[i].lo.item(), t[i].hi.item()};
    }
    return d;
}


// The polynomial zonotope -------------------------------------------------------------------------

/// The exponents of the quadratic terms: alpha_i^2, then alpha_i alpha_j for j > i, per i.
Exponents aux_quadratic_exponents(std::size_t n) {
    Exponents E;
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<int> e(n, 0);
        e[i] = 2;
        E.push_back(e);
        for (std::size_t j = i + 1; j < n; ++j) {
            std::vector<int> cross(n, 0);
            cross[i] = cross[j] = 1;
            E.push_back(cross);
        }
    }
    return E;
}

/// The point of the set if it has no extent: no independent generator, and no dependent one with
/// an exponent (CORA's aux_isavector).
bool aux_is_point(const PolyZonotope &S) {
    if (S.independent_generators().shape()[0] > 0) {
        return false;
    }
    const auto zero = [](const std::vector<int> &e) {
        return std::all_of(e.begin(), e.end(), [](int x) { return x == 0; });
    };
    return std::all_of(S.exponents().begin(), S.exponents().end(), zero);
}

/// The point of a set with no extent if it fulfills f <= 0 (CORA's "< 0 or within tol").
std::optional<PolyZonotope> aux_point_inside(const LevelSet &ls, const PolyZonotope &S) {
    const Tensor c = S.center() + S.generators().sum(-2);
    const double g = ls.fun_han(c).item();
    if (g < 0 || within_tol(g, 0.0)) {
        return PolyZonotope(Zonotope(c, c.zeros_like({0, ls.dim()})));
    }
    return std::nullopt;
}


// The expansion -----------------------------------------------------------------------------------

/// The second-order expansion of f about the center of a box: the state to solve for, the Lagrange
/// remainder, and whether the expansion is unusable (flat) or too coarse for the box to gain.
struct Expansion {
    std::vector<double> m, r; ///< the center and the radius of the box
    Derivatives D;
    std::size_t var =
        0;             ///< the state to solve for: the largest partial derivative (first on a tie)
    Bounds rem;        ///< sum_i 1/6 d_i (d' T_i d) for the deviations d from the center
    bool flat = false; ///< the constraint cannot be solved: no gradient
    bool coarse = false; ///< the error 2 rad(rem + 1/2 d' H d) exceeds the box: nothing to gain
};

/// The expansion of the level set's f over the box I.
Expansion aux_expansion(const LevelSet &ls, const Interval &I) {
    const auto n = std::size_t(ls.dim());
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    Expansion X;
    X.m.resize(n);
    X.r.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        X.m[i] = 0.5 * (lo[i] + hi[i]);
        X.r[i] = 0.5 * (hi[i] - lo[i]);
    }
    // the derivatives at the center, the state to solve for
    X.D = aux_derivatives(ls, X.m, lo, hi, I.inf());
    for (std::size_t i = 1; i < n; ++i) {
        if (std::abs(X.D.grad[i]) > std::abs(X.D.grad[X.var])) {
            X.var = i;
        }
    }
    X.flat = X.D.grad[X.var] == 0;
    // the Lagrange remainder
    std::vector<Bounds> dev(n);
    for (std::size_t i = 0; i < n; ++i) {
        dev[i] = {lo[i] - X.m[i], hi[i] - X.m[i]};
    }
    for (std::size_t i = 0; i < n; ++i) {
        X.rem = X.rem + cora::detail::times(cora::detail::times({1.0 / 6.0, 1.0 / 6.0}, dev[i]),
                                            aux_quad_eval(X.D.third[i], dev));
    }
    // the error of the expansion: 2 rad(rem + 1/2 d' H d), too large for the box to gain
    std::vector<std::vector<Bounds>> H(n, std::vector<Bounds>(n));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            H[i][j] = {X.D.hess[i][j], X.D.hess[i][j]};
        }
    }
    // the quadratic form of the Hessian over the deviations
    const Bounds quad = aux_quad_eval(H, dev);
    const Bounds total = X.rem + cora::detail::times({0.5, 0.5}, quad);
    X.coarse = 2 * total.rad() > 2 * X.r[X.var];
    return X;
}

/// The terms of the dependent generators in the row var: quadratic terms, then the linear ones of
/// the other states; E holds their exponents.
struct Terms {
    std::vector<double> g_var;
    Exponents E;
    std::vector<std::size_t> others;
};

/// The quadratic and linear terms in the row var, divided by the derivative later.
Terms aux_terms(const Expansion &X) {
    const std::size_t n = X.m.size();
    const Derivatives &D = X.D;
    Terms t;
    t.E = aux_quadratic_exponents(n);
    for (std::size_t i = 0; i < n; ++i) {
        t.g_var.push_back(X.r[i] * X.r[i] * D.hess[i][i]);
        for (std::size_t j = i + 1; j < n; ++j) {
            t.g_var.push_back(X.r[i] * X.r[j] * (D.hess[i][j] + D.hess[j][i]));
        }
    }
    // the Taylor terms enter with -1/2
    for (double &g : t.g_var) {
        g = -(0.5 * g);
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (i != X.var) {
            t.others.push_back(i);
        }
    }
    for (std::size_t i : t.others) {
        t.g_var.push_back(-(D.grad[i] * X.r[i]));
        std::vector<int> e(n, 0);
        e[i] = 1;
        t.E.push_back(e);
    }
    return t;
}

/// The polynomial zonotope that solves f = 0 for the state var: the row var holds the terms
/// divided by the derivative, the other rows the box.
PolyZonotope aux_solved_set(const Expansion &X, const Interval &I) {
    const std::size_t n = X.m.size(), var = X.var;
    const Derivatives &D = X.D;
    // the terms of the row var, and the exponents of the dependent ones
    Terms t = aux_terms(X);
    const std::size_t h = t.g_var.size() + t.others.size();
    std::vector<double> G(n * h, 0.0), c(n);
    for (std::size_t k = 0; k < t.g_var.size(); ++k) {
        G[k * n + var] = t.g_var[k] / D.grad[var];
    }
    for (std::size_t k = 0; k < t.others.size(); ++k) {
        G[(t.g_var.size() + k) * n + t.others[k]] = X.r[t.others[k]];
        std::vector<int> e(n, 0);
        e[t.others[k]] = 1;
        t.E.push_back(e);
    }
    // the center: solved for the state var
    c = X.m;
    c[var] = (-D.f - X.rem.center() + D.grad[var] * X.m[var]) / D.grad[var];
    std::vector<double> GI(n, 0.0);
    GI[var] = X.rem.rad() / D.grad[var];
    std::vector<int64_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = int64_t(i) + 1;
    }
    return PolyZonotope(Tensor::like(I.inf(), c, {int64_t(n)}),
                        Tensor::like(I.inf(), G, {int64_t(h), int64_t(n)}),
                        Tensor::like(I.inf(), GI, {1, int64_t(n)}), std::move(t.E), std::move(ids));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LevelSet::intersect are wrong.
void aux_check_inputs(const LevelSet &self, const std::vector<CompOp> &ops, const PolyZonotope &S) {
    if (!(self.num_equations() == 1 && ops[0] == CompOp::eq)) {
        CORA_FAIL(Error::not_supported,
                  std::string("LevelSet::intersect: one constraint f(x) == 0 is supported"));
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "LevelSet::intersect: the set has the dimension " +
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

    // 1. a set with no extent is a point: kept if it fulfills f <= 0 (CORA's "< 0 or within tol")
    if (aux_is_point(S)) {
        return aux_point_inside(*this, S);
    }

    // 2. the box of the set, contracted to the level set
    const std::optional<Interval> box = tighten_domain(S.interval());
    // 3. nothing without a box
    if (!box) {
        return std::nullopt;
    }

    // 4. f expanded to second order about the center of the box, with the Lagrange remainder
    const Expansion X = aux_expansion(*this, *box);

    // 5. a flat constraint cannot be solved, and a coarse expansion gains nothing: the box stays
    if (X.flat || X.coarse) {
        return PolyZonotope(*box);
    }

    // 6. the set that solves f = 0 for the state with the largest partial derivative
    return aux_solved_set(X, *box);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
