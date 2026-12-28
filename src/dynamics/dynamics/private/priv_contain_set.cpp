// priv_contain_set - the rows that keep a point, affine in the variables, in a set
//
// Syntax:
//           priv_contain_set(B, S, point);
//           priv_contain_set(B, S, point, s);
//           std::vector<MilpAffine> p = priv_variable_point(first, count);
//
// See also: priv_contain_set.h

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/dynamics/falsify/setContainmentEncoding.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/dynamics/private/priv_contain_set.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/priv_milp_builder.h"

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using cora::detail::MilpAffine;
using cora::detail::MilpBuilder;
using cora::detail::MilpTerms;
using Point = std::vector<MilpAffine>;


// The rows ----------------------------------------------------------------------------------------

/// The row a . point <= / = rhs s, s the scale variable or 1.
void aux_row(MilpBuilder &B, const Point &p, const std::vector<double> &a, double rhs, int scale,
             bool equality) {
    MilpTerms terms;
    double shift = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        shift += a[i] * p[i].constant;
        for (const auto &[j, v] : p[i].terms) {
            if (a[i] * v != 0.0) {
                terms.emplace_back(j, a[i] * v);
            }
        }
    }
    // the constant of the point is the point's part of the right-hand side
    if (scale >= 0) {
        terms.emplace_back(scale, -rhs);
    }
    const double b = (scale >= 0 ? 0.0 : rhs) - shift;
    equality ? B.equal(std::move(terms), b) : B.row(std::move(terms), b);
}

/// The point lies in the zonotope c + G' beta, beta in [-1, 1]^p, the factors new variables.
std::vector<int> aux_factors(MilpBuilder &B, const Tensor &center, const Tensor &G, const Point &p,
                             int scale) {
    const std::vector<double> c = center.data(), g = G.data();
    const std::size_t d = c.size(), m = std::size_t(G.shape()[0]);
    std::vector<int> beta;
    for (std::size_t i = 0; i < m; ++i) {
        beta.push_back(B.add(-1.0, 1.0));
        if (scale >= 0) {
            B.row({{beta.back(), 1.0}, {scale, -1.0}}, 0.0);
            B.row({{beta.back(), -1.0}, {scale, -1.0}}, 0.0);
        }
    }
    // point - G' beta = c s per coordinate
    for (std::size_t r = 0; r < d; ++r) {
        Point with = p;
        for (std::size_t i = 0; i < m; ++i) {
            with[r].terms.emplace_back(beta[i], -g[i * d + r]);
        }
        std::vector<double> e(d, 0.0);
        e[r] = 1.0;
        aux_row(B, with, e, c[r], scale, true);
    }
    return beta;
}


// The sets ----------------------------------------------------------------------------------------

/// The point lies in the halfspaces and equalities of a polytope.
void aux_polytope(MilpBuilder &B, const Polytope &S, const Point &p, int scale) {
    const Polytope::Constraints C = S.constraints();
    const auto rows = [&](const Tensor &A, const Tensor &b, bool equality) {
        if (A.numel() == 0) {
            return;
        }
        const std::vector<double> a = A.data(), bb = b.data();
        const std::ptrdiff_t d = A.shape().back();
        for (std::size_t k = 0; k < bb.size(); ++k) {
            const std::vector<double> row(a.begin() + std::ptrdiff_t(k) * d,
                                          a.begin() + std::ptrdiff_t(k + 1) * d);
            aux_row(B, p, row, bb[k], scale, equality);
        }
    };
    // the halfspaces, then the equalities
    rows(C.A, C.b, false);
    rows(C.Ae, C.be, true);
}

/// The point lies between the finite bounds of an interval.
void aux_interval(MilpBuilder &B, const Interval &I, const Point &p, int scale) {
    const std::vector<double> lo = I.inf().data(), hi = I.sup().data();
    for (std::size_t r = 0; r < lo.size(); ++r) {
        std::vector<double> e(lo.size(), 0.0);
        e[r] = 1.0;
        if (std::isfinite(hi[r])) {
            aux_row(B, p, e, hi[r], scale, false);
        }
        e[r] = -1.0;
        if (std::isfinite(lo[r])) {
            aux_row(B, p, e, -lo[r], scale, false);
        }
    }
}

/// The factors of a constrained zonotope meet A beta = b.
void aux_con_zonotope(MilpBuilder &B, const ConZonotope &Z, const Point &p, int scale) {
    const std::vector<int> beta = aux_factors(B, Z.c(), Z.generators(), p, scale);
    const std::vector<double> A = Z.A().data(), b = Z.b().data();
    for (std::size_t k = 0; k < b.size(); ++k) {
        MilpTerms terms;
        for (std::size_t i = 0; i < beta.size(); ++i) {
            terms.emplace_back(beta[i], A[k * beta.size() + i]);
        }
        if (scale >= 0) {
            terms.emplace_back(scale, -b[k]);
        }
        B.equal(std::move(terms), scale >= 0 ? 0.0 : b[k]);
    }
}

/// The point lies in a set of one class other than a bundle.
void aux_contain(MilpBuilder &B, const Set &S, const Point &p, int scale) {
    if (S.is<Zonotope>()) {
        // new factors in [-1, 1]
        const Zonotope &Z = S.as<Zonotope>();
        aux_factors(B, Z.center(), Z.generators(), p, scale);
    } else if (S.is<Interval>()) {
        aux_interval(B, S.as<Interval>(), p, scale);
    } else if (S.is<Polytope>()) {
        aux_polytope(B, S.as<Polytope>(), p, scale);
    } else if (S.is<ConZonotope>()) {
        aux_con_zonotope(B, S.as<ConZonotope>(), p, scale);
    } else {
        CORA_FAIL(
            Error::not_supported,
            "the initial and input sets must be an Interval, Zonotope, Polytope, ConZonotope or "
            "ZonoBundle, got a " +
                S.class_name());
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_contain_set(MilpBuilder &B, const Set &S, const Point &point, int scale) {
    // 1. a bundle: each of its zonotopes
    if (S.is<ZonoBundle>()) {
        for (const Zonotope &Z : S.as<ZonoBundle>().zonotopes()) {
            aux_contain(B, Set(Z), point, scale);
        }
        return;
    }
    // 2. any other set by its class
    aux_contain(B, S, point, scale);
}

std::vector<MilpAffine> priv_variable_point(int first, int count) {
    // 1. one variable per coordinate
    Point p;
    // 2. the term of its variable
    for (int i = 0; i < count; ++i) {
        p.push_back({{{first + i, 1.0}}, 0.0});
    }
    // 3. the point
    return p;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
