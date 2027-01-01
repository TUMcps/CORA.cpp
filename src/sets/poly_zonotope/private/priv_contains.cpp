// priv_contains - containment of points and sets in the image of a polynomial map
//
// A point is in the set if it is the value at zero (up to tol) or priv_image_contains proves it. A
// set S is not contained if contracting the factor domains by the joint equations f(alpha) =
// g(beta) shows that a part of S is not reached (only for an S that is exactly a polynomial
// zonotope); it is contained if halving a polynomial zonotope that holds S, along its longest
// generator, gives interval hulls that are each proven to lie in the set, within at most eight
// rounds and 1024 pieces. Otherwise the answer is false and not certain.
//
// Syntax:
//           Mask res = priv_contains_points(f, n, p, method, tol);
//           auto [res, certain] = priv_contains_set(f, n, S, tol);
//
// Inputs:
//           f - the map with n values and possibly constraint rows behind them
//           p - points (..., N, n)
//           S - a set of n dimensions
//
// Outputs:
//           res - true only with a proof
//           certain - whether res is certain
//
// See also: priv_image.h
//
// References: none (the Krawczyk operator, see priv_image.cpp)

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/contains_.m
// CORA: contSet/@conPolyZono/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/poly_zonotope/private/priv_image.h"

#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The sets ----------------------------------------------------------------------------------------

/// S as a polynomial zonotope that holds it, and whether that is S exactly.
std::pair<PolyZonotope, bool> aux_holder(const ContSet &S) {
    switch (S.class_id()) {
    case ClassId::poly_zonotope:
        return {static_cast<const PolyZonotope &>(S), true};
    case ClassId::zonotope:
        return {PolyZonotope(static_cast<const Zonotope &>(S)), true};
    case ClassId::interval:
        return {PolyZonotope(static_cast<const Interval &>(S)), true};
    case ClassId::con_zonotope:
        return {PolyZonotope(static_cast<const ConZonotope &>(S)), false};
    case ClassId::polytope:
        return {PolyZonotope(static_cast<const Polytope &>(S)), false};
    case ClassId::zono_bundle:
        return {PolyZonotope(static_cast<const ZonoBundle &>(S)), false};
    case ClassId::con_poly_zono:
        return {static_cast<const ConPolyZono &>(S).poly_zonotope(), false};
    default:
        CORA_FAIL(Error::noops,
                  "containment in a polynomial zonotope is not available for a " + S.class_name());
    }
}


// The disproof ------------------------------------------------------------------------------------

/// Whether the contraction of f(alpha) = g(beta) shows that not all of g's factors are reached.
bool aux_disproven(const PolyMap &f, const PolyMap &g, int64_t n, const Tensor &like) {
    const int64_t m1 = f.n - n, rows = n + m1;
    const int64_t p = f.p + g.p;
    Exponents E;
    std::vector<std::vector<double>> columns;
    // the monomials of f over alpha, then those of g over beta with the sign reversed
    for (std::size_t i = 0; i < f.E.size(); ++i) {
        E.push_back(f.E[i]);
        E.back().resize(std::size_t(p), 0);
        columns.push_back(f.G[i]);
    }
    // the factors of g follow those of f
    for (std::size_t i = 0; i < g.E.size(); ++i) {
        std::vector<int> e(std::size_t(f.p), 0);
        e.insert(e.end(), g.E[i].begin(), g.E[i].end());
        E.push_back(e);
        std::vector<double> c(std::size_t(rows), 0.0);
        for (int64_t r = 0; r < n; ++r) {
            c[std::size_t(r)] = -g.G[i][std::size_t(r)];
        }
        columns.push_back(c);
    }
    std::vector<double> A, b;
    for (int64_t r = 0; r < rows; ++r) {
        for (const std::vector<double> &c : columns) {
            A.push_back(c[std::size_t(r)]);
        }
        b.push_back(r < n ? g.c[std::size_t(r)] - f.c[std::size_t(r)] : -f.c[std::size_t(r)]);
    }
    if (columns.empty()) {
        return false;
    }
    const std::optional<Interval> dom =
        priv_contract_poly(Tensor::like(like, A, {rows, int64_t(columns.size())}),
                           Tensor::like(like, b, {rows}), E, p, "all");
    if (!dom) {
        return true;
    }
    // a factor of g whose domain shrank by more than rounding is not reached
    const std::vector<double> lo = dom->inf().data(), hi = dom->sup().data();
    for (int64_t k = f.p; k < p; ++k) {
        if (lo[std::size_t(k)] > -1 + numerics::kShrunk ||
            hi[std::size_t(k)] < 1 - numerics::kShrunk) {
            return true;
        }
    }
    return false;
}


// The proof ---------------------------------------------------------------------------------------

/// Whether the interval hull of every piece of the halved holder lies in the set of f.
bool aux_proven(const PolyMap &f, int64_t n, const PolyZonotope &S) {
    std::vector<PolyZonotope> list{S};
    int rounds = 8;
    for (int round = 1; round <= rounds && !list.empty(); ++round) {
        std::vector<PolyZonotope> next;
        for (const PolyZonotope &P : list) {
            const Interval I = priv_zonotope(P).interval();
            std::vector<double> lo = I.inf().data(), hi = I.sup().data();
            lo.resize(std::size_t(f.n), 0.0);
            hi.resize(std::size_t(f.n), 0.0);
            if (!priv_image_contains(f, lo, hi)) {
                auto [first, second] = priv_halves(P);
                next.push_back(std::move(first));
                next.push_back(std::move(second));
            }
        }
        // one more round while the number of open pieces still falls
        if (round == rounds && !next.empty() && next.size() <= list.size() && rounds < 16) {
            ++rounds;
        }
        list = std::move(next);
        if (list.size() > 1024 || (!list.empty() && n <= 0)) {
            return false;
        }
    }
    return list.empty();
}

} // namespace


// The Work ----------------------------------------------------------------------------------------

namespace {

/// The dependent and independent generators as monomials.
PolyMap aux_poly_map(const PolyZonotope &S) {
    const int64_t n = S.dim();
    const std::vector<double> c = S.center().data(), G = S.generators().data();
    const std::vector<double> GI = S.independent_generators().data();
    const int64_t h = S.num_dependent();
    const int64_t r = n > 0 ? int64_t(GI.size()) / n : 0;
    const int64_t p = int64_t(S.ids().size());
    // 1. the dependent monomials
    PolyMap f{n, p + r, c, {}, {}};
    for (int64_t i = 0; i < h; ++i) {
        f.G.emplace_back(G.begin() + std::ptrdiff_t(i * n), G.begin() + std::ptrdiff_t(i * n + n));
        f.E.push_back(S.exponents()[std::size_t(i)]);
        f.E.back().resize(std::size_t(f.p), 0);
    }
    // 2. every independent generator with a factor of its own
    for (int64_t k = 0; k < r; ++k) {
        f.G.emplace_back(GI.begin() + std::ptrdiff_t(k * n),
                         GI.begin() + std::ptrdiff_t(k * n + n));
        f.E.emplace_back(std::size_t(f.p), 0);
        f.E.back()[std::size_t(p + k)] = 1;
    }
    return f;
}

/// The constraint rows behind the values of the map.
void aux_add_constraints(PolyMap &f, const Tensor &A, const Tensor &b, const Exponents &EC) {
    const std::vector<double> a = A.data(), offset = b.data();
    const int64_t m = int64_t(offset.size()), q = int64_t(EC.size()), n = f.n;
    // 1. zero rows for the generators of the set
    for (std::vector<double> &g : f.G) {
        g.resize(std::size_t(n + m), 0.0);
    }
    for (int64_t j = 0; j < m; ++j) {
        f.c.push_back(-offset[std::size_t(j)]);
    }
    // 2. the constraint monomials, over the same factors
    for (int64_t i = 0; i < q; ++i) {
        std::vector<double> g(std::size_t(n + m), 0.0);
        for (int64_t j = 0; j < m; ++j) {
            g[std::size_t(n + j)] = a[std::size_t(j * q + i)];
        }
        f.G.push_back(std::move(g));
        f.E.push_back(EC[std::size_t(i)]);
        f.E.back().resize(std::size_t(f.p), 0);
    }
    f.n = n + m;
}

/// Whether a candidate of the search proves that y is a value of the map, exactly.
bool aux_proved(const PolyMap &f, const std::vector<double> &y) {
    const std::vector<ImageHint> hints = priv_image_hints(f, y);
    return std::any_of(hints.begin(), hints.end(),
                       [&](const ImageHint &h) { return priv_image_proved(f, y, h); });
}

/// Each point by the value at zero, else by the proof.
Mask aux_contains_points(const PolyMap &f, int64_t n, const Tensor &p, const std::string &method,
                         Tol tol) {
    // 1. the method and the shape
    if (method != "exact" && method != "approx") {
        CORA_FAIL(Error::wrong_value, "the method must be 'exact' or 'approx'");
    }
    if (p.ndim() < 1 || p.shape().back() != n) {
        CORA_FAIL(Error::dimension_mismatch, "the points must have the dimension of the set");
    }
    // 2. exact containment of a point is known only for a set that is one point
    bool single = true;
    for (const std::vector<double> &g : f.G) {
        single = single && std::all_of(g.begin(), g.end(), [](double v) { return v == 0; });
    }
    if (method == "exact" && !single) {
        CORA_FAIL(Error::not_supported,
                  "no exact algorithm for this set; method 'approx' proves containment only");
    }
    const double eps = tol ? *tol : current_tolerance().value_or(0.0);
    const std::vector<double> x = p.data();
    const std::size_t count = x.size() / std::size_t(n);
    std::vector<double> res(count, 0.0);
    for (std::size_t i = 0; i < count; ++i) {
        std::vector<double> y(x.begin() + std::ptrdiff_t(i) * n,
                              x.begin() + std::ptrdiff_t(i + 1) * n);
        // 3. the value at zero, up to tol
        bool center = true;
        std::vector<double> at = f.c;
        for (std::size_t k = 0; k < f.E.size(); ++k) {
            if (std::all_of(f.E[k].begin(), f.E[k].end(), [](int e) { return e == 0; })) {
                for (std::size_t r = 0; r < at.size(); ++r) {
                    at[r] += f.G[k][r];
                }
            }
        }
        for (std::size_t r = 0; r < at.size(); ++r) {
            const double target = r < std::size_t(n) ? y[r] : 0.0;
            center = center && std::abs(at[r] - target) <= eps;
        }
        // 4. else the proof, while the programs are checked in exact arithmetic
        y.resize(std::size_t(f.n), 0.0);
        const bool exact = linprog_checked() && f.p > 0;
        const bool held =
            exact && eps == 0
                ? aux_proved(f, y)
                : center || (!single && (exact ? aux_proved(f, y) : priv_image_contains(f, y, y)));
        res[i] = held ? 1.0 : 0.0;
    }
    Shape shape = p.shape();
    shape.pop_back();
    return Mask(Tensor::like(p, res, shape));
}

/// The disproof by contraction, then the proof by halving.
std::pair<bool, bool> aux_contains_set(const PolyMap &f, int64_t n, const ContSet &S, Tol tol) {
    // 1. the empty set is in every set, an unbounded one in none
    if (S.representsa("emptySet", tol)) {
        return {true, true};
    }
    if (!S.is_bounded()) {
        return {false, true};
    }
    // 2. a polynomial zonotope that holds S
    const auto [holder, exact] = aux_holder(S);
    // 3. a part of S that no factor of the set reaches disproves it
    if (exact && aux_disproven(f, priv_poly_map(holder), n, holder.center())) {
        return {false, true};
    }
    // 4. the pieces of the holder, each proven to be in the set
    const bool res = aux_proven(f, n, holder);
    return {res, res};
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyMap priv_poly_map(const PolyZonotope &S) {
    // 1. the dependent and independent generators as monomials
    return aux_poly_map(S);
}

void priv_add_constraints(PolyMap &f, const Tensor &A, const Tensor &b, const Exponents &EC) {
    // 1. the constraint rows behind the values of the map
    return aux_add_constraints(f, A, b, EC);
}

Mask priv_contains_points(const PolyMap &f, int64_t n, const Tensor &p, const std::string &method,
                          Tol tol) {
    // 1. each point by the value at zero, else by the proof
    return aux_contains_points(f, n, p, method, tol);
}

std::pair<bool, bool> priv_contains_set(const PolyMap &f, int64_t n, const ContSet &S, Tol tol) {
    // 1. the disproof by contraction, then the proof by halving
    return aux_contains_set(f, n, S, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
