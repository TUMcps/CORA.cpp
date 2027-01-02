// priv_range_quadprog - the range of a constrained polynomial zonotope by a quadratic program
//
// For every multiplier l of the constraints A mu(x) = b, the largest d'x over the set is at most
// the largest p(x) + l'(A mu(x) - b) over the whole box of factors, p the monomials of d'x, and
// that is bounded by the program of priv_quadratic_bound. The multipliers are the duals of the
// convex relaxation: maximize the linear and concave quadratic terms of p subject to the
// constraints, each monomial of degree two or more a variable of its own with its range. The bound
// at l = 0 is kept where it is smaller. Any multiplier gives a bound, so the result does not depend
// on the solver.
//
// Syntax:
//           Interval I = priv_range_quadprog(line);
//
// Inputs:
//           line - a constrained polynomial zonotope of dimension 1
//
// Outputs:
//           I - an interval that contains the set
//
// See also: priv_direction_range, priv_quadratic_bound

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Monomial = std::vector<int>;

int aux_degree(const Monomial &e) { return std::accumulate(e.begin(), e.end(), 0); }


// The Lagrangian bound ----------------------------------------------------------------------------

/// The upper bound of sign d'x with the multipliers l (m) of the constraints.
double aux_bound(const ConPolyZono &line, const std::vector<double> &l, double sign) {
    const std::vector<double> g = line.generators().data(), A = line.A().data(),
                              b = line.b().data();
    const auto m = l.size(), q = std::size_t(line.constraint_exponents().size());
    // the Lagrangian: the terms of the set and, per constraint monomial, l'A
    Exponents E = line.exponents();
    E.insert(E.end(), line.constraint_exponents().begin(), line.constraint_exponents().end());
    std::vector<double> G;
    G.reserve(g.size() + q);
    for (const double v : g) {
        G.push_back(sign * v);
    }
    for (std::size_t k = 0; k < q; ++k) {
        double v = 0;
        for (std::size_t i = 0; i < m; ++i) {
            v += l[i] * A[i * q + k];
        }
        G.push_back(v);
    }
    double c = sign * line.c().data()[0];
    for (std::size_t i = 0; i < m; ++i) {
        c -= l[i] * b[i];
    }
    const Tensor &like = line.c();
    const Tensor rows =
        G.empty() ? like.zeros_like({0, 1}) : Tensor::like(like, G, {int64_t(G.size()), 1});
    const PolyZonotope L(Tensor::like(like, {c}, {1}), rows, line.independent_generators(),
                         std::move(E), line.poly_part().ids());
    return priv_quadratic_bound(L.compact("states"), Tensor::like(like, {1.0}, {1}));
}


// The multipliers ---------------------------------------------------------------------------------

/// The duals of the constraints of the convex relaxation of max sign d'x; empty if it has none.
std::vector<double> aux_multipliers(const ConPolyZono &line, double sign) {
    const std::vector<double> g = line.generators().data(), A = line.A().data(),
                              b = line.b().data();
    const Exponents &E = line.exponents(), &R = line.constraint_exponents();
    const std::size_t p = line.poly_part().ids().size(), m = b.size(), q = R.size();
    // the variables: the factors, then one per constraint monomial of degree two or more, then t
    std::map<Monomial, std::size_t> extra;
    for (const Monomial &e : R) {
        if (aux_degree(e) >= 2) {
            extra.emplace(e, p + extra.size());
        }
    }
    const std::size_t n = p + extra.size() + 1;
    const auto single = [](const Monomial &e) {
        return std::size_t(std::find(e.begin(), e.end(), 1) - e.begin());
    };
    // the cost -(linear + quadratic terms) + t, and the matrix of the concave part
    std::vector<double> cost(n, 0.0), H(p * p, 0.0);
    cost[n - 1] = 1.0;
    for (std::size_t j = 0; j < E.size(); ++j) {
        const double v = sign * g[j];
        const int degree = aux_degree(E[j]);
        if (extra.count(E[j])) {
            cost[extra.at(E[j])] -= v;
        } else if (degree == 1) {
            cost[single(E[j])] -= v;
        } else if (degree == 2) {
            std::vector<std::size_t> f;
            for (std::size_t i = 0; i < p; ++i) {
                f.insert(f.end(), std::size_t(E[j][i]), i);
            }
            H[f[0] * p + f[1]] -= v / 2;
            H[f[1] * p + f[0]] -= v / 2;
        }
    }
    const Tensor &like = line.c();
    SemidefProg program;
    program.n = int64_t(n);
    program.c = Tensor::like(like, cost, {int64_t(n)});
    // [[t, (L' x)'], [L' x, I]] psd with L L' the positive part of H
    if (p > 0) {
        const auto [values, axes] = Tensor::like(like, H, {int64_t(p), int64_t(p)}).eigh();
        const std::vector<double> L =
            axes.multiply(values.maximum(0.0).sqrt().reshape({1, int64_t(p)})).data();
        const std::size_t s = p + 1;
        std::vector<double> F((n + 1) * s * s, 0.0);
        const auto at = [&](std::size_t k, std::size_t r, std::size_t c) -> double & {
            return F[(k * s + r) * s + c];
        };
        at(n, 0, 0) = 1.0; // t, variable n - 1, coefficient matrix n
        for (std::size_t r = 1; r < s; ++r) {
            at(0, r, r) = 1.0;
            for (std::size_t i = 0; i < p; ++i) {
                at(i + 1, 0, r) = at(i + 1, r, 0) = L[i * p + (r - 1)];
            }
        }
        program.blocks.push_back(
            {Tensor::like(like, F, {int64_t(n + 1), int64_t(s), int64_t(s)}), 0.0});
    }
    // the ranges of the variables
    std::vector<double> rows, bounds;
    const auto bound = [&](std::size_t k, double coefficient, double value) {
        std::vector<double> row(n, 0.0);
        row[k] = coefficient;
        rows.insert(rows.end(), row.begin(), row.end());
        bounds.push_back(value);
    };
    for (std::size_t i = 0; i < p; ++i) {
        bound(i, 1.0, 1.0);
        bound(i, -1.0, 1.0);
    }
    for (const auto &[e, k] : extra) {
        bound(k, 1.0, 1.0);
        bound(k, -1.0, priv_is_even(e) ? 0.0 : 1.0);
    }
    // the constraints
    std::vector<double> equal(m * n, 0.0), right = b;
    for (std::size_t k = 0; k < q; ++k) {
        const int degree = aux_degree(R[k]);
        for (std::size_t i = 0; i < m; ++i) {
            if (degree == 0) {
                right[i] -= A[i * q + k];
            } else {
                equal[i * n + (degree == 1 ? single(R[k]) : extra.at(R[k]))] += A[i * q + k];
            }
        }
    }
    program.Aineq = Tensor::like(like, rows, {int64_t(bounds.size()), int64_t(n)});
    program.bineq = Tensor::like(like, bounds, {int64_t(bounds.size())});
    program.Aeq = Tensor::like(like, equal, {int64_t(m), int64_t(n)});
    program.beq = Tensor::like(like, right, {int64_t(m)});
    const SemidefProgResult r = semidefprog(program);
    return r.status == SemidefProgResult::Status::optimal ? r.dual_eq : std::vector<double>{};
}

/// An upper bound of sign d'x over the set.
double aux_upper(const ConPolyZono &line, double sign) {
    const std::vector<double> none(line.b().data().size(), 0.0);
    double best = aux_bound(line, none, sign);
    const std::vector<double> dual = aux_multipliers(line, sign);
    if (dual.size() == none.size()) {
        std::vector<double> negated;
        negated.reserve(dual.size());
        for (const double v : dual) {
            negated.push_back(-v);
        }
        best = std::min({best, aux_bound(line, dual, sign), aux_bound(line, negated, sign)});
    }
    return best;
}

/// Both ends of the range by the programs.
Interval aux_range(const ConPolyZono &line) {
    // 1. without a constraint the program over the box alone
    const Tensor one = Tensor::like(line.c(), {1.0}, {1});
    if (line.b().numel() == 0) {
        return {one * -priv_quadratic_bound(line.poly_part(), -one),
                one * priv_quadratic_bound(line.poly_part(), one)};
    }
    // 2. both ends with the multipliers of the relaxation
    const double upper = aux_upper(line, 1.0), lower = -aux_upper(line, -1.0);
    // 3. bounds that cross prove that no factor meets the constraints
    return lower > upper ? Interval::empty(1) : Interval(one * lower, one * upper);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval priv_range_quadprog(const ConPolyZono &line) {
    // 1. both ends of the range by the programs
    return aux_range(line);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
