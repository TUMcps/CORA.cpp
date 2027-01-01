// priv_quadratic_bound - an upper bound of a polynomial zonotope along a direction by a convex QP
//
// d'x = c + sum_j g_j x^E_j. The negated linear and quadratic terms are f'x + x'Hx; H = P + N with
// P positive and N negative semidefinite. f'x + x'Px is minimised over the box by coordinate
// descent; for a convex function f(y) >= f(x) + grad(x)'(y - x), so the value at the last x plus
// the least of the linear part over the box is a lower bound of its minimum, whatever the descent
// reached. The terms of N and of higher degrees are bounded monomial by monomial, the independent
// generators by their absolute sum.
//
// Syntax:
//           double u = priv_quadratic_bound(pZ, d);
//
// Inputs:
//           pZ - a polynomial zonotope
//           d - the direction (n)
//
// Outputs:
//           u - at least max d'x over the set
//
// See also: PolyZonotope::support_function

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The most sweeps of the coordinate descent.
constexpr int kSweeps = 1000;

/// The least value of coefficient * x^e over the box.
double aux_least(double coefficient, const std::vector<int> &e) {
    const bool constant = std::all_of(e.begin(), e.end(), [](int x) { return x == 0; });
    if (constant) {
        return coefficient;
    }
    return priv_is_even(e) ? std::min(coefficient, 0.0) : -std::abs(coefficient);
}

/// A lower bound of f'x + x'Px over [-1, 1]^p, P (p, p) positive semidefinite, by rows.
double aux_convex_least(const std::vector<double> &f, const std::vector<double> &P) {
    const std::size_t p = f.size();
    std::vector<double> x(p, 0.0), Px(p, 0.0);
    for (int sweep = 0; sweep < kSweeps; ++sweep) {
        double moved = 0;
        for (std::size_t i = 0; i < p; ++i) {
            const double diagonal = P[i * p + i], slope = f[i] + 2 * Px[i];
            double next = diagonal > 0 ? x[i] - slope / (2 * diagonal)
                                       : (slope > 0 ? -1.0 : (slope < 0 ? 1.0 : x[i]));
            next = std::clamp(next, -1.0, 1.0);
            const double step = next - x[i];
            for (std::size_t j = 0; step != 0 && j < p; ++j) {
                Px[j] += P[j * p + i] * step;
            }
            x[i] = next;
            moved = std::max(moved, std::abs(step));
        }
        if (moved < numerics::kPointShape) {
            break;
        }
    }
    // the tangent plane at x, minimised over the box
    double bound = 0;
    for (std::size_t i = 0; i < p; ++i) {
        const double gradient = f[i] + 2 * Px[i];
        bound += f[i] * x[i] + x[i] * Px[i] - gradient * x[i] - std::abs(gradient);
    }
    return bound;
}

/// The negated terms of the set along a direction: f'x + x'Hx and a lower bound of the others.
struct Terms {
    std::vector<double> f, H;
    double rest = 0;
};

/// The terms of the one-dimensional set `line`.
Terms aux_terms(const PolyZonotope &line) {
    const std::vector<double> G = line.generators().data();
    const Exponents &E = line.exponents();
    const std::size_t p = line.ids().size();
    Terms out{std::vector<double>(p, 0.0), std::vector<double>(p * p, 0.0),
              -line.center().data()[0]};
    for (std::size_t j = 0; j < E.size(); ++j) {
        const int degree = std::accumulate(E[j].begin(), E[j].end(), 0);
        std::vector<std::size_t> factors;
        for (std::size_t i = 0; i < p; ++i) {
            factors.insert(factors.end(), std::size_t(degree <= 2 ? E[j][i] : 0), i);
        }
        if (degree == 1) {
            out.f[factors[0]] -= G[j];
        } else if (degree == 2) {
            out.H[factors[0] * p + factors[1]] -= G[j] / 2;
            out.H[factors[1] * p + factors[0]] -= G[j] / 2;
        } else {
            out.rest += aux_least(-G[j], E[j]);
        }
    }
    return out;
}

/// A lower bound of the terms: the positive part of H is minimised with f, the negative one bounded
/// monomial by monomial.
double aux_lower(const Terms &t, const Tensor &like) {
    const std::size_t p = t.f.size();
    if (p == 0) {
        return t.rest;
    }
    const auto m = int64_t(p);
    const auto [values, axes] = Tensor::like(like, t.H, {m, m}).eigh();
    const std::vector<double> P =
        axes.multiply(values.maximum(0.0).reshape({1, m})).matmul(axes.matrix_transpose()).data();
    double bound = t.rest;
    for (std::size_t i = 0; i < p; ++i) {
        bound += std::min(t.H[i * p + i] - P[i * p + i], 0.0);
        for (std::size_t j = i + 1; j < p; ++j) {
            bound -= std::abs(2 * (t.H[i * p + j] - P[i * p + j]));
        }
    }
    return bound + aux_convex_least(t.f, P);
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_quadratic_bound(const PolyZonotope &S, const Tensor &d) {
    // 1. the set along the direction
    const PolyZonotope line = priv_vectors(S).linear_map(d.reshape({1, S.dim()}));
    // 2. a lower bound of the negated dependent part
    double lower = aux_lower(aux_terms(line), line.center());
    // 3. the independent generators
    for (const double g : line.independent_generators().data()) {
        lower -= std::abs(g);
    }
    // 4. the sign back
    return -lower;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
