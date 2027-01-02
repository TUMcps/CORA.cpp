// test_con_poly_zono_vertices - ConPolyZono's support function and plot hold the set's points
//
// Random sets (fixed seed) with a factor point a0 that meets the constraint by construction
// (b = A mu(a0)): the support function bounds d' x0 in random directions, and the polygons of the
// plot reach x0 (it lies in their bounding box).

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/supportFunc_.m
// CORA: contSet/@conPolyZono/vertices_.m
// CORA: contSet/@conPolyZono/private/priv_analyticalConstraintElimination.m
// PROPERTY: contSet/@conPolyZono/private/priv_analyticalConstraintElimination.m
// PROPERTY: contSet/@conPolyZono/supportFunc_.m
// PROPERTY: contSet/@conPolyZono/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_testing.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// n normal draws of the scale 1.
std::vector<double> aux_draw(Rng &rng, std::size_t n) {
    std::vector<double> v(n);
    rng.normal(v.data(), n, 1.0);
    return v;
}

/// The monomial prod_i a_i^e_i.
double aux_mono(const std::vector<int> &e, const std::vector<double> &a) {
    double m = 1;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m *= std::pow(a[i], e[i]);
    }
    return m;
}

/// A random set of 2 dimensions on 2 factors, its row met at a0, and its point x0 at a0.
std::pair<ConPolyZono, std::vector<double>> aux_set(Rng &rng, const std::vector<double> &a0) {
    const Exponents E = {{1, 0}, {0, 1}, {1, 1}}, EC = {{1, 0}, {0, 2}};
    const std::vector<double> c = aux_draw(rng, 2), g = aux_draw(rng, 6), A = aux_draw(rng, 2);
    const double b = A[0] * aux_mono(EC[0], a0) + A[1] * aux_mono(EC[1], a0);
    std::vector<double> x0 = c;
    for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t r = 0; r < 2; ++r) {
            x0[r] += aux_mono(E[j], a0) * g[j * 2 + r];
        }
    }
    return {ConPolyZono(Tensor::from_data(c, {2}), Tensor::from_data(g, {3, 2}), E,
                        Tensor::from_data(A, {1, 2}), Tensor::from_data({b}, {1}), EC,
                        Tensor::zeros({0, 2}), {1, 2}),
            x0};
}

/// The set x = b_0 (1, 0) + b_1 (0, 1) + b_2 (1, 1) with one row a b^R = rhs.
ConPolyZono aux_rowed(const Exponents &EC, const std::vector<double> &a, double rhs) {
    const auto q = static_cast<int64_t>(EC.size());
    return ConPolyZono(Tensor::from_data({0.0, 0.0}, {2}),
                       Tensor::from_data({1.0, 0.0, 0.0, 1.0, 1.0, 1.0}, {3, 2}),
                       {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, Tensor::from_data(a, {1, q}),
                       Tensor::from_data({rhs}, {1}), EC, Tensor::zeros({0, 2}), {1, 2, 3});
}

/// The factors that a row determines: the number of pieces and of factors left, by hand.
void eliminations() {
    struct Case {
        Exponents EC;
        std::vector<double> a;
        double rhs;
        std::size_t pieces, factors;
        const char *what;
    };
    // the rows, the pieces and the factors that stay, by hand
    const Case cases[] = {
        {{{0, 0, 1}}, {2.0}, 1.0, 1, 2, "a linear factor"},
        {{{0, 0, 2}}, {1.0}, 0.25, 2, 2, "a square: two roots"},
        {{{0, 0, 2}}, {1.0}, -0.25, 0, 0, "a negative square"},
        {{{0, 0, 1}}, {1.0}, 2.0, 0, 0, "out of range"},
        {{{1, 1, 0}}, {1.0}, -1.0, 2, 1, "a product of -1"},
        {{{1, 1, 0}}, {1.0}, 0.5, 1, 3, "a product that stays"},
        {{{2, 0, 0}, {0, 2, 0}}, {1.0, 3.0}, 0.0, 1, 1, "squares that sum to zero"},
        {{{1, 0, 0}, {0, 1, 0}}, {1.0, -1.0}, 2.0, 1, 1, "the end of the range"},
        {{{1, 0, 0}, {0, 1, 0}}, {1.0, 1.0}, 0.5, 1, 3, "a row that determines nothing"},
    };
    for (const Case &c : cases) {
        const std::vector<ConPolyZono> pieces =
            priv_analytical_elimination(aux_rowed(c.EC, c.a, c.rhs));
        bool ok = pieces.size() == c.pieces;
        for (const ConPolyZono &S : pieces) {
            ok = ok && S.ids().size() == c.factors;
        }
        check(ok, std::string("elimination: ") + c.what);
    }
    // b_2 = 1/2: the outline is the square of half width 1 around (1/2, 1/2)
    const Tensor V = aux_rowed({{0, 0, 1}}, {2.0}, 1.0).vertices();
    check(test::close(V.min(0), test::vec({-0.5, -0.5}), 1e-12) &&
              test::close(V.max(0), test::vec({1.5, 1.5}), 1e-12),
          "elimination: the vertices");
    // CORA fixes x1 = 0.5 here and loses the solution x1 = -1
    const ConPolyZono quadratic(
        Tensor::from_data({0.0, 0.0}, {2}), Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2}),
        {{1, 0}, {0, 1}}, Tensor::from_data({0.5, 1.0}, {1, 2}), Tensor::from_data({0.5}, {1}),
        {{1, 0}, {2, 0}}, Tensor::zeros({0, 2}), {1, 2});
    const Tensor W = quadratic.vertices();
    check(W.min(0).data()[0] <= -1.0 + 1e-9 && W.max(0).data()[0] >= 0.5 - 1e-9,
          "elimination: both roots of a quadratic row stay");
    check(aux_rowed({{0, 0, 1}}, {1.0}, 2.0).vertices().size(-2) == 0,
          "elimination: an empty set has no vertices");
}

/// PROPERTY: a point of the set lies in the hull bounds of the vertices after the elimination.
void eliminated_points(Rng &rng) {
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<double> b(3);
        rng.uniform(b.data(), 3, -1.0, 1.0);
        const Tensor V = aux_rowed({{0, 0, 2}}, {1.0}, b[2] * b[2]).vertices();
        const double x = b[0] + b[2], y = b[1] + b[2];
        check(V.min(0).data()[0] <= x + 1e-9 && V.max(0).data()[0] >= x - 1e-9 &&
                  V.min(0).data()[1] <= y + 1e-9 && V.max(0).data()[1] >= y - 1e-9,
              "elimination: a sampled point");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(4);
    for (int trial = 0; trial < 5; ++trial) {
        std::vector<double> a0(2);
        rng.uniform(a0.data(), 2, -1.0, 1.0);
        const auto [S, x0] = aux_set(rng, a0);
        // the support function in random directions
        for (int k = 0; k < 4; ++k) {
            const std::vector<double> d = aux_draw(rng, 2);
            const double value = S.support_function(Tensor::from_data(d, {2})).item();
            check(value >= d[0] * x0[0] + d[1] * x0[1] - 1e-9, "support_function bounds x0");
        }
        // the plot's polygons reach x0
        double lo0 = 1e300, hi0 = -1e300, lo1 = 1e300, hi1 = -1e300;
        for (const std::vector<double> &v : test::vertex_rows(S.vertices())) {
            lo0 = std::min(lo0, v[0]);
            hi0 = std::max(hi0, v[0]);
            lo1 = std::min(lo1, v[1]);
            hi1 = std::max(hi1, v[1]);
        }
        check(lo0 <= x0[0] + 1e-9 && x0[0] <= hi0 + 1e-9 && lo1 <= x0[1] + 1e-9 &&
                  x0[1] <= hi1 + 1e-9,
              "vertices reach x0");
    }
    // a set without dependent factors is its zonotope: the support of the vertices is its support
    {
        const Zonotope Zi(test::vec({1.0, -1.0}), Tensor({{1.0, 0.2}, {0.1, 0.8}, {-0.3, 0.4}}));
        const ConPolyZono independent(Zi.center(), Tensor::zeros({0, 2}), {}, Tensor::zeros({0, 0}),
                                      Tensor::zeros({0}), {}, Zi.generators(), {});
        const Tensor V = independent.vertices();
        bool same = true;
        for (int k = 0; k < 20; ++k) {
            const std::vector<double> d = test::random_direction(rng, 2);
            same = same && std::abs(test::vertex_support(V, d) - test::support(Zi, d)) < 1e-9;
        }
        check(same, "vertices: without dependent factors, those of the zonotope");
    }
    {
        ChecksScope off(false);
        check(test::cpz::known().vertices().size(-2) > 0, "vertices: with the checks off");
    }
    // beyond the plane the vertices of the zonotope
    const ConPolyZono S3(ConZonotope(Tensor({0.0, 0.0, 0.0}), Tensor::eye(3)));
    check(test::close(S3.vertices(), S3.zonotope().vertices(), 0),
          "vertices: the zonotope's in 3D");
    eliminations();
    eliminated_points(rng);
    return test::finish("con_poly_zono vertices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
