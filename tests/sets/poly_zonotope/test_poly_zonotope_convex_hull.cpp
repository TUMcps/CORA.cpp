// test_poly_zonotope_convex_hull - PolyZonotope convex_hull: the chords or the hull of two sets
//
// With one set the result is its linear combination with itself; with two it contains both
// (their samples lie in its zonotope enclosure) and has the independent block of the pairing with
// the zero column.
// Bit for bit against CORALean: tests/global/oracle/test_lean_poly_zonotope_maps.cpp.

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/convHull_.m
// PROPERTY: contSet/@polyZonotope/convHull_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "poly_zonotope_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the point is c + sum_i g_i prod_k a_k^E(k, i) for factors a_k in {-1, -1/3, 0, 1/3, 1}.
bool aux_reaches(const PolyZonotope &P, const std::vector<double> &point) {
    const std::vector<double> c = P.center().data(), G = P.generators().data();
    const Exponents &E = P.exponents(); // one row per generator
    const std::size_t n = c.size(), h = G.size() / n, p = P.ids().size();
    const double values[] = {-1.0, -1.0 / 3, 0.0, 1.0 / 3, 1.0};
    std::vector<std::size_t> at(p, 0);
    for (;;) {
        std::vector<double> x = c;
        for (std::size_t i = 0; i < h; ++i) {
            double monomial = 1;
            for (std::size_t k = 0; k < p; ++k) {
                monomial *= std::pow(values[at[k]], E[i][k]);
            }
            for (std::size_t j = 0; j < n; ++j) {
                x[j] += monomial * G[i * n + j];
            }
        }
        bool hit = true;
        for (std::size_t j = 0; j < n; ++j) {
            hit = hit && std::abs(x[j] - point[j]) < 1e-9;
        }
        std::size_t k = 0;
        while (k < p && ++at[k] == 5) {
            at[k++] = 0;
        }
        if (hit || k == p) {
            return hit;
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(41);
        const PolyZonotope P = test::random_poly(rng, 2), Q = test::random_poly(rng, 2);
        // one set in the plane: the segments of the segments (3 points and more)
        const PolyZonotope hull2 = P.convex_hull(), segments = P.linear_combination(P),
                           same = segments.linear_combination(segments);
        check(hull2.exponents() == same.exponents() &&
                  close(hull2.generators(), same.generators(), 0.0),
              b + ": one argument: the segments of its segments");
        // two sets: the chords of each, then with each other
        const PolyZonotope H = P.convex_hull(Q);
        check(H.independent_generators().shape()[0] == 2 + 2 + 1,
              b + ": the pairing and a zero column");
        check(close(H.independent_generators().slice(-2, 4, 5), Tensor::zeros({1, 2}), 0.0),
              b + ": the last column is zero");
        check(H.num_factors() == 11, b + ": the factors of the chord sets");
        // CORALean convHull_cora_counterexample: the mean of t = -1, 0, 1 on (t, t^2, t^4)
        const PolyZonotope curve(Tensor({0.0, 0.0, 0.0}), Tensor::eye(3), Tensor::zeros({0, 3}),
                                 {{1}, {2}, {4}}, {1});
        check(aux_reaches(curve.convex_hull(), {0.0, 2.0 / 3, 2.0 / 3}),
              b + ": the hull holds a combination of three points");
        check(!aux_reaches(curve.linear_combination(curve), {0.0, 2.0 / 3, 2.0 / 3}),
              b + ": the segments alone do not");
        // both sets are in the hull
        const Zonotope hull = H.zonotope();
        check(test::inside(hull, test::sample(P, rng, 30)), b + ": the first set is enclosed");
        check(test::inside(hull, test::sample(Q, rng, 30)), b + ": the second set is enclosed");
        // a zonotope and an interval
        const Zonotope Z(Q.center(), Q.generators());
        check(P.convex_hull(Z).dim() == 2 && P.convex_hull(Q.interval()).dim() == 2,
              b + ": a zonotope and an interval");
        check(test::raises([&] { P.convex_hull(test::random_poly(rng, 3)); },
                           Error::dimension_mismatch),
              b + ": different dimensions");
    });
    const PolyZonotope P = test::sample_poly();
    ChecksScope off(false);
    check(P.convex_hull(P).dim() == 2, "convex_hull: valid, checks off");
    return test::finish("poly_zonotope convex_hull");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
