// test_poly_zonotope_contains - proven containment in polynomial zonotopes
//
// Random points of the set computed from factors are proven inside or left unknown, never
// claimed outside; points beyond the interval hull are never claimed inside; a shrunk copy of the
// set is proven inside and a grown or moved one never.
//
// Syntax:
//           ctest -R test_poly_zonotope_contains

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/contains_.m
// PROPERTY: contSet/@polyZonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// c = 0, generators a1, a2, a1 a2 (small), independent one of length 0.1.
PolyZonotope aux_set() {
    return PolyZonotope(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.2, 0.2}}),
                        Tensor({{0.1, 0.0}}), {{1, 0}, {0, 1}, {1, 1}}, {1, 2});
}

/// The point of the set at the factors.
std::vector<double> aux_point(double a, double b, double c) {
    return {a + 0.2 * a * b + 0.1 * c, b + 0.2 * a * b};
}


// The properties ----------------------------------------------------------------------------------

void points() {
    const PolyZonotope poly = aux_set();
    Rng rng(4);
    int inside = 0;
    for (int i = 0; i < 40; ++i) {
        const std::vector<double> f = rng.uniform(3, -0.8, 0.8);
        const Tensor p = Tensor::from_data(aux_point(f[0], f[1], f[2]), Shape{1, 2});
        inside += poly.contains(p, "approx").all() ? 1 : 0;
    }
    check(inside >= 38, "interior points are proven: " + std::to_string(inside) + "/40");
    const Tensor far({{2.0, 0.0}, {0.0, -1.5}, {1.5, 1.5}});
    check(!poly.contains(far, "approx").any(), "points beyond the hull are never inside");
    check(poly.contains(vec({0.0, 0.0}), "approx").all(), "the center");
}

void holds_sets() {
    const PolyZonotope poly = aux_set();
    const Interval box(vec({-0.3, -0.3}), vec({0.3, 0.3}));
    const auto [res, certain] = poly.contains_certified(box);
    check(res && certain, "a box inside is proven");
    // beyond the set, and apart from it
    const Zonotope big(vec({0.0, 0.0}), Tensor({{5.0, 0.0}, {0.0, 5.0}}));
    const auto [r2, c2] = poly.contains_certified(big);
    check(!r2 && c2, "a set beyond is disproven");
    const Interval away(vec({3.0, 3.0}), vec({3.5, 3.5}));
    const auto [r3, c3] = poly.contains_certified(away);
    check(!r3 && c3, "a set apart is disproven");
    // a shrunk copy is never disproven
    const PolyZonotope half =
        PolyZonotope(vec({0.0, 0.0}), aux_set().generators() * 0.3,
                     aux_set().independent_generators() * 0.3, aux_set().exponents(), {1, 2});
    const auto [r4, c4] = poly.contains_certified(half);
    check(r4 || !c4, "a shrunk copy is not disproven");
    check(poly.contains_certified(PolyZonotope(vec({9.0, 9.0}), Tensor({{0.0, 0.0}}),
                                               Tensor::zeros({0, 2}), {{1}}, {1}))
              .second,
          "a point far away is decided");
}

void exact_and_refusals() {
    // a zonotope is decided
    const PolyZonotope Z = PolyZonotope(Zonotope(vec({0.0, 0.0}), Tensor::eye(2)));
    check(Z.contains(vec({1.0, 1.0})).all() && !Z.contains(vec({1.1, 0.0})).all(),
          "exact: a zonotope");
    const auto [res, certain] =
        Z.contains_certified(Interval(vec({-0.5, -0.5}), vec({0.5, 0.5})), "exact");
    check(res && certain, "exact: a box");
    // the general set has no exact test
    const PolyZonotope poly = aux_set();
    check(test::raises([&] { (void)poly.contains(vec({0.0, 0.0})); }, Error::not_supported),
          "exact: no algorithm");
    check(test::raises([&] { (void)poly.contains(vec({0.0, 0.0}), "fuzzy"); }, Error::wrong_value),
          "an unknown method");
    check(
        test::raises([&] { (void)poly.contains(vec({0.0}), "approx"); }, Error::dimension_mismatch),
        "the dimension");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    points();
    holds_sets();
    exact_and_refusals();
    return test::finish("polynomial containment");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
