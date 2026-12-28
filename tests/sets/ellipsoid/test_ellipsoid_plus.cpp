// test_ellipsoid_plus - Ellipsoid plus: a vector, points, one dimension and the enclosure of Halder

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/plus.m
// CORA: contSet/@ellipsoid/private/priv_plusEllipsoidOA.m
// PROPERTY: contSet/@ellipsoid/private/priv_plusEllipsoidOA.m
// CORA: contSet/@ellipsoid/private/priv_plusEllipsoidOA_halder.m
// PROPERTY: contSet/@ellipsoid/plus.m
// PROPERTY: contSet/@ellipsoid/private/priv_plusEllipsoidOA_halder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/registry.h"
#include "cora/sets/zonotope/zonotope.h"
#include "ellipsoid_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: a vector, a point, the sum in 1D, parallel ellipsoids (Halder is exact there).
void plus_known(const std::string &b) {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    // a vector shifts the center
    check(close(E.plus(vec({1.0, 1.0})).q(), {2, 3}, 0) &&
              close(E.plus(vec({1.0, 1.0})).Q(), E.Q(), 0),
          b + ": a vector");
    const Ellipsoid point(vec({1.0, 1.0}), Tensor::zeros({2, 2}));
    check(E.plus(point).isequal(E.plus(vec({1.0, 1.0}))) &&
              point.plus(E).isequal(E.plus(vec({1.0, 1.0}))),
          b + ": a point");
    // one dimension adds the radii, balls the radii as well
    const Ellipsoid a(vec({1.0}), Tensor({{4.0}})), c(vec({2.0}), Tensor({{9.0}}));
    check(close(a.plus(c).Q(), {25.0}, 1e-13) && close(a.plus(c).q(), {3.0}, 0),
          b + ": 1D: (2 + 3)^2");
    const Ellipsoid A(vec({1.0, 0.0}), Tensor::eye(2)), B(vec({0.0, 1.0}), Tensor::eye(2) * 4.0);
    check(close(A.plus(B).Q(), {9, 0, 0, 9}, 1e-9) && close(A.plus(B).q(), {1, 1}, 0),
          b + ": balls: (1 + 2)^2 I");
    check(Ellipsoid::empty(2).plus(E).dim() == 2 && E.plus(Ellipsoid::empty(2)).is_empty(),
          b + ": empty");
    check(plus(A, B).is<Ellipsoid>(), b + ": registry");
}

/// Stated property: the sum of a point of each is a point of the enclosure.
void plus_property(const std::string &b) {
    Rng rng(127);
    for (int k = 0; k < 5; ++k) {
        const Ellipsoid A = test::random_ellipsoid(rng, 3), B = test::random_ellipsoid(rng, 3);
        const Tensor sum = test::ellipsoid_points(A, rng, 30) + test::ellipsoid_points(B, rng, 30);
        check(test::all_inside(A.plus(B), sum, 1e-6), b + ": the sums are inside");
    }
}

/// The least ellipsoid of the family: for two that of Halder, for a list not larger than the sums
/// one after the other; flat ellipsoids and points; it holds the sums of points.
void plus_least(const std::string &b) {
    Rng rng(128);
    for (const int64_t n : {2, 3, 4}) {
        const Ellipsoid A = test::random_ellipsoid(rng, n), B = test::random_ellipsoid(rng, n);
        check(close(A.plus(B, "outer").Q(), A.plus(B).Q(), 1e-3) &&
                  close(A.plus(B, "outer").volume(), A.plus(B).volume(), 1e-5),
              b + ": two: the enclosure of Halder");
        const Ellipsoid flat = test::random_ellipsoid(rng, n, 1);
        const Ellipsoid point(A.q(), A.Q() * 0.0);
        const Ellipsoid sum = A.plus({B, flat, point}, "outer");
        const Tensor points = test::ellipsoid_points(A, rng, 50, true) +
                              test::ellipsoid_points(B, rng, 50, true) +
                              test::ellipsoid_points(flat, rng, 50, true) + A.q();
        check(test::all_inside(sum, points, 1e-9), b + ": a list with a flat one and a point");
        const Ellipsoid C = test::random_ellipsoid(rng, n);
        check(A.plus({B, C}, "outer").volume().item() <=
                  A.plus({B, C}).volume().item() * (1.0 + 1e-6),
              b + ": all at once is not larger");
    }
    // two segments of one line and of two lines: k (g1 g1' + g2 g2') for the weights 1 / k
    const Ellipsoid x(Tensor({{1.0, 0.0}, {0.0, 0.0}})), y(Tensor({{0.0, 0.0}, {0.0, 4.0}}));
    check(close(x.plus(x, "outer").Q(), {4, 0, 0, 0}, 1e-6), b + ": one line: the radii add");
    check(close(x.plus(y, "outer").Q(), {2, 0, 0, 8}, 1e-6), b + ": a box: 2 diag(1, 4)");
}

/// The inner mode without directions and degenerate sums of Halder are refused, as are other
/// dimensions; checks off works.
void checks_and_their_switch() {
    const Ellipsoid E(vec({1.0, 2.0}), Tensor({{4.0, 0.0}, {0.0, 1.0}}));
    const Ellipsoid B(Tensor::eye(2));
    check(test::raises([&] { E.plus(B, "inner"); }, Error::no_exact_alg), "plus: inner");
    check(test::raises([&] { E.plus(B, "best"); }, Error::wrong_value), "plus: mode");
    check(test::raises([&] { E.plus(Ellipsoid(Tensor({{1.0, 1.0}, {1.0, 1.0}}))); },
                       Error::not_supported),
          "plus: degenerate");
    check(test::raises([&] { E.plus(Ellipsoid(Tensor::eye(3))); }, Error::dimension_mismatch),
          "plus: dimension");
    check(test::raises([&] { E.plus(vec({1.0})); }, Error::dimension_mismatch), "plus: vector");
    ChecksScope off(false);
    check(E.plus(B).dim() == 2, "plus: works with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        plus_known(b);
        plus_property(b);
        plus_least(b);
    });
    checks_and_their_switch();
    return test::finish("ellipsoid plus");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
