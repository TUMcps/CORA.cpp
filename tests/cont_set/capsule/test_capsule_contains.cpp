// test_capsule_contains - Capsule contains: points, capsules, zonotopes and intervals

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/contains_.m
// PROPERTY: contSet/@capsule/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "capsule_testing.h"
#include "cora/cont_set/capsule/capsule.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/registry.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdlib>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed points: on the axis, beside it, at an end, beyond an end, on the boundary.
void contains_points(const std::string &b) {
    const Capsule C(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    check(C.contains(vec({0.0, 0.0})).all() && C.contains(vec({0.5, 0.4})).all(), b + ": inside");
    check(C.contains(vec({1.5, 0.0})).all() && C.contains(vec({-1.5, 0.0})).all(),
          b + ": the ends");
    check(C.contains(vec({0.0, 0.5})).all(), b + ": the boundary beside the axis");
    check(!C.contains(vec({0.0, 0.6})).all() && !C.contains(vec({1.6, 0.0})).all(),
          b + ": outside, beside and beyond");
    check(!C.contains(vec({1.4, 0.4})).all(), b + ": outside near an end (distance 0.566)");
    check(C.contains(vec({1.4, 0.3})).all(), b + ": on the rounded end (distance 0.5)");
    check(C.contains(Tensor({{0.0, 0.0}, {1.0, 0.2}})).all() &&
              !C.contains(Tensor({{0.0, 0.0}, {1.0, 0.7}})).all(),
          b + ": several points need all of them");
    check(!C.contains(vec({0.0, 0.5001})).all() && C.contains(vec({0.0, 0.5001}), 1e-3).all(),
          b + ": the tolerance relaxes the distance");
    check(C.contains(Tensor::zeros({0, 2})).all(), b + ": no points");
    // a ball (zero generator) and a three-dimensional capsule
    const Capsule ball(vec({1.0, 1.0}), vec({0.0, 0.0}), 1.0);
    check(ball.contains(vec({1.0, 2.0})).all() && !ball.contains(vec({2.0, 2.0})).all(),
          b + ": a ball");
    const Capsule space(vec({0.0, 0.0, 0.0}), vec({0.0, 0.0, 2.0}), 1.0);
    check(space.contains(vec({0.5, 0.0, 2.5})).all() && !space.contains(vec({0.5, 0.5, 2.9})).all(),
          b + ": three dimensions");
    check(!Capsule::empty(2).contains(vec({0.0, 0.0})).all(), b + ": the empty capsule holds none");
}

/// Capsules: the two ends of the inner axis with its radius must be inside the outer capsule.
void contains_capsules(const std::string &b) {
    const Capsule outer(vec({0.0, 0.0}), vec({2.0, 0.0}), 1.0);
    check(outer.contains(Capsule(vec({0.5, 0.0}), vec({1.0, 0.0}), 0.5)), b + ": inside");
    check(outer.contains(Capsule(vec({0.0, 0.0}), vec({2.0, 0.0}), 1.0)), b + ": itself");
    check(!outer.contains(Capsule(vec({0.0, 0.0}), vec({2.0, 0.0}), 1.1)), b + ": too thick");
    check(!outer.contains(Capsule(vec({2.0, 0.0}), vec({1.0, 0.0}), 0.5)), b + ": too long");
    check(outer.contains(Capsule(vec({0.0, 0.0}), vec({0.0, 0.0}), 0.5)), b + ": a ball");
    check(outer.contains(Capsule::empty(2)), b + ": the empty capsule is inside");
    check(!Capsule::empty(2).contains(outer) && Capsule::empty(2).contains(Capsule::empty(2)),
          b + ": the empty capsule holds only itself");
    // through the registry and the empty set and the whole space
    check(contains(outer, Capsule(vec({0.5, 0.0}), vec({1.0, 0.0}), 0.5)),
          b + ": the free function");
    check(contains(outer, EmptySet(2)) && !contains(outer, Fullspace(2)), b + ": empty set, space");
    check(contains(EmptySet(2), Capsule::empty(2)) && !contains(EmptySet(2), outer),
          b + ": the empty set holds the empty capsule");
    check(contains(Fullspace(2), outer), b + ": the whole space holds it");
}

/// Zonotopes and intervals are inside exactly if their corners are.
void contains_sets(const std::string &b) {
    const Capsule C(vec({0.0, 0.0}), vec({2.0, 0.0}), 1.0);
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 0.5}}));
    check(C.contains(Z) && !C.contains(Zonotope(vec({0.0, 0.0}), Tensor({{3.5, 0.0}}))),
          b + ": a zonotope");
    check(C.contains(Interval(vec({-1.0, -0.5}), vec({1.0, 0.5}))) &&
              !C.contains(Interval(vec({-1.0, -1.5}), vec({1.0, 0.5}))),
          b + ": an interval");
    check(C.contains(Interval::empty(2)), b + ": the empty interval");
    check(contains(C, Z) && contains(C, Interval(vec({0.0, 0.0}), vec({0.1, 0.1}))),
          b + ": the free function");
}

/// A batch of capsules contains a point if every member does.
void contains_batch(const std::string &b) {
    const Tensor c = Tensor::from_data({0, 0, 5, 0}, {2, 2});
    const Capsule batch(c, Tensor::zeros({2, 2}), 1.0);
    check(!batch.contains(vec({0.0, 0.0})).all(), b + ": one member misses the point");
    check(batch.contains(Tensor::from_data({0.5, 0.0, 5.5, 0.0}, {2, 1, 2})).all(),
          b + ": a point per member");
}

/// Stated property: sampled points of a capsule are inside, points beyond the radius are not
/// (against a distance found by brute force on a grid).
void contains_property(const std::string &b) {
    Rng rng(31);
    for (int k = 0; k < 8; ++k) {
        const Capsule C = test::random_capsule(rng, 3);
        check(C.contains(test::sample_points(C, rng, 40)).all(), b + ": sampled points are inside");
        std::vector<double> data(3 * 30);
        rng.normal(data.data(), data.size(), 1.5);
        const double r = C.r().data()[0];
        for (int j = 0; j < 30; ++j) {
            const std::vector<double> p{data[j], data[30 + j], data[60 + j]};
            const double distance = test::axis_distance(C, p);
            if (std::abs(distance - r) < 1e-3) {
                continue;
            }
            check(C.contains(vec(p)).all() == (distance < r),
                  b + ": agrees with the grid distance");
        }
    }
}

/// Wrong dimensions, a negative tolerance, a zonotope of too many corners are refused; with the
/// checks off a valid call gives the same answer.
void checks_and_their_switch() {
    const Capsule C(vec({0.0, 0.0}), vec({1.0, 0.0}), 0.5);
    check(test::raises([&] { C.contains(vec({0.0, 0.0, 0.0})); }, Error::dimension_mismatch),
          "contains: points of another dimension");
    check(test::raises([&] { C.contains(vec({0.0, 0.0}), -1.0); }, Error::wrong_value),
          "contains: tol is nonnegative");
    check(test::raises([&] { C.contains(Capsule(vec({1.0}))); }, Error::dimension_mismatch),
          "contains: a capsule of another dimension");
    check(test::raises([&] { C.contains(Zonotope(vec({0.0}), Tensor({{1.0}}))); },
                       Error::dimension_mismatch),
          "contains: a zonotope of another dimension");
    check(test::raises([&] { C.contains(Zonotope(vec({0.0, 0.0}), Tensor::eye(2).tile({7, 1}))); },
                       Error::not_supported),
          "contains: a zonotope of more than 12 generators");
    check(test::raises([&] { C.contains(Interval(vec({0.0}), vec({1.0}))); },
                       Error::dimension_mismatch),
          "contains: an interval of another dimension");
    ChecksScope off(false);
    // the same with the checks off
    check(C.contains(vec({0.0, 0.2})).all() && !C.contains(vec({0.0, 2.0})).all(),
          "contains: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        contains_points(b);
        contains_capsules(b);
        contains_sets(b);
        contains_batch(b);
        contains_property(b);
    });
    checks_and_their_switch();
    return test::finish("capsule contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
